#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/max_flow.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/concepts.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

/**
 * @file
 * @brief Reference max-flow implementations benchmarked against
 *        HLPP (atl::graph::max_flow), kept for study, as test oracles, and
 *        as benchmark baselines.
 *
 * Same output contract: a @ref atl::graph::max_flow_result whose per-edge flows and minimum cut are
 * verified definitionally (weak duality) by every test.
 *
 * Measured (benchmarks/graph/max_flow.cpp, record 2026-10-15, x86-64 Xeon
 * Platinum 8358, GCC 15.2, RelWithDebInfo, assertions disabled,
 * -O2 -g -DNDEBUG -std=c++23; HLPP / ISAP / Dinic / scaling Dinic, ms): random
 * n=1e5 m=5e5 111 / 59.5 / 177 / 417; bipartite unit 25.1 / 30.2 / 36.9 /
 * 38.3; grid 300x300 162 / 1103 / 3340 / 7952; dense high-cap 34.2 / 24.1 /
 * 31.3 / 270; layered unit 2.6 / 1.6 / 1.7 / 1.8. HLPP wins the hard shapes
 * (grid, unit bipartite matching) while ISAP takes the instances where every
 * contender finishes fast. Dinic wins no shape despite its unit-capacity
 * pedigree.
 *
 * Edmonds–Karp and scaling Edmonds–Karp are excluded from timing: both are test oracles, O(n m^2 + n + m) and O((n+m) m log(U+1) + n + m), too
 * slow to finish the race sizes, so they have no benchmark row.
 *
 * Capacity scaling (timed as scaling Dinic) was a measured *negative* result on those five microbench shapes: it
 * takes 7952 versus 3340 ms for plain Dinic on grids and 270 versus
 * 31.3 ms on dense high-capacity networks. Scaling repairs
 * algorithms whose running time depends on the flow value (the
 * Ford–Fulkerson family); Dinic's phase bound is value-independent, so the
 * Delta ladder only replays phase work log U times. Kept for study. Thresholding ISAP would require
 * distance labels for each threshold residual; that contender is not timed.
 * Push-relabel's excess scaling thresholds excess rather than capacities.
 * The newer standard-family record in docs/max-flow.md includes a scaling-Dinic
 * win on the Washington Dinic killer; the job-1 contenders below investigate that
 * loss, sparse-random recovery and residual memory without changing the library.
 */
/** @brief Alternative implementations for comparison and independent validation. */
namespace atl::experimental {
	namespace detail {
		/** @brief Untimed diagnostics; scans count arc inspections, pushes count arc updates. */
		struct flow_counters {
			uint64 pushes = 0, relabels = 0, global_relabels = 0, gap_events = 0;
			uint64 discharges = 0, arc_scans = 0, bfs_scans = 0, gap_vertices = 0;
			uint64 augmentations = 0, region_scans = 0, region_vertices = 0;
		};

		/** @brief Internal experiment knobs, never public API policy parameters. */
		enum class relabel_policy { baseline,
									half,
									eighth,
									work };

		[[nodiscard]] constexpr uint32 relabel_period(relabel_policy policy, uint32 n) {
			if (policy == relabel_policy::half) return (std::max)(uint32(1), n / 2);
			if (policy == relabel_policy::eighth) return (std::max)(uint32(1), n / 8);
			return n;
		}

		template<relabel_policy Policy, bool Count, graph::flow_value F>
		constexpr void drain(graph::detail::residual<F> &net, std::vector<F> &excess, graph::vertex_id root, graph::vertex_id still_a,
							 graph::vertex_id still_b, [[maybe_unused]] flow_counters &counts) {
			auto const n = uint32(net.offset.size() - 1);
			std::vector<uint32> height(n, n), it(net.offset.begin(), net.offset.end() - 1);
			std::vector<uint32> bucket_head(n, graph::none);
			// written before every read: entries on insertion, list heads by global_relabel
			graph::detail::raw_vector<uint32> bucket_next(n), gap_next(std::size_t(2) * n), gap_prev(std::size_t(2) * n);
			uint32 hi = 0, gap_highest = 0;

			auto const enqueue = [&](uint32 v) {
				bucket_next[v] = bucket_head[height[v]];
				bucket_head[height[v]] = v;
				hi = (std::max)(hi, height[v]);
			};
			auto const gap_insert = [&](uint32 v, uint32 h) {
				gap_next[v] = gap_next[n + h];
				gap_prev[v] = n + h;
				gap_next[n + h] = v;
				gap_prev[gap_next[v]] = v;
				gap_highest = (std::max)(gap_highest, h);
			};
			auto const gap_erase = [&](uint32 v) {
				gap_next[gap_prev[v]] = gap_next[v];
				gap_prev[gap_next[v]] = gap_prev[v];
			};
			auto const push = [&](uint32 a, F amount) {
				if constexpr (Count) ++counts.pushes;
				uint32 const w = net.head[a];
				if (amount > 0 && excess[w] == 0 && w != still_a && w != still_b && height[w] < n)
					enqueue(w);
				net.capacity[a] -= amount;
				net.capacity[net.mate[a]] += amount;
				excess[net.head[net.mate[a]]] -= amount;
				excess[w] += amount;
			};

			std::vector<uint32> queue;
			queue.reserve(n);
			auto const global_relabel = [&] {
				if constexpr (Count) ++counts.global_relabels;
				std::ranges::fill(height, n); // unreachable to the root: dead
				height[root] = 0;
				queue.assign(1, root);
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const w = queue[at];
					for (uint32 a = net.offset[w]; a < net.offset[w + 1]; ++a) {
						if constexpr (Count) ++counts.bfs_scans;
						uint32 const x = net.head[a]; // mate[a] is the arc x -> w
						// the cheap label test first spares the scattered mate lookup
						if (height[x] == n && x != root && net.capacity[net.mate[a]] > 0) {
							height[x] = height[w] + 1;
							queue.push_back(x);
						}
					}
				}
				std::ranges::fill(bucket_head, graph::none);
				for (uint32 h = 0; h < n; ++h) gap_next[n + h] = gap_prev[n + h] = n + h;
				hi = gap_highest = 0;
				for (uint32 v = 0; v < n; ++v) {
					it[v] = net.offset[v];
					if (height[v] < n) {
						gap_insert(v, height[v]);
						if (excess[v] > 0 && v != still_a && v != still_b) enqueue(v);
					}
				}
			};
			global_relabel();

			uint64 work = 0;
			[[maybe_unused]] uint64 const work_limit = uint64(n) + uint64(2) * net.head.size();
			uint32 lift = 0;
			auto const discharge_pass = [&](uint32 u) {
				auto const sweep = [&](uint32 from, uint32 to) {
					for (uint32 a = from; a < to; ++a) {
						if constexpr (Count) ++counts.arc_scans;
						if constexpr (Policy == relabel_policy::work) ++work;
						if (net.capacity[a] <= 0) continue;
						uint32 const hw = height[net.head[a]];
						if (height[u] == hw + 1) {
							push(a, (std::min)(excess[u], net.capacity[a]));
							if (excess[u] == 0) {
								it[u] = a;
								return true;
							}
						} else if (hw + 1 < lift) {
							lift = hw + 1;
						}
					}
					return false;
				};
				lift = n;
				return sweep(it[u], net.offset[u + 1]) || sweep(net.offset[u], it[u]);
			};

			// Highest-first order lets one unit at a time run down a chain
			// that sits above the vertices still feeding it, which is
			// quadratic on AK networks. After every 16n highest-first
			// discharge attempts, a budget of n pops and height-cursor steps
			// sweeps the heights downward instead;
			// a vertex relabeled during the sweep waits for the next round,
			// so excess arriving at a chain head merges before moving on.
			uint32 relabels = 0, level = 0;
			bool sweeping = false;
			uint64 budget = uint64(16) * n;
			for (;;) {
				if (budget == 0) {
					sweeping = !sweeping;
					budget = sweeping ? uint64(n) : uint64(16) * n;
					level = 0;
				}
				--budget;
				while (hi > 0 && bucket_head[hi] == graph::none) --hi;
				if (sweeping) {
					// cursor steps share the pop budget, so a sweep costs O(n)
					while (level > 0 && bucket_head[level] == graph::none) {
						--level;
						if (budget > 0) --budget;
					}
					if (level == 0) level = hi; // a round ended: restart from the top
				} else {
					level = hi;
				}
				uint32 const u = bucket_head[level];
				if (u == graph::none) break; // no live active vertex left
				bucket_head[level] = bucket_next[u];
				if (height[u] >= n) continue; // lifted to death while queued
				if constexpr (Count) ++counts.discharges;
				while (excess[u] > 0 && !discharge_pass(u)) {
					if constexpr (Count) ++counts.relabels;
					uint32 const prior_height = height[u];
					gap_erase(u);
					if (gap_next[n + prior_height] == n + prior_height) {
						if constexpr (Count) ++counts.gap_events;
						// gap: the whole stranded band above it dies at once
						for (uint32 h = prior_height + 1; h <= gap_highest; ++h) {
							for (uint32 v = gap_next[n + h]; v < n; v = gap_next[v]) {
								if constexpr (Count) ++counts.gap_vertices;
								height[v] = n;
							}
							gap_next[n + h] = gap_prev[n + h] = n + h;
						}
						gap_highest = prior_height - 1;
						height[u] = n;
						break;
					}
					if (lift >= n) {
						height[u] = n; // no live target: dead
						break;
					}
					height[u] = lift;
					gap_insert(u, lift);
					hi = (std::max)(hi, lift);
					++relabels;
					bool refresh = false;
					if constexpr (Policy == relabel_policy::work)
						refresh = work >= work_limit;
					else
						refresh = relabels >= relabel_period(Policy, n);
					if (refresh) {
						work = 0;
						relabels = 0;
						global_relabel();
						level = 0;
						break;
					}
					if (sweeping) {
						enqueue(u);
						break;
					}
				}
			}
		}

		template<relabel_policy Policy, bool Count, graph::flow_value F>
		constexpr bool drain_region(graph::detail::residual<F> &net, std::vector<F> &excess, graph::vertex_id source, graph::vertex_id sink, [[maybe_unused]] flow_counters &counts) {
			auto const n = net.offset.size() - 1;
			std::vector<uint32> local(n, graph::none), region{source};
			local[source] = 0;
			for (uint32 v = 0; v < n; ++v) {
				if (excess[v] > 0 && v != sink && local[v] == graph::none) {
					local[v] = uint32(region.size());
					region.push_back(v);
				}
			}
			std::size_t budget = net.head.size() / 8;
			for (std::size_t at = 0; at < region.size(); ++at) {
				uint32 const v = region[at];
				std::size_t const degree = net.offset[v + 1] - net.offset[v];
				if (degree > budget) return false;
				budget -= degree;
				if constexpr (Count) counts.region_scans += degree;
				for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
					uint32 const w = net.head[a];
					if (net.capacity[a] > 0 && local[w] == graph::none) {
						local[w] = uint32(region.size());
						region.push_back(w);
					}
				}
			}
			if (local[sink] != graph::none) return false; // impossible after a maximum preflow

			if constexpr (Count) counts.region_vertices = region.size();
			auto const r = uint32(region.size()); // the dead vertex
			graph::detail::residual<F> sub;
			sub.offset.assign(std::size_t(r) + 2, 0);
			for (uint32 i = 0; i < r; ++i)
				sub.offset[i + 1] = sub.offset[i] + (net.offset[region[i] + 1] - net.offset[region[i]]);
			sub.offset[r + 1] = sub.offset[r];
			sub.head = graph::detail::raw_vector<uint32>(sub.offset[r]);
			sub.mate = graph::detail::raw_vector<uint32>(sub.offset[r]);
			sub.capacity = graph::detail::raw_vector<F>(sub.offset[r]);
			for (uint32 i = 0; i < r; ++i) {
				for (uint32 a = net.offset[region[i]], b = sub.offset[i]; b < sub.offset[i + 1]; ++a, ++b) {
					uint32 const w = local[net.head[a]];
					sub.capacity[b] = net.capacity[a];
					if (w == graph::none) { // no residual leaves the region
						sub.head[b] = r;
						sub.mate[b] = b;
					} else {
						sub.head[b] = w;
						sub.mate[b] = sub.offset[w] + (net.mate[a] - net.offset[net.head[a]]);
					}
				}
			}
			std::vector<F> sub_excess(std::size_t(r) + 1, 0);
			for (uint32 i = 0; i < r; ++i) sub_excess[i] = excess[region[i]];
			drain<Policy, Count>(sub, sub_excess, 0, 0, 0, counts);
			for (uint32 i = 0; i < r; ++i) {
				excess[region[i]] = sub_excess[i];
				std::copy(sub.capacity.begin() + sub.offset[i], sub.capacity.begin() + sub.offset[i + 1],
						  net.capacity.begin() + net.offset[region[i]]);
			}
			return true;
		}

		template<bool Count, graph::flow_value F, graph::capacitated_edge_list EdgeList>
		[[nodiscard]] constexpr auto isap(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink,
										  [[maybe_unused]] flow_counters &counts) {
			atl_assert(source < n && sink < n && source != sink);
			graph::detail::residual<F> net(n, edges);
			graph::max_flow_result<F> r;

			std::vector<uint32> dist(n, uint32(n)), gap(n + 1, 0), it(net.offset.begin(), net.offset.end() - 1);
			{
				std::vector<uint32> queue{sink};
				dist[sink] = 0;
				if constexpr (Count) ++counts.global_relabels;
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const w = queue[at];
					for (uint32 a = net.offset[w]; a < net.offset[w + 1]; ++a) {
						if constexpr (Count) ++counts.bfs_scans;
						uint32 const x = net.head[a]; // mate[a] is the arc x -> w
						if (net.capacity[net.mate[a]] > 0 && dist[x] == n && x != sink) {
							dist[x] = dist[w] + 1;
							queue.push_back(x);
						}
					}
				}
			}
			for (uint32 v = 0; v < n; ++v)
				if (dist[v] < n) ++gap[dist[v]];

			std::vector<uint32> path;
			uint32 v = source;
			while (dist[source] < n) {
				if (v == sink) {
					if constexpr (Count) ++counts.augmentations;
					F push = (std::numeric_limits<F>::max)();
					std::size_t cut = 0; // shallowest bottleneck: the retreat point
					for (std::size_t j = 0; j < path.size(); ++j)
						if (net.capacity[path[j]] < push) {
							push = net.capacity[path[j]];
							cut = j;
						}
					for (uint32 const a : path) {
						if constexpr (Count) ++counts.pushes;
						net.capacity[a] -= push;
						net.capacity[net.mate[a]] += push;
					}
					atl_assert(push <= (std::numeric_limits<F>::max)() - r.value);
					r.value += push;
					v = net.head[net.mate[path[cut]]];
					path.resize(cut);
					continue;
				}
				bool has_advanced = false;
				if constexpr (Count) ++counts.discharges;
				for (; it[v] < net.offset[v + 1]; ++it[v]) {
					if constexpr (Count) ++counts.arc_scans;
					uint32 const a = it[v];
					if (net.capacity[a] > 0 && dist[v] == dist[net.head[a]] + 1) {
						path.push_back(a);
						v = net.head[a];
						has_advanced = true;
						break;
					}
				}
				if (has_advanced) continue;
				if constexpr (Count) ++counts.relabels;
				uint32 lifted = uint32(n); // relabel to one above the closest residual neighbor
				for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
					if constexpr (Count) ++counts.arc_scans;
					if (net.capacity[a] > 0) lifted = (std::min)(lifted, dist[net.head[a]] + 1);
				}
				if (--gap[dist[v]] == 0) {
					if constexpr (Count) ++counts.gap_events;
					break;
				} // level empty: the sink is cut off
				dist[v] = (std::min<uint32>)(lifted, uint32(n));
				if (dist[v] < n) ++gap[dist[v]];
				it[v] = net.offset[v];
				if (v != source) {
					v = net.head[net.mate[path.back()]];
					path.pop_back();
				}
			}

			r.source_side = graph::detail::source_side(net, source);
			r.edge_flow = graph::detail::edge_flows(net);
			return r;
		}

		/** @brief Borrow input topology/capacities, store one flow per edge and CSR edge IDs.
		 * 16 bytes/input edge for int64 flow, plus 4(n+1) bytes; no mate or output map.
		 * Requires stable random access only during the call. Never retains caller storage.
		 */
		template<graph::flow_value F, typename EdgeList>
		struct borrowed_residual {
			EdgeList const &edges;
			std::vector<uint32> offset, arc;
			std::vector<F> flow;

			constexpr borrowed_residual(std::size_t n, EdgeList const &input) : edges(input) {
				atl_assert(n < (std::size_t(1) << 31));
				auto const m = graph::detail::checked_edge_count(edges, (std::numeric_limits<uint32>::max)() / 2);
				offset.assign(n + 1, 0);
				for (auto const &e : edges) {
					atl_assert(graph::source(e) < n && graph::target(e) < n && graph::capacity(e) >= 0);
					++offset[graph::source(e) + 1];
					++offset[graph::target(e) + 1];
				}
				for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
				arc.resize(2 * m);
				flow.assign(m, 0);
				std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
				uint32 id = 0;
				for (auto const &e : edges) {
					arc[cursor[graph::source(e)]++] = id++;
					arc[cursor[graph::target(e)]++] = id++;
				}
			}

			[[nodiscard]] constexpr decltype(auto) edge(uint32 id) const {
				return std::ranges::begin(edges)[std::ranges::range_difference_t<EdgeList const>(id / 2)];
			}

			[[nodiscard]] constexpr uint32 head(uint32 a) const {
				uint32 const id = arc[a];
				return id & 1 ? graph::source(edge(id)) : graph::target(edge(id));
			}

			[[nodiscard]] constexpr uint32 tail(uint32 a) const {
				uint32 const id = arc[a];
				return id & 1 ? graph::target(edge(id)) : graph::source(edge(id));
			}

			[[nodiscard]] constexpr F capacity(uint32 a) const {
				uint32 const id = arc[a];
				return id & 1 ? flow[id / 2] : F(graph::capacity(edge(id))) - flow[id / 2];
			}

			[[nodiscard]] constexpr F reverse_capacity(uint32 a) const {
				uint32 const id = arc[a];
				return id & 1 ? F(graph::capacity(edge(id))) - flow[id / 2] : flow[id / 2];
			}

			constexpr void push(uint32 a, F amount) {
				uint32 const id = arc[a];
				if (id & 1)
					flow[id / 2] -= amount;
				else
					flow[id / 2] += amount;
			}

			[[nodiscard]] constexpr auto source_side(graph::vertex_id source) const {
				std::vector<uint8> seen(offset.size() - 1, 0);
				std::vector<uint32> queue{source};
				seen[source] = 1;
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const v = queue[at];
					for (uint32 a = offset[v]; a < offset[v + 1]; ++a) {
						uint32 const w = head(a);
						if (!seen[w] && capacity(a) > 0) {
							seen[w] = 1;
							queue.push_back(w);
						}
					}
				}
				return seen;
			}
		};

		template<relabel_policy Policy, bool Count, bool Linked = false, typename Net, graph::flow_value F>
		constexpr void compact_drain(Net &net, std::vector<F> &excess, graph::vertex_id root, graph::vertex_id still_a,
									 graph::vertex_id still_b, [[maybe_unused]] flow_counters &counts) {
			auto const n = uint32(net.offset.size() - 1);
			std::vector<uint32> height(n, n), it(net.offset.begin(), net.offset.end() - 1);
			std::vector<uint32> bucket_head(n, graph::none);
			// written before every read: entries on insertion, list heads by global_relabel
			graph::detail::raw_vector<uint32> bucket_next(n);
			std::vector<uint32> gap_count(Linked ? 0 : n, 0);
			graph::detail::raw_vector<uint32> gap_next(Linked ? std::size_t(2) * n : 0), gap_prev(Linked ? std::size_t(2) * n : 0);
			uint32 hi = 0, gap_highest = 0;

			auto const enqueue = [&](uint32 v) {
				bucket_next[v] = bucket_head[height[v]];
				bucket_head[height[v]] = v;
				hi = (std::max)(hi, height[v]);
			};
			auto const gap_insert = [&]([[maybe_unused]] uint32 v, uint32 h) {
				if constexpr (Linked) {
					gap_next[v] = gap_next[n + h];
					gap_prev[v] = n + h;
					gap_next[n + h] = v;
					gap_prev[gap_next[v]] = v;
				} else
					++gap_count[h];
				gap_highest = (std::max)(gap_highest, h);
			};
			auto const gap_erase = [&](uint32 v) {
				if constexpr (Linked) {
					gap_next[gap_prev[v]] = gap_next[v];
					gap_prev[gap_next[v]] = gap_prev[v];
				} else
					--gap_count[height[v]];
			};
			auto const gap_empty = [&](uint32 h) {
				if constexpr (Linked)
					return gap_next[n + h] == n + h;
				else
					return gap_count[h] == 0;
			};
			auto const push = [&](uint32 a, F amount) {
				if constexpr (Count) ++counts.pushes;
				uint32 const w = net.head(a);
				if (amount > 0 && excess[w] == 0 && w != still_a && w != still_b && height[w] < n)
					enqueue(w);
				net.push(a, amount);
				excess[net.tail(a)] -= amount;
				excess[w] += amount;
			};

			std::vector<uint32> queue;
			queue.reserve(n);
			auto const global_relabel = [&] {
				if constexpr (Count) ++counts.global_relabels;
				std::ranges::fill(height, n); // unreachable to the root: dead
				height[root] = 0;
				queue.assign(1, root);
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const w = queue[at];
					for (uint32 a = net.offset[w]; a < net.offset[w + 1]; ++a) {
						if constexpr (Count) ++counts.bfs_scans;
						uint32 const x = net.head(a); // mate[a] is the arc x -> w
						// the cheap label test first spares the scattered mate lookup
						if (height[x] == n && x != root && net.reverse_capacity(a) > 0) {
							height[x] = height[w] + 1;
							queue.push_back(x);
						}
					}
				}
				std::ranges::fill(bucket_head, graph::none);
				if constexpr (Linked) {
					for (uint32 h = 0; h < n; ++h) gap_next[n + h] = gap_prev[n + h] = n + h;
				} else
					std::ranges::fill(gap_count, uint32(0));
				hi = gap_highest = 0;
				for (uint32 v = 0; v < n; ++v) {
					it[v] = net.offset[v];
					if (height[v] < n) {
						gap_insert(v, height[v]);
						if (excess[v] > 0 && v != still_a && v != still_b) enqueue(v);
					}
				}
			};
			global_relabel();

			uint64 work = 0;
			[[maybe_unused]] uint64 const work_limit = uint64(n) + uint64(2) * net.arc.size();
			uint32 lift = 0;
			auto const discharge_pass = [&](uint32 u) {
				auto const sweep = [&](uint32 from, uint32 to) {
					for (uint32 a = from; a < to; ++a) {
						if constexpr (Count) ++counts.arc_scans;
						if constexpr (Policy == relabel_policy::work) ++work;
						if (net.capacity(a) <= 0) continue;
						uint32 const hw = height[net.head(a)];
						if (height[u] == hw + 1) {
							push(a, (std::min)(excess[u], net.capacity(a)));
							if (excess[u] == 0) {
								it[u] = a;
								return true;
							}
						} else if (hw + 1 < lift) {
							lift = hw + 1;
						}
					}
					return false;
				};
				lift = n;
				return sweep(it[u], net.offset[u + 1]) || sweep(net.offset[u], it[u]);
			};

			// Highest-first order lets one unit at a time run down a chain
			// that sits above the vertices still feeding it, which is
			// quadratic on AK networks. After every 16n highest-first
			// discharge attempts, a budget of n pops and height-cursor steps
			// sweeps the heights downward instead;
			// a vertex relabeled during the sweep waits for the next round,
			// so excess arriving at a chain head merges before moving on.
			uint32 relabels = 0, level = 0;
			bool sweeping = false;
			uint64 budget = uint64(16) * n;
			for (;;) {
				if (budget == 0) {
					sweeping = !sweeping;
					budget = sweeping ? uint64(n) : uint64(16) * n;
					level = 0;
				}
				--budget;
				while (hi > 0 && bucket_head[hi] == graph::none) --hi;
				if (sweeping) {
					// cursor steps share the pop budget, so a sweep costs O(n)
					while (level > 0 && bucket_head[level] == graph::none) {
						--level;
						if (budget > 0) --budget;
					}
					if (level == 0) level = hi; // a round ended: restart from the top
				} else {
					level = hi;
				}
				uint32 const u = bucket_head[level];
				if (u == graph::none) break; // no live active vertex left
				bucket_head[level] = bucket_next[u];
				if (height[u] >= n) continue; // lifted to death while queued
				if constexpr (Count) ++counts.discharges;
				while (excess[u] > 0 && !discharge_pass(u)) {
					if constexpr (Count) ++counts.relabels;
					uint32 const prior_height = height[u];
					gap_erase(u);
					if (gap_empty(prior_height)) {
						if constexpr (Count) ++counts.gap_events;
						// gap: the whole stranded band above it dies at once
						if constexpr (Linked) {
							for (uint32 h = prior_height + 1; h <= gap_highest; ++h) {
								for (uint32 v = gap_next[n + h]; v < n; v = gap_next[v]) {
									if constexpr (Count) ++counts.gap_vertices;
									height[v] = n;
								}
								gap_next[n + h] = gap_prev[n + h] = n + h;
							}
						} else {
							// Counts replace the two intrusive gap lists: save 12 bytes/vertex.
							for (uint32 v = 0; v < n; ++v) {
								if (height[v] > prior_height && height[v] < n) {
									if constexpr (Count) ++counts.gap_vertices;
									height[v] = n;
								}
							}
							for (uint32 h = prior_height + 1; h <= gap_highest; ++h) gap_count[h] = 0;
						}
						gap_highest = prior_height - 1;
						height[u] = n;
						break;
					}
					if (lift >= n) {
						height[u] = n; // no live target: dead
						break;
					}
					height[u] = lift;
					gap_insert(u, lift);
					hi = (std::max)(hi, lift);
					++relabels;
					bool refresh = false;
					if constexpr (Policy == relabel_policy::work)
						refresh = work >= work_limit;
					else
						refresh = relabels >= relabel_period(Policy, n);
					if (refresh) {
						work = 0;
						relabels = 0;
						global_relabel();
						level = 0;
						break;
					}
					if (sweeping) {
						enqueue(u);
						break;
					}
				}
			}
		}

		template<bool Count, graph::flow_value F, typename EdgeList>
		[[nodiscard]] constexpr auto compact_isap(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink,
												  [[maybe_unused]] flow_counters &counts) {
			atl_assert(source < n && sink < n && source != sink);
			borrowed_residual<F, EdgeList> net(n, edges);
			graph::max_flow_result<F> r;

			{
				std::vector<uint32> dist(n, uint32(n)), gap(n + 1, 0), it(net.offset.begin(), net.offset.end() - 1);
				{
					std::vector<uint32> queue{sink};
					queue.reserve(n);
					dist[sink] = 0;
					if constexpr (Count) ++counts.global_relabels;
					for (std::size_t at = 0; at < queue.size(); ++at) {
						uint32 const w = queue[at];
						for (uint32 a = net.offset[w]; a < net.offset[w + 1]; ++a) {
							if constexpr (Count) ++counts.bfs_scans;
							uint32 const x = net.head(a); // mate[a] is the arc x -> w
							if (net.reverse_capacity(a) > 0 && dist[x] == n && x != sink) {
								dist[x] = dist[w] + 1;
								queue.push_back(x);
							}
						}
					}
				}
				for (uint32 v = 0; v < n; ++v)
					if (dist[v] < n) ++gap[dist[v]];

				std::vector<uint32> path;
				path.reserve(n);
				uint32 v = source;
				while (dist[source] < n) {
					if (v == sink) {
						if constexpr (Count) ++counts.augmentations;
						F push = (std::numeric_limits<F>::max)();
						std::size_t cut = 0; // shallowest bottleneck: the retreat point
						for (std::size_t j = 0; j < path.size(); ++j)
							if (net.capacity(path[j]) < push) {
								push = net.capacity(path[j]);
								cut = j;
							}
						for (uint32 const a : path) {
							if constexpr (Count) ++counts.pushes;
							net.push(a, push);
						}
						atl_assert(push <= (std::numeric_limits<F>::max)() - r.value);
						r.value += push;
						v = net.tail(path[cut]);
						path.resize(cut);
						continue;
					}
					bool has_advanced = false;
					if constexpr (Count) ++counts.discharges;
					for (; it[v] < net.offset[v + 1]; ++it[v]) {
						if constexpr (Count) ++counts.arc_scans;
						uint32 const a = it[v];
						if (net.capacity(a) > 0 && dist[v] == dist[net.head(a)] + 1) {
							path.push_back(a);
							v = net.head(a);
							has_advanced = true;
							break;
						}
					}
					if (has_advanced) continue;
					if constexpr (Count) ++counts.relabels;
					uint32 lifted = uint32(n); // relabel to one above the closest residual neighbor
					for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
						if constexpr (Count) ++counts.arc_scans;
						if (net.capacity(a) > 0) lifted = (std::min)(lifted, dist[net.head(a)] + 1);
					}
					if (--gap[dist[v]] == 0) {
						if constexpr (Count) ++counts.gap_events;
						break;
					} // level empty: the sink is cut off
					dist[v] = (std::min<uint32>)(lifted, uint32(n));
					if (dist[v] < n) ++gap[dist[v]];
					it[v] = net.offset[v];
					if (v != source) {
						v = net.tail(path.back());
						path.pop_back();
					}
				}
			}
			r.source_side = net.source_side(source);
			r.edge_flow = std::move(net.flow);
			return r;
		}

		/** @brief Region-local CSR slots pointing into the original borrowed residual.
		 * Capacities and input-edge flows are shared, so recovery needs no capacity
		 * copy or copy-back and no reverse-arc index array. Outside heads are dead.
		 */
		template<typename Net>
		struct borrowed_region {
			Net &net;
			std::vector<uint32> const &local;
			std::vector<uint32> offset, arc;
			uint32 dead;

			constexpr borrowed_region(Net &network, std::vector<uint32> const &mapping, std::vector<uint32> const &vertices)
				: net(network), local(mapping), offset(vertices.size() + 2, 0), dead(uint32(vertices.size())) {
				std::size_t count = 0;
				for (uint32 const v : vertices) count += net.offset[v + 1] - net.offset[v];
				arc.reserve(count);
				for (uint32 i = 0; i < dead; ++i) {
					uint32 const v = vertices[i];
					for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) arc.push_back(a);
					offset[i + 1] = uint32(arc.size());
				}
				offset[dead + 1] = offset[dead];
			}

			[[nodiscard]] constexpr uint32 head(uint32 a) const {
				uint32 const w = local[net.head(arc[a])];
				return w == graph::none ? dead : w;
			}

			[[nodiscard]] constexpr uint32 tail(uint32 a) const { return local[net.tail(arc[a])]; }

			[[nodiscard]] constexpr auto capacity(uint32 a) const { return net.capacity(arc[a]); }

			[[nodiscard]] constexpr auto reverse_capacity(uint32 a) const {
				using F = decltype(net.capacity(arc[a]));
				return head(a) == dead ? F(0) : net.reverse_capacity(arc[a]);
			}

			template<typename F>
			constexpr void push(uint32 a, F amount) { net.push(arc[a], amount); }
		};

		template<bool Linked, graph::flow_value F, typename EdgeList>
		constexpr bool compact_drain_region(borrowed_residual<F, EdgeList> &net, std::vector<F> &excess,
											graph::vertex_id source, graph::vertex_id sink) {
			auto const n = net.offset.size() - 1;
			std::vector<uint32> local(n, graph::none), region{source};
			local[source] = 0;
			for (uint32 v = 0; v < n; ++v) {
				if (v != sink && excess[v] > 0 && local[v] == graph::none) {
					local[v] = uint32(region.size());
					region.push_back(v);
				}
			}
			std::size_t budget = net.arc.size() / 8;
			for (std::size_t at = 0; at < region.size(); ++at) {
				uint32 const v = region[at];
				std::size_t const degree = net.offset[v + 1] - net.offset[v];
				if (degree > budget) return false;
				budget -= degree;
				for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
					uint32 const w = net.head(a);
					if (net.capacity(a) > 0 && local[w] == graph::none) {
						local[w] = uint32(region.size());
						region.push_back(w);
					}
				}
			}
			if (local[sink] != graph::none) return false;
			borrowed_region sub(net, local, region);
			std::vector<F> sub_excess(region.size() + 1, 0);
			for (std::size_t i = 0; i < region.size(); ++i) sub_excess[i] = excess[region[i]];
			flow_counters counts;
			compact_drain<relabel_policy::baseline, false, Linked>(sub, sub_excess, 0, 0, 0, counts);
			for (std::size_t i = 0; i < region.size(); ++i) excess[region[i]] = sub_excess[i];
			return true;
		}

		template<typename F, typename EdgeList, bool Linked = false, bool Regional = false>
		[[nodiscard]] constexpr auto compact_hlpp(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
			atl_assert(source < n && sink < n && source != sink);
			borrowed_residual<F, EdgeList> net(n, edges);
			graph::max_flow_result<F> result;
			{
				std::vector<F> excess(n, 0);
				[[maybe_unused]] F saturated = 0;
				for (uint32 a = net.offset[source]; a < net.offset[source + 1]; ++a) {
					uint32 const w = net.head(a);
					F const amount = net.capacity(a);
					if (w == source || amount <= 0) continue;
					atl_assert(amount <= (std::numeric_limits<F>::max)() - saturated && ((saturated += amount), true));
					excess[w] += amount;
					net.push(a, amount);
				}
				flow_counters counts;
				compact_drain<relabel_policy::baseline, false, Linked>(net, excess, sink, source, sink, counts);
				bool pending = false;
				for (uint32 v = 0; v < n; ++v)
					if (v != source && v != sink && excess[v] > 0) {
						pending = true;
						break;
					}
				if (pending) {
					if constexpr (Regional) {
						if (!compact_drain_region<Linked>(net, excess, source, sink))
							compact_drain<relabel_policy::baseline, false, Linked>(net, excess, source, source, sink, counts);
					} else
						compact_drain<relabel_policy::baseline, false, Linked>(net, excess, source, source, sink, counts);
				}
				result.value = excess[sink];
			}
			result.source_side = net.source_side(source);
			result.edge_flow = std::move(net.flow);
			return result;
		}

		/** @brief A monotone recovery view: only reverse arcs of input edges may push.
		 * Every positive-excess vertex can reach the source in this view: a closed
		 * set without the source has nonpositive net inflow, contradicting positive
		 * excess. The sink has no outgoing flow, so it cannot trap a recovery path.
		 * Cancellation preserves the preflow invariant and can only remove view arcs.
		 */
		template<graph::flow_value F>
		struct flow_support {
			graph::detail::residual<F> &net;
			std::vector<uint32> const &offset;
			graph::detail::raw_vector<uint32> const &arc;
			std::vector<uint64> reverse_bits;

			explicit constexpr flow_support(graph::detail::residual<F> &network)
				: net(network), offset(net.offset), arc(net.head), reverse_bits((net.head.size() + 63) / 64, 0) {
				for (uint32 const a : net.input_arc) reverse_bits[a / 64] |= uint64(1) << (a % 64);
			}

			[[nodiscard]] constexpr bool reverse(uint32 a) const { return (reverse_bits[a / 64] >> (a % 64)) & 1; }

			[[nodiscard]] constexpr uint32 head(uint32 a) const { return net.head[a]; }

			[[nodiscard]] constexpr uint32 tail(uint32 a) const { return net.head[net.mate[a]]; }

			[[nodiscard]] constexpr F capacity(uint32 a) const { return reverse(a) ? net.capacity[a] : F(0); }

			[[nodiscard]] constexpr F reverse_capacity(uint32 a) const {
				uint32 const b = net.mate[a];
				return reverse(b) ? net.capacity[b] : F(0);
			}

			constexpr void push(uint32 a, F amount) {
				atl_assert(reverse(a));
				net.capacity[a] -= amount;
				net.capacity[net.mate[a]] += amount;
			}
		};

		/** @brief The complement of sink reverse-reachability is also a minimum cut.
		 * On source-heavy cuts this can inspect far fewer arcs than a source BFS.
		 * The returned certificate need not be the canonical source-reachable cut.
		 */
		template<graph::flow_value F>
		[[nodiscard]] constexpr auto sink_cut(graph::detail::residual<F> const &net, graph::vertex_id sink) {
			std::vector<uint8> side(net.offset.size() - 1, 1);
			std::vector<uint32> queue{sink};
			side[sink] = 0;
			for (std::size_t at = 0; at < queue.size(); ++at) {
				uint32 const v = queue[at];
				for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
					uint32 const w = net.head[a];
					if (side[w] && net.capacity[net.mate[a]] > 0) {
						side[w] = 0;
						queue.push_back(w);
					}
				}
			}
			return side;
		}

		template<typename F, graph::capacitated_edge_list EdgeList>
		[[nodiscard]] constexpr auto hlpp_support(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
			atl_assert(source < n && sink < n && source != sink);
			graph::detail::residual<F> net(n, edges);
			graph::max_flow_result<F> result;
			{
				std::vector<F> excess(n, 0);
				[[maybe_unused]] F saturated = 0;
				for (uint32 a = net.offset[source]; a < net.offset[source + 1]; ++a) {
					uint32 const w = net.head[a];
					if (w == source || net.capacity[a] <= 0) continue;
					atl_assert(net.capacity[a] <= (std::numeric_limits<F>::max)() - saturated && ((saturated += net.capacity[a]), true));
					excess[w] += net.capacity[a];
					net.capacity[net.mate[a]] += net.capacity[a];
					net.capacity[a] = 0;
				}
				flow_counters counts;
				drain<relabel_policy::eighth, false>(net, excess, sink, source, sink, counts);
				bool pending = false;
				for (uint32 v = 0; v < n; ++v)
					if (v != source && v != sink && excess[v] > 0) {
						pending = true;
						break;
					}
				if (pending) {
					flow_support<F> support(net);
					compact_drain<relabel_policy::baseline, false>(support, excess, source, source, sink, counts);
				}
				result.value = excess[sink];
			}
			result.source_side = sink_cut(net, sink);
			result.edge_flow = graph::detail::edge_flows(net);
			return result;
		}

		template<relabel_policy Policy, bool Direct, typename F, graph::capacitated_edge_list EdgeList, bool SinkCut = false>
		[[nodiscard]] constexpr auto hlpp(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
			atl_assert(source < n && sink < n && source != sink);
			graph::detail::residual<F> net(n, edges);
			std::vector<F> excess(n, 0);
			[[maybe_unused]] F saturated = 0;
			for (uint32 a = net.offset[source]; a < net.offset[source + 1]; ++a) {
				uint32 const w = net.head[a];
				if (w == source || net.capacity[a] <= 0) continue;
				atl_assert(net.capacity[a] <= (std::numeric_limits<F>::max)() - saturated
						   && ((saturated += net.capacity[a]), true));
				excess[w] += net.capacity[a];
				net.capacity[net.mate[a]] += net.capacity[a];
				net.capacity[a] = 0;
			}
			flow_counters counts;
			drain<Policy, false>(net, excess, sink, source, sink, counts);
			if constexpr (Direct) {
				bool pending = false;
				for (uint32 v = 0; v < n; ++v)
					if (v != source && v != sink && excess[v] > 0) {
						pending = true;
						break;
					}
				if (pending) drain<Policy, false>(net, excess, source, source, sink, counts);
			} else if (!drain_region<Policy, false>(net, excess, source, sink, counts)) {
				drain<Policy, false>(net, excess, source, source, sink, counts);
			}
			graph::max_flow_result<F> result;
			result.value = excess[sink];
			if constexpr (SinkCut)
				result.source_side = sink_cut(net, sink);
			else
				result.source_side = graph::detail::source_side(net, source);
			result.edge_flow = graph::detail::edge_flows(net);
			return result;
		}
	}

	/**
	 * @brief Edmonds–Karp: repeatedly push along a BFS-shortest augmenting
	 *        path — the readable reference the faster contenders are raced
	 *        against, not a candidate itself.
	 *
	 * The final (failing) BFS's visited set is exactly the source side of a
	 * minimum cut, so the certificate costs nothing extra.
	 * @tparam Flow Computation type, void for `capacity_t<EdgeList>`; semiregular flow_value
	 * accepting implicit integer zero and constructible from scanned capacities
	 * (integer-only for capacity scaling).
	 * @tparam EdgeList Const forward capacity range without lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed edges; loops and parallel edges are supported.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre source, sink < n < 2^31, source != sink, at most UINT32_MAX/2 edges;
	 * endpoints < n and capacities >= 0 (asserted). Conversions must be exact;
	 * the maximum value must fit Flow (accumulation asserted). Floating arithmetic
	 * obeys atl::graph::max_flow's finite/exact intermediate requirements.
	 * @return Owned feasible per-input-edge flow and minimum-cut certificate.
	 * @note Uses O(n+m) heap storage and O(1) call stack; no recursion per vertex.
	 * Allocation failures propagate.
	 * @complexity O(n m^2 + n + m)
	 */
	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_edmonds_karp(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		using F = graph::detail::flow_t<Flow, EdgeList>;
		atl_assert(source < n && sink < n && source != sink);
		graph::detail::residual<F> net(n, edges);
		graph::max_flow_result<F> r;

		std::vector<uint32> in_arc(n);
		std::vector<uint8> seen(n);
		std::vector<uint32> queue;
		queue.reserve(n);
		for (;;) {
			std::ranges::fill(seen, uint8(0));
			queue.assign(1, source);
			seen[source] = 1;
			for (std::size_t at = 0; at < queue.size() && !seen[sink]; ++at) {
				uint32 const v = queue[at];
				for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
					uint32 const w = net.head[a];
					if (net.capacity[a] > 0 && !seen[w]) {
						seen[w] = 1;
						in_arc[w] = a;
						queue.push_back(w);
					}
				}
			}
			if (!seen[sink]) break;
			F push = (std::numeric_limits<F>::max)();
			for (uint32 v = sink; v != source; v = net.head[net.mate[in_arc[v]]])
				push = (std::min)(push, net.capacity[in_arc[v]]);
			for (uint32 v = sink; v != source; v = net.head[net.mate[in_arc[v]]]) {
				net.capacity[in_arc[v]] -= push;
				net.capacity[net.mate[in_arc[v]]] += push;
			}
			atl_assert(push <= (std::numeric_limits<F>::max)() - r.value);
			r.value += push;
		}

		r.source_side = std::move(seen);
		r.edge_flow = graph::detail::edge_flows(net);
		return r;
	}

	/**
	 * @brief Dinic's algorithm: BFS level phases (stopped the moment the sink
	 *        is labeled — deeper vertices cannot lie on an admissible path) +
	 *        blocking flow found by an iterative DFS with current-arc
	 *        pointers; each augmentation remembers its shallowest bottleneck
	 *        arc, so the retreat is free.
	 *
	 * The final (failing, complete) level BFS marks exactly the source side
	 * of a minimum cut. On the recorded grid it takes 3340 ms versus 162 ms for HLPP.
	 * @tparam Flow Computation type, void for `capacity_t<EdgeList>`; semiregular flow_value
	 * accepting implicit integer zero and constructible from scanned capacities
	 * (integer-only for capacity scaling).
	 * @tparam EdgeList Const forward capacity range without lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed edges; loops and parallel edges are supported.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre source, sink < n < 2^31, source != sink, at most UINT32_MAX/2 edges;
	 * endpoints < n and capacities >= 0 (asserted). Conversions must be exact;
	 * the maximum value must fit Flow (accumulation asserted). Floating arithmetic
	 * obeys atl::graph::max_flow's finite/exact intermediate requirements.
	 * @return Owned feasible per-input-edge flow and minimum-cut certificate.
	 * @note Uses O(n+m) heap storage and O(1) call stack; no recursion per vertex.
	 * Allocation failures propagate.
	 * @complexity O(n^2 m + n + m) in general, but the bounds for unit-capacity networks are
	 *             the specialized ones: O(m sqrt(n)) on unit-capacity
	 *             bipartite graphs (plus O(n) initialization, where it *is* Hopcroft–Karp) and
	 *             O(n + m min(n^(2/3), sqrt(m))) on unit-capacity graphs
	 */
	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_dinic(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		using F = graph::detail::flow_t<Flow, EdgeList>;
		atl_assert(source < n && sink < n && source != sink);
		graph::detail::residual<F> net(n, edges);
		graph::max_flow_result<F> r;

		std::vector<uint32> level(n), it(n), queue, path;
		queue.reserve(n);
		auto const leveled = [&] {
			std::ranges::fill(level, graph::none);
			queue.assign(1, source);
			level[source] = 0;
			for (std::size_t at = 0; at < queue.size(); ++at) {
				uint32 const v = queue[at];
				for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
					uint32 const w = net.head[a];
					if (net.capacity[a] > 0 && level[w] == graph::none) {
						level[w] = level[v] + 1;
						if (w == sink) return true;
						queue.push_back(w);
					}
				}
			}
			return false;
		};

		while (leveled()) {
			for (uint32 v = 0; v < n; ++v) it[v] = net.offset[v];
			path.clear();
			uint32 v = source;
			for (;;) {
				if (v == sink) {
					F push = (std::numeric_limits<F>::max)();
					std::size_t cut = 0; // shallowest bottleneck: the retreat point
					for (std::size_t j = 0; j < path.size(); ++j)
						if (net.capacity[path[j]] < push) {
							push = net.capacity[path[j]];
							cut = j;
						}
					for (uint32 const a : path) {
						net.capacity[a] -= push;
						net.capacity[net.mate[a]] += push;
					}
					atl_assert(push <= (std::numeric_limits<F>::max)() - r.value);
					r.value += push;
					v = net.head[net.mate[path[cut]]];
					path.resize(cut);
				} else if (it[v] < net.offset[v + 1]) {
					uint32 const a = it[v];
					if (net.capacity[a] > 0 && level[net.head[a]] == level[v] + 1) {
						path.push_back(a);
						v = net.head[a];
					} else {
						++it[v];
					}
				} else {
					if (v == source) break;
					uint32 const a = path.back(); // dead end: retire the arc that led here
					path.pop_back();
					v = net.head[net.mate[a]];
					++it[v];
				}
			}
		}

		r.source_side.assign(n, 0);
		for (uint32 v = 0; v < n; ++v) r.source_side[v] = level[v] != graph::none;
		r.edge_flow = graph::detail::edge_flows(net);
		return r;
	}

	/**
	 * @brief ISAP (improved shortest augmenting path): one DFS walk guided by
	 *        distance-to-sink lower bounds initialized by reverse BFS and repaired
	 *        incrementally on dead ends — no per-phase BFS like Dinic. The gap heuristic
	 *        terminates the moment a distance level empties (the sink is then
	 *        unreachable below it).
	 *
	 * Sparse random networks take 59.5 ms versus HLPP's 111 ms (record above).
	 * @tparam Flow Computation type, void for `capacity_t<EdgeList>`; semiregular flow_value
	 * accepting implicit integer zero and constructible from scanned capacities
	 * (integer-only for capacity scaling).
	 * @tparam EdgeList Const forward capacity range without lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed edges; loops and parallel edges are supported.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre source, sink < n < 2^31, source != sink, at most UINT32_MAX/2 edges;
	 * endpoints < n and capacities >= 0 (asserted). Conversions must be exact;
	 * the maximum value must fit Flow (accumulation asserted). Floating arithmetic
	 * obeys atl::graph::max_flow's finite/exact intermediate requirements.
	 * @return Owned feasible per-input-edge flow and minimum-cut certificate.
	 * @note Uses O(n+m) heap storage and O(1) call stack; no recursion per vertex.
	 * Allocation failures propagate.
	 * @complexity O(n^2 m + n + m) worst case
	 */
	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_isap(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		using F = graph::detail::flow_t<Flow, EdgeList>;
		detail::flow_counters counts;
		return detail::isap<false, F>(n, edges, source, sink, counts);
	}

	/**
	 * @brief Capacity-scaling Edmonds–Karp: augment only along paths of
	 *        bottleneck >= Delta, halving Delta from the largest power of two
	 *        under the maximum capacity down to 1, replacing value-dependent
	 *        behavior.
	 *
	 * Integer capacities only (rejected at compile time otherwise): the Delta
	 * ladder and its termination argument have no floating-point meaning.
	 * Excluded from timing: a test oracle, too slow for the race
	 * sizes; capacity scaling is timed through scaling Dinic instead.
	 * @tparam Flow Computation type, void for `capacity_t<EdgeList>`; semiregular flow_value
	 * accepting implicit integer zero and constructible from scanned capacities
	 * (integer-only for capacity scaling).
	 * @tparam EdgeList Const forward capacity range without lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed edges; loops and parallel edges are supported.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre source, sink < n < 2^31, source != sink, at most UINT32_MAX/2 edges;
	 * endpoints < n and capacities >= 0 (asserted). Conversions must be exact;
	 * the maximum value must fit Flow (accumulation asserted). Floating arithmetic
	 * obeys atl::graph::max_flow's finite/exact intermediate requirements.
	 * @return Owned feasible per-input-edge flow and minimum-cut certificate.
	 * @note Uses O(n+m) heap storage and O(1) call stack; no recursion per vertex.
	 * Allocation failures propagate.
	 * @complexity O((n+m) m log(U+1) + n + m)
	 */
	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>
				 && (atl::integral<graph::detail::flow_t<Flow, EdgeList>>
					 || (std::integral<graph::detail::flow_t<Flow, EdgeList>>
						 && !std::same_as<graph::detail::flow_t<Flow, EdgeList>, bool>)))
	[[nodiscard]] constexpr auto max_flow_by_capacity_scaling_edmonds_karp(std::size_t n, EdgeList const &edges, graph::vertex_id source,
																		   graph::vertex_id sink) {
		using F = graph::detail::flow_t<Flow, EdgeList>;
		atl_assert(source < n && sink < n && source != sink);
		graph::detail::residual<F> net(n, edges);
		graph::max_flow_result<F> r;

		F top = 0;
		for (auto const c : net.capacity) top = (std::max)(top, c);
		std::vector<uint32> in_arc(n), queue;
		std::vector<uint8> seen(n);
		queue.reserve(n);
		F first_delta = top > 0 ? F(1) : F(0);
		while (first_delta > 0 && first_delta <= top / 2) first_delta = F(first_delta * 2);
		for (F delta = first_delta; delta >= 1; delta = F(delta >> 1)) {
			for (;;) {
				std::ranges::fill(seen, uint8(0));
				queue.assign(1, source);
				seen[source] = 1;
				for (std::size_t at = 0; at < queue.size() && !seen[sink]; ++at) {
					uint32 const v = queue[at];
					for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
						uint32 const w = net.head[a];
						if (net.capacity[a] >= delta && !seen[w]) {
							seen[w] = 1;
							in_arc[w] = a;
							queue.push_back(w);
						}
					}
				}
				if (!seen[sink]) break;
				F push = (std::numeric_limits<F>::max)();
				for (uint32 v = sink; v != source; v = net.head[net.mate[in_arc[v]]])
					push = (std::min)(push, net.capacity[in_arc[v]]);
				for (uint32 v = sink; v != source; v = net.head[net.mate[in_arc[v]]]) {
					net.capacity[in_arc[v]] -= push;
					net.capacity[net.mate[in_arc[v]]] += push;
				}
				atl_assert(push <= (std::numeric_limits<F>::max)() - r.value);
				r.value += push;
			}
		}

		r.source_side = graph::detail::source_side(net, source);
		r.edge_flow = graph::detail::edge_flows(net);
		return r;
	}

	/**
	 * @brief Capacity-scaling Dinic: the level graph and the blocking-flow
	 *        DFS admit only arcs with residual >= Delta, so every
	 *        augmentation moves at least Delta and each scale performs O(m)
	 *        of them.
	 *
	 * Integer capacities only (rejected at compile time otherwise).
	 * Dense high-capacity networks take 270 ms versus 31.3 ms for plain Dinic. The retreat from an augmentation must scan
	 * for the first arc under Delta (not the bottleneck: an earlier arc can
	 * fall below the threshold without being the minimum).
	 * @tparam Flow Computation type, void for `capacity_t<EdgeList>`; semiregular flow_value
	 * accepting implicit integer zero and constructible from scanned capacities
	 * (integer-only for capacity scaling).
	 * @tparam EdgeList Const forward capacity range without lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed edges; loops and parallel edges are supported.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre source, sink < n < 2^31, source != sink, at most UINT32_MAX/2 edges;
	 * endpoints < n and capacities >= 0 (asserted). Conversions must be exact;
	 * the maximum value must fit Flow (accumulation asserted). Floating arithmetic
	 * obeys atl::graph::max_flow's finite/exact intermediate requirements.
	 * @return Owned feasible per-input-edge flow and minimum-cut certificate.
	 * @note Uses O(n+m) heap storage and O(1) call stack; no recursion per vertex.
	 * Allocation failures propagate.
	 * @complexity O(n m log(U+1) + n + m)
	 */
	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>
				 && (atl::integral<graph::detail::flow_t<Flow, EdgeList>>
					 || (std::integral<graph::detail::flow_t<Flow, EdgeList>>
						 && !std::same_as<graph::detail::flow_t<Flow, EdgeList>, bool>)))
	[[nodiscard]] constexpr auto max_flow_by_capacity_scaling_dinic(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		using F = graph::detail::flow_t<Flow, EdgeList>;
		atl_assert(source < n && sink < n && source != sink);
		graph::detail::residual<F> net(n, edges);
		graph::max_flow_result<F> r;

		F top = 0;
		for (auto const c : net.capacity) top = (std::max)(top, c);
		std::vector<uint32> level(n), it(n), queue, path;
		queue.reserve(n);
		F first_delta = top > 0 ? F(1) : F(0);
		while (first_delta > 0 && first_delta <= top / 2) first_delta = F(first_delta * 2);
		for (F delta = first_delta; delta >= 1; delta = F(delta >> 1)) {
			auto const leveled = [&] {
				std::ranges::fill(level, graph::none);
				queue.assign(1, source);
				level[source] = 0;
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const v = queue[at];
					for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
						uint32 const w = net.head[a];
						if (net.capacity[a] >= delta && level[w] == graph::none) {
							level[w] = level[v] + 1;
							if (w == sink) return true;
							queue.push_back(w);
						}
					}
				}
				return false;
			};

			while (leveled()) {
				for (uint32 v = 0; v < n; ++v) it[v] = net.offset[v];
				path.clear();
				uint32 v = source;
				for (;;) {
					if (v == sink) {
						F push = (std::numeric_limits<F>::max)();
						for (uint32 const a : path) push = (std::min)(push, net.capacity[a]);
						for (uint32 const a : path) {
							net.capacity[a] -= push;
							net.capacity[net.mate[a]] += push;
						}
						atl_assert(push <= (std::numeric_limits<F>::max)() - r.value);
						r.value += push;
						std::size_t cut = 0;
						while (net.capacity[path[cut]] >= delta) ++cut;
						v = net.head[net.mate[path[cut]]];
						path.resize(cut);
					} else if (it[v] < net.offset[v + 1]) {
						uint32 const a = it[v];
						if (net.capacity[a] >= delta && level[net.head[a]] == level[v] + 1) {
							path.push_back(a);
							v = net.head[a];
						} else {
							++it[v];
						}
					} else {
						if (v == source) break;
						uint32 const a = path.back();
						path.pop_back();
						v = net.head[net.mate[a]];
						++it[v];
					}
				}
			}
		}

		r.source_side = graph::detail::source_side(net, source);
		r.edge_flow = graph::detail::edge_flows(net);
		return r;
	}

	/** @brief HLPP with a global relabel after max(1,n/2) successful local relabels. Same preconditions and full certificate contract as max_flow. */
	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_hlpp_half(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		return detail::hlpp<detail::relabel_policy::half, false, graph::detail::flow_t<Flow, EdgeList>>(n, edges, source, sink);
	}

	/** @brief HLPP with a global relabel after n+4m discharge arc inspections (at a relabel boundary). Same preconditions and full certificate contract as max_flow. */
	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_hlpp_work(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		return detail::hlpp<detail::relabel_policy::work, false, graph::detail::flow_t<Flow, EdgeList>>(n, edges, source, sink);
	}

	/** @brief HLPP with empty-recovery detection and an in-place second phase, without region copying. Same preconditions and full certificate contract as max_flow. */
	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_hlpp_direct(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		return detail::hlpp<detail::relabel_policy::baseline, true, graph::detail::flow_t<Flow, EdgeList>>(n, edges, source, sink);
	}

	/** @brief ISAP borrowing random-access input and moving its single flow array into the result.
	 * Same arithmetic and certificate contract as max_flow. Extra storage: 16m+20n+O(1) bytes with int64 flow (queues/paths reserve n).
	 */

	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && std::ranges::random_access_range<EdgeList const> && std::ranges::sized_range<EdgeList const>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_compact_isap(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		detail::flow_counters counts;
		return detail::compact_isap<false, graph::detail::flow_t<Flow, EdgeList>>(n, edges, source, sink, counts);
	}

	/** @brief HLPP borrowing random-access input, with count-only gaps and in-place excess recovery.
	 * Gap events scan n labels instead of intrusive lists. Same contract as max_flow.
	 * Extra storage: 16m+36n+O(1) bytes with int64 flow; output flow reuses the working array.
	 */

	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && std::ranges::random_access_range<EdgeList const> && std::ranges::sized_range<EdgeList const>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_compact_hlpp(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		return detail::compact_hlpp<graph::detail::flow_t<Flow, EdgeList>>(n, edges, source, sink);
	}

	/** @brief Capacity-scaling Dinic using borrowed input and a single owned flow array. Integer capacities only.
	 * Extra storage: 16m+20n+O(1) bytes with int64 flow; reserve paths to avoid growth peaks. */
	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && std::ranges::random_access_range<EdgeList const> && std::ranges::sized_range<EdgeList const>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>
				 && (atl::integral<graph::detail::flow_t<Flow, EdgeList>>
					 || (std::integral<graph::detail::flow_t<Flow, EdgeList>>
						 && !std::same_as<graph::detail::flow_t<Flow, EdgeList>, bool>)))
	[[nodiscard]] constexpr auto max_flow_by_compact_scaling_dinic(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		using F = graph::detail::flow_t<Flow, EdgeList>;
		atl_assert(source < n && sink < n && source != sink);
		detail::borrowed_residual<F, EdgeList> net(n, edges);
		graph::max_flow_result<F> r;

		{
			F top = 0;
			for (auto const &edge : edges) top = (std::max)(top, F(graph::capacity(edge)));
			std::vector<uint32> level(n), it(n), queue, path;
			queue.reserve(n);
			path.reserve(n);
			F first_delta = top > 0 ? F(1) : F(0);
			while (first_delta > 0 && first_delta <= top / 2) first_delta = F(first_delta * 2);
			for (F delta = first_delta; delta >= 1; delta = F(delta >> 1)) {
				auto const leveled = [&] {
					std::ranges::fill(level, graph::none);
					queue.assign(1, source);
					level[source] = 0;
					for (std::size_t at = 0; at < queue.size(); ++at) {
						uint32 const v = queue[at];
						for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
							uint32 const w = net.head(a);
							if (net.capacity(a) >= delta && level[w] == graph::none) {
								level[w] = level[v] + 1;
								if (w == sink) return true;
								queue.push_back(w);
							}
						}
					}
					return false;
				};

				while (leveled()) {
					for (uint32 v = 0; v < n; ++v) it[v] = net.offset[v];
					path.clear();
					uint32 v = source;
					for (;;) {
						if (v == sink) {
							F push = (std::numeric_limits<F>::max)();
							for (uint32 const a : path) push = (std::min)(push, net.capacity(a));
							for (uint32 const a : path) {
								net.push(a, push);
							}
							atl_assert(push <= (std::numeric_limits<F>::max)() - r.value);
							r.value += push;
							std::size_t cut = 0;
							while (net.capacity(path[cut]) >= delta) ++cut;
							v = net.tail(path[cut]);
							path.resize(cut);
						} else if (it[v] < net.offset[v + 1]) {
							uint32 const a = it[v];
							if (net.capacity(a) >= delta && level[net.head(a)] == level[v] + 1) {
								path.push_back(a);
								v = net.head(a);
							} else {
								++it[v];
							}
						} else {
							if (v == source) break;
							uint32 const a = path.back();
							path.pop_back();
							v = net.tail(a);
							++it[v];
						}
					}
				}
			}
		}
		r.source_side = net.source_side(source);
		r.edge_flow = std::move(net.flow);
		return r;
	}

	/** @brief Early-relabel HLPP with monotone flow-support recovery and a sink-complement cut.
	 * Relabels every max(1,n/8) successful lifts. Recovery only cancels existing
	 * input-edge flow, using a one-bit-per-residual-arc orientation map and count gaps.
	 * Same value, feasibility and minimum-cut contract as max_flow; the cut may differ.
	 */

	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_hlpp_support(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		return detail::hlpp_support<graph::detail::flow_t<Flow, EdgeList>>(n, edges, source, sink);
	}

	/** @brief Baseline relabel frequency, in-place recovery and a sink-complement minimum cut.
	 * Isolates the cheaper cut search from the early-relabel/support experiment.
	 * Same value and feasible-witness contract as max_flow; the valid cut may differ.
	 */

	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_hlpp_sink_cut(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		return detail::hlpp<detail::relabel_policy::baseline, true, graph::detail::flow_t<Flow, EdgeList>, EdgeList, true>(n, edges, source, sink);
	}

	/** @brief Borrowed-residual HLPP retaining intrusive gap lists to avoid whole-vertex gap scans.
	 * Same contract as compact_hlpp. Extra int64 payload: 16m+48n+O(1) bytes.
	 * Still below the recorded OR-Tools peaks on the memory-loss families.
	 */

	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && std::ranges::random_access_range<EdgeList const> && std::ranges::sized_range<EdgeList const>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_compact_linked(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		return detail::compact_hlpp<graph::detail::flow_t<Flow, EdgeList>, EdgeList, true>(n, edges, source, sink);
	}

	/** @brief Compact linked-gap HLPP with shared-flow recovery inside a small residual region.
	 * Uses the library's one-eighth collection budget, retaining 4-byte CSR slots
	 * per regional arc instead of copied capacities, heads and reverse indices.
	 * Falls back to in-place recovery on a large region. Same contract as max_flow.
	 */

	template<typename Flow = void, graph::capacitated_edge_list EdgeList>
		requires(graph::detail::flow_network<graph::detail::flow_t<Flow, EdgeList>, EdgeList>
				 && std::ranges::random_access_range<EdgeList const> && std::ranges::sized_range<EdgeList const>
				 && !graph::bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
				 && !graph::bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_by_compact_region(std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink) {
		return detail::compact_hlpp<graph::detail::flow_t<Flow, EdgeList>, EdgeList, true, true>(n, edges, source, sink);
	}
}
