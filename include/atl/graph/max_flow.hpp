#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/detail/edge_count.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph {
	/**
	 * @brief An owned flow witness and cut certificate, indexed by input edge and vertex.
	 * @tparam Flow Ordered additive value type used for capacities and accumulated flow.
	 */
	template<flow_value Flow>
	struct max_flow_result {
		Flow value{};					///< Net source-to-sink flow; bounded flows may be negative.
		std::vector<Flow> edge_flow;	///< Flow on each edge in input iteration order.
		std::vector<uint8> source_side; ///< Source-set indicator (one inside, zero outside); max_flow guarantees a minimum cut, no particular one.
	};

	namespace detail {
		template<typename Flow, typename EdgeList>
		concept flow_network = capacitated_edge_list<EdgeList> && flow_value<Flow> && std::semiregular<Flow>
							&& std::convertible_to<int, Flow> && (!std::same_as<Flow, bool>)
							&& requires(std::ranges::range_reference_t<EdgeList const> e) {
								   Flow(graph::capacity(e));
								   bool(graph::capacity(e) >= 0);
							   };

		template<typename Flow, typename EdgeList>
		concept bounded_flow_network = flow_network<Flow, EdgeList> && signed_flow_value<Flow>
									&& ((!bounded_capacitated_edge<std::ranges::range_value_t<EdgeList const>>
										 && !bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
										|| requires(std::ranges::range_reference_t<EdgeList const> e) { Flow(graph::lower(e)); });

		template<signed_flow_value Flow>
		constexpr void add_flow(Flow &value, Flow amount) {
			atl_assert(amount >= 0 ? value <= (std::numeric_limits<Flow>::max)() - amount
								   : value >= std::numeric_limits<Flow>::lowest() - amount);
			value += amount;
		}

		/**
		 * @brief Allocator whose element construction default-initializes, so
		 *        resizing a vector of trivial elements that are about to be
		 *        overwritten skips the zero fill. Constant evaluation
		 *        value-initializes instead.
		 * @tparam T Element type.
		 */
		template<typename T>
		struct default_init_allocator : std::allocator<T> {
			using value_type = T; ///< Element type.

			/** @brief Rebinding keeps the default-initializing behavior. */
			template<typename U>
			struct rebind {
				using other = default_init_allocator<U>; ///< Allocator for U.
			};

			constexpr default_init_allocator() noexcept = default;

			/** @brief Converting constructor, as required of rebindable allocators. */
			template<typename U>
			// NOLINTNEXTLINE(google-explicit-constructor): allocators convert implicitly, like std::allocator
			constexpr default_init_allocator(default_init_allocator<U> const &) noexcept {}

			/** @brief Default-initializes at @p p (value-initializes during constant evaluation). */
			template<typename U>
			constexpr void construct(U *p) noexcept(std::is_nothrow_default_constructible_v<U>) {
				if consteval {
					std::construct_at(p);
				} else {
					::new (static_cast<void *>(p)) U;
				}
			}

			/** @brief Any other construction forwards to std::construct_at. */
			template<typename U, typename... Args>
			constexpr void construct(U *p, Args &&...args) {
				std::construct_at(p, std::forward<Args>(args)...);
			}
		};

		/** @brief A vector whose sized construction leaves trivial elements uninitialized. */
		template<typename T>
		using raw_vector = std::vector<T, default_init_allocator<T>>;

		/**
		 * @brief Residual network in scan-friendly CSR order: `head`/`capacity`
		 *        of vertex v's arcs are contiguous in `[offset[v], offset[v + 1])`
		 *        — the hot loops of every algorithm read them sequentially,
		 *        with `mate[a]` (the paired reverse arc) the only scattered
		 *        access: on pushes, and in the global-relabel BFS, which
		 *        tests the reverse arc's capacity. The reverse arc's residual
		 *        *is* the flow pushed through an edge; `input_arc[i]` is the
		 *        reverse arc of input edge i, read out as its flow.
		 */
		template<flow_value Flow>
		struct residual {
			std::vector<uint32> offset;
			raw_vector<uint32> head, mate, input_arc;
			raw_vector<Flow> capacity;

			/** @brief An empty network, filled in by hand. */
			constexpr residual() = default;

			/**
			 * @brief The residual network of @p edges on @p n vertices: one
			 *        forward arc at full capacity and one empty reverse arc per
			 *        input edge — the shared entry chokepoint of every flow run.
			 * @pre `n < 2^31` (the gap lists index `n + height`), at most
			 *      `2^32 - 1` arcs, endpoints in `[0, n)` and capacities
			 *      nonnegative (all asserted).
			 */
			template<capacitated_edge_list EdgeList>
				requires flow_network<Flow, EdgeList>
			constexpr residual(std::size_t n, EdgeList const &edges) {
				auto const m = detail::checked_edge_count(edges, (std::numeric_limits<uint32>::max)() / 2);
				atl_assert(n < (std::size_t(1) << 31) && m <= (std::numeric_limits<uint32>::max)() / 2);
				offset.assign(n + 1, 0);
				{
					auto edges_it = std::ranges::begin(edges);
					auto edges_last = std::ranges::end(edges);
					for (; edges_it != edges_last; ++edges_it) {
						auto const &e = *edges_it;
						atl_assert(graph::source(e) < n && graph::target(e) < n
								   && graph::capacity(e) >= 0);
						++offset[graph::source(e) + 1];
						++offset[graph::target(e) + 1];
					}
				}
				for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
				// sized by construction, not resize: GCC misreads resize's relocation loop (stringop-overflow)
				head = raw_vector<uint32>(2 * m);
				capacity = raw_vector<Flow>(2 * m);
				mate = raw_vector<uint32>(2 * m);
				input_arc = raw_vector<uint32>(m);
				std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
				std::size_t i = 0;
				{
					auto edges_it = std::ranges::begin(edges);
					auto edges_last = std::ranges::end(edges);
					for (; edges_it != edges_last; ++edges_it) {
						auto const &e = *edges_it;
						uint32 const a = cursor[graph::source(e)]++;
						uint32 const b = cursor[graph::target(e)]++;
						head[a] = graph::target(e);
						capacity[a] = Flow(graph::capacity(e));
						head[b] = graph::source(e);
						capacity[b] = 0;
						mate[a] = b;
						mate[b] = a;
						input_arc[i++] = b;
					}
				}
			}

			// (Sorting each vertex's arcs by target — a locality trick some
			// tuned HLPP implementations pay an O(m log) build tax for — was
			// measured a net loss here: the sort dominates on fast instances
			// and bought no scan speedup on the hard shapes.)
		};

		/**
		 * @brief Residual reachability from @p source — the source side of a
		 *        minimum cut once no augmenting path is left.
		 */
		template<flow_value Flow>
		[[nodiscard]] constexpr std::vector<uint8> source_side(residual<Flow> const &net, vertex_id source) {
			std::vector<uint8> seen(net.offset.size() - 1, 0);
			std::vector<uint32> queue{source};
			seen[source] = 1;
			for (std::size_t at = 0; at < queue.size(); ++at) {
				uint32 const v = queue[at];
				for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
					if (net.capacity[a] > 0 && !seen[net.head[a]]) {
						seen[net.head[a]] = 1;
						queue.push_back(net.head[a]);
					}
				}
			}
			return seen;
		}

		template<flow_value Flow>
		[[nodiscard]] constexpr std::vector<Flow> edge_flows(residual<Flow> const &net) {
			std::vector<Flow> flow(net.input_arc.size());
			for (std::size_t i = 0; i < flow.size(); ++i) flow[i] = net.capacity[net.input_arc[i]];
			return flow;
		}

		template<typename Flow, typename EdgeList>
		using flow_t = std::conditional_t<std::is_void_v<Flow>, capacity_t<EdgeList>, Flow>;
	}

	/**
	 * @brief Residual capacity along an edge carrying flow f, in the direction with the given tail.
	 * @tparam Flow Computation type; void selects the edge capacity type, as in max_flow.
	 * @tparam Edge Capacitated edge, optionally with a lower bound.
	 * @param e Input edge.
	 * @param f Flow carried by e, expressed in the computation type.
	 * @param tail Tail of the residual arc; a self-loop selects the forward direction.
	 * @pre tail is an endpoint (asserted); f is within the edge bounds. Conversions
	 * to the computation type are exact and residual arithmetic is representable.
	 * @return capacity(e) - f forward; f - lower(e) backward, with absent lower bound zero.
	 * @complexity O(1) time and storage. Capacity and lower are converted before subtraction.
	 */
	template<typename Flow = void, capacitated_edge Edge>
		requires(flow_value<std::conditional_t<std::is_void_v<Flow>, edge_capacity_t<Edge>, Flow>>
				 && requires(Edge const &e) {
						std::conditional_t<std::is_void_v<Flow>, edge_capacity_t<Edge>, Flow>(graph::capacity(e));
					} && (!bounded_capacitated_edge<Edge> || requires(Edge const &e) {
						std::conditional_t<std::is_void_v<Flow>, edge_capacity_t<Edge>, Flow>(graph::lower(e));
					}))
	[[nodiscard]] constexpr auto residual_capacity(Edge const &e, std::conditional_t<std::is_void_v<Flow>, edge_capacity_t<Edge>, Flow> f, vertex_id tail) {
		using F = std::conditional_t<std::is_void_v<Flow>, edge_capacity_t<Edge>, Flow>;
		atl_assert(tail == graph::source(e) || tail == graph::target(e));
		if (tail == graph::source(e)) return F(F(graph::capacity(e)) - f);
		if constexpr (bounded_capacitated_edge<Edge>)
			return F(f - F(graph::lower(e)));
		else
			return f;
	}

	namespace detail {
		/** @brief Extract the phase-one minimum cut from an empty height level below n. */
		[[nodiscard]] constexpr std::vector<uint8> label_gap_cut(std::vector<uint32> const &height,
																 raw_vector<uint32> const &gap_next) {
			auto const n = uint32(height.size());
			// Search downward: long sink-distance chains usually leave n-1 empty.
			uint32 k = n - 1;
			while (k > 0 && gap_next[n + k] != n + k) --k;
			atl_assert(k > 0); // the sink alone occupies level zero
			// Valid labelling requires h(v) <= h(w)+1 on every residual arc v->w.
			// An empty level k < n therefore leaves no residual arc from h>k to h<k.
			// The source has height n and the sink height zero. Phase one ends with
			// all remaining nonterminal excess at height n, hence on the high side.
			// Phase two returns that excess to the source only along residual arcs
			// inside the high side; its pushes cannot change flows across the cut.
			// The resulting feasible flow saturates every outgoing cut edge and has
			// zero flow on incoming cut edges, so its value equals the cut capacity.
			// Such a gap exists: the unreachable source occupies n, leaving at most
			// n-1 vertices to occupy the n levels below it.
			std::vector<uint8> side(n);
			for (uint32 v = 0; v < n; ++v) side[v] = uint8(height[v] > k);
			return side;
		}
	}

	namespace detail {
		/**
		 * @brief The HLPP engine both public entries share: push all excess
		 *        downhill toward @p root — heights bound residual distances from below; BFS rebuilds exact distances
		 *        every n local relabels, the highest active
		 *        vertex discharges first through one circular arc pass that
		 *        pushes and collects the relabel target simultaneously, and a
		 *        vertex lifted to height n is dead (it cannot reach the root;
		 *        its excess stays put). Excluded vertices never activate.
		 *
		 * Phase 1 roots at the sink: on termination the preflow delivers the
		 * maximum value. Phase 2 roots at the source: every vertex still
		 * holding excess can reach it through the reverse arcs of the flow
		 * that filled it, so no vertex can become unreachable while it still
		 * holds excess (a vertex that has returned all of its excess may), and
		 * the drain-back leaves a valid maximum flow.
		 * @param net Residual network, updated in place.
		 * @param excess Nonnegative vertex excesses, updated in place.
		 * @param root Vertex toward which excess is drained.
		 * @param still_a First vertex that never activates.
		 * @param still_b Second vertex that never activates; excess reaching either stays there.
		 * @param cut Optional phase-one label-gap certificate output, before draining back.
		 */
		template<flow_value F>
		constexpr void push_relabel_drain(residual<F> &net, std::vector<F> &excess, vertex_id root, vertex_id still_a,
										  vertex_id still_b, std::vector<uint8> *cut = nullptr) {
			auto const n = uint32(net.offset.size() - 1);
			std::vector<uint32> height(n, n), it(net.offset.begin(), net.offset.end() - 1);
			std::vector<uint32> bucket_head(n, none);
			// written before every read: entries on insertion, list heads by global_relabel
			raw_vector<uint32> bucket_next(n), gap_next(std::size_t(2) * n), gap_prev(std::size_t(2) * n);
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
				std::ranges::fill(height, n); // unreachable to the root: dead
				height[root] = 0;
				queue.assign(1, root);
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const w = queue[at];
					for (uint32 a = net.offset[w]; a < net.offset[w + 1]; ++a) {
						uint32 const x = net.head[a]; // mate[a] is the arc x -> w
						// the cheap label test first spares the scattered mate lookup
						if (height[x] == n && x != root && net.capacity[net.mate[a]] > 0) {
							height[x] = height[w] + 1;
							queue.push_back(x);
						}
					}
				}
				std::ranges::fill(bucket_head, none);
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

			uint32 lift = 0;
			auto const discharge_pass = [&](uint32 u) {
				auto const sweep = [&](uint32 from, uint32 to) {
					for (uint32 a = from; a < to; ++a) {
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
				while (hi > 0 && bucket_head[hi] == none) --hi;
				if (sweeping) {
					// cursor steps share the pop budget, so a sweep costs O(n)
					while (level > 0 && bucket_head[level] == none) {
						--level;
						if (budget > 0) --budget;
					}
					if (level == 0) level = hi; // a round ended: restart from the top
				} else {
					level = hi;
				}
				uint32 const u = bucket_head[level];
				if (u == none) break; // no live active vertex left
				bucket_head[level] = bucket_next[u];
				if (height[u] >= n) continue; // lifted to death while queued
				while (excess[u] > 0 && !discharge_pass(u)) {
					uint32 const prior_height = height[u];
					gap_erase(u);
					if (gap_next[n + prior_height] == n + prior_height) {
						// gap: the whole stranded band above it dies at once
						for (uint32 h = prior_height + 1; h <= gap_highest; ++h) {
							for (uint32 v = gap_next[n + h]; v < n; v = gap_next[v]) height[v] = n;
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
					if (++relabels >= n) {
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
			if (cut != nullptr) *cut = label_gap_cut(height, gap_next);
		}
	}

	namespace detail {
		/**
		 * @brief Phase 2 confined to the drain region: the vertices reachable
		 *        in the residual from @p source and from every vertex other
		 *        than @p sink still holding excess. The region is closed under
		 *        residual reachability, and pushes inside it only add arcs
		 *        inside it, so every path along which excess returns to the
		 *        source stays within it. The region is copied into a compact
		 *        network, drained there and copied back. Initializing the vertex map
		 *        and scanning excess costs O(n) time and storage; subsequent
		 *        collection, copying and draining use the region and its arc lists.
		 *        Each region vertex keeps its whole arc list; arcs leaving the
		 *        region have no residual and point at one extra dead vertex.
		 * @return False, with nothing changed, when collecting the region would
		 *         scan more than an eighth of the arcs; phase 2 then runs on the
		 *         whole network.
		 */
		template<flow_value F>
		constexpr bool drain_in_region(residual<F> &net, std::vector<F> &excess, vertex_id source, vertex_id sink) {
			auto const n = net.offset.size() - 1;
			std::vector<uint32> local(n, none), region{source};
			local[source] = 0;
			for (uint32 v = 0; v < n; ++v) {
				if (excess[v] > 0 && v != sink && local[v] == none) {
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
				for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
					uint32 const w = net.head[a];
					if (net.capacity[a] > 0 && local[w] == none) {
						local[w] = uint32(region.size());
						region.push_back(w);
					}
				}
			}
			if (local[sink] != none) return false; // impossible after a maximum preflow

			auto const r = uint32(region.size()); // the dead vertex
			residual<F> sub;
			sub.offset.assign(std::size_t(r) + 2, 0);
			for (uint32 i = 0; i < r; ++i)
				sub.offset[i + 1] = sub.offset[i] + (net.offset[region[i] + 1] - net.offset[region[i]]);
			sub.offset[r + 1] = sub.offset[r];
			sub.head = raw_vector<uint32>(sub.offset[r]);
			sub.mate = raw_vector<uint32>(sub.offset[r]);
			sub.capacity = raw_vector<F>(sub.offset[r]);
			for (uint32 i = 0; i < r; ++i) {
				for (uint32 a = net.offset[region[i]], b = sub.offset[i]; b < sub.offset[i + 1]; ++a, ++b) {
					uint32 const w = local[net.head[a]];
					sub.capacity[b] = net.capacity[a];
					if (w == none) { // no residual leaves the region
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
			push_relabel_drain(sub, sub_excess, 0, 0, 0);
			for (uint32 i = 0; i < r; ++i) {
				excess[region[i]] = sub_excess[i];
				std::copy(sub.capacity.begin() + sub.offset[i], sub.capacity.begin() + sub.offset[i + 1],
						  net.capacity.begin() + net.offset[region[i]]);
			}
			return true;
		}
	}

	namespace detail {
		/** @brief Edge-id CSR residual borrowing endpoints and capacities, owning one flow per edge. */
		template<flow_value F, typename EdgeList>
		struct compact_residual {
			EdgeList const &edges;						   ///< Input range, valid throughout the call.
			std::ranges::iterator_t<EdgeList const> first; ///< Start of the input range, indexed by edge id.
			std::vector<uint32> offset, arc;			   ///< CSR offsets and oriented edge ids.
			std::vector<F> flow;						   ///< Owned per-input-edge flows.

			/** @brief Build oriented edge ids and zero flows after checking sizes and edge preconditions. */
			constexpr compact_residual(std::size_t n, EdgeList const &input) : edges(input), first(std::ranges::begin(input)) {
				atl_assert(n < (std::size_t(1) << 31));
				auto const m = detail::checked_edge_count(edges, (std::numeric_limits<uint32>::max)() / 2);
				offset.assign(n + 1, 0);
				// std::ranges::begin/end, as in edge(), so every pass walks the same sequence.
				auto const last = std::ranges::end(edges);
				for (auto it = std::ranges::begin(edges); it != last; ++it) {
					auto const &e = *it;
					atl_assert(graph::source(e) < n && graph::target(e) < n && graph::capacity(e) >= 0);
					++offset[graph::source(e) + 1];
					++offset[graph::target(e) + 1];
				}
				for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
				arc.resize(2 * m);
				flow.assign(m, 0);
				std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
				uint32 id = 0;
				for (auto it = std::ranges::begin(edges); it != last; ++it) {
					auto const &e = *it;
					arc[cursor[graph::source(e)]++] = id++;
					arc[cursor[graph::target(e)]++] = id++;
				}
			}

			/** @brief Read the caller's edge through its oriented id; value and proxy references are supported. */
			[[nodiscard]] constexpr decltype(auto) edge(uint32 id) const {
				return first[std::ranges::range_difference_t<EdgeList const>(id / 2)];
			}

			/** @brief Head of a CSR slot's residual arc. */
			[[nodiscard]] constexpr uint32 head(uint32 a) const {
				uint32 const id = arc[a];
				return id & 1 ? graph::source(edge(id)) : graph::target(edge(id));
			}

			/** @brief Tail of a CSR slot's residual arc. */
			[[nodiscard]] constexpr uint32 tail(uint32 a) const {
				uint32 const id = arc[a];
				return id & 1 ? graph::target(edge(id)) : graph::source(edge(id));
			}

			/** @brief Forward or backward residual capacity computed from one input-edge flow. */
			[[nodiscard]] constexpr F capacity(uint32 a) const {
				uint32 const id = arc[a];
				return id & 1 ? flow[id / 2] : F(graph::capacity(edge(id))) - flow[id / 2];
			}

			/** @brief Capacity of the paired arc, without storing a mate index. */
			[[nodiscard]] constexpr F reverse_capacity(uint32 a) const {
				uint32 const id = arc[a];
				return id & 1 ? F(graph::capacity(edge(id))) - flow[id / 2] : flow[id / 2];
			}

			/** @brief Push through a slot by updating its input edge's flow. */
			constexpr void push(uint32 a, F amount) {
				uint32 const id = arc[a];
				if (id & 1)
					flow[id / 2] -= amount;
				else
					flow[id / 2] += amount;
			}
		};

		/** @brief Baseline linked-gap HLPP over compact residual and region views. */
		template<typename Net, flow_value F>
		constexpr void compact_drain(Net &net, std::vector<F> &excess, vertex_id root, vertex_id still_a,
									 vertex_id still_b, std::vector<uint8> *cut = nullptr) {
			auto const n = uint32(net.offset.size() - 1);
			std::vector<uint32> height(n, n), it(net.offset.begin(), net.offset.end() - 1);
			std::vector<uint32> bucket_head(n, none);
			// written before every read: entries on insertion, list heads by global_relabel
			raw_vector<uint32> bucket_next(n), gap_next(std::size_t(2) * n), gap_prev(std::size_t(2) * n);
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
				std::ranges::fill(height, n); // unreachable to the root: dead
				height[root] = 0;
				queue.assign(1, root);
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const w = queue[at];
					for (uint32 a = net.offset[w]; a < net.offset[w + 1]; ++a) {
						uint32 const x = net.head(a); // mate[a] is the arc x -> w
						// the cheap label test first spares the scattered mate lookup
						if (height[x] == n && x != root && net.reverse_capacity(a) > 0) {
							height[x] = height[w] + 1;
							queue.push_back(x);
						}
					}
				}
				std::ranges::fill(bucket_head, none);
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

			uint32 lift = 0;
			auto const discharge_pass = [&](uint32 u) {
				auto const sweep = [&](uint32 from, uint32 to) {
					for (uint32 a = from; a < to; ++a) {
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
				while (hi > 0 && bucket_head[hi] == none) --hi;
				if (sweeping) {
					// cursor steps share the pop budget, so a sweep costs O(n)
					while (level > 0 && bucket_head[level] == none) {
						--level;
						if (budget > 0) --budget;
					}
					if (level == 0) level = hi; // a round ended: restart from the top
				} else {
					level = hi;
				}
				uint32 const u = bucket_head[level];
				if (u == none) break; // no live active vertex left
				bucket_head[level] = bucket_next[u];
				if (height[u] >= n) continue; // lifted to death while queued
				while (excess[u] > 0 && !discharge_pass(u)) {
					uint32 const prior_height = height[u];
					gap_erase(u);
					if (gap_next[n + prior_height] == n + prior_height) {
						// gap: the whole stranded band above it dies at once
						for (uint32 h = prior_height + 1; h <= gap_highest; ++h) {
							for (uint32 v = gap_next[n + h]; v < n; v = gap_next[v]) height[v] = n;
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
					if (++relabels >= n) {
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
			if (cut != nullptr) *cut = label_gap_cut(height, gap_next);
		}

		/** @brief Region-local CSR slots pointing into the original borrowed residual.
		 * Capacities and input-edge flows are shared, so recovery needs no capacity
		 * copy or copy-back and no reverse-arc index array. Outside heads are dead.
		 */
		template<typename Net>
		struct compact_region {
			Net &net;						  ///< Shared original residual.
			std::vector<uint32> const &local; ///< Global-to-local vertex map.
			std::vector<uint32> offset, arc;  ///< Region CSR offsets and original slots.
			uint32 dead;					  ///< Extra unreachable vertex for outside heads.

			/** @brief Build region CSR slots referring to the original residual, without capacity copies. */
			constexpr compact_region(Net &network, std::vector<uint32> const &mapping, std::vector<uint32> const &vertices)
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

			/** @brief Head of a CSR slot's residual arc. */
			[[nodiscard]] constexpr uint32 head(uint32 a) const {
				uint32 const w = local[net.head(arc[a])];
				return w == graph::none ? dead : w;
			}

			/** @brief Tail of a CSR slot's residual arc. */
			[[nodiscard]] constexpr uint32 tail(uint32 a) const { return local[net.tail(arc[a])]; }

			/** @brief Residual capacity in the shared original slot. */
			[[nodiscard]] constexpr auto capacity(uint32 a) const { return net.capacity(arc[a]); }

			/** @brief Paired residual capacity; arcs from the outside dead vertex remain empty. */
			[[nodiscard]] constexpr auto reverse_capacity(uint32 a) const {
				using F = decltype(net.capacity(arc[a]));
				return head(a) == dead ? F(0) : net.reverse_capacity(arc[a]);
			}

			/** @brief Push through an original slot, updating the shared per-edge flow. */
			template<typename F>
			constexpr void push(uint32 a, F amount) { net.push(arc[a], amount); }
		};

		/** @brief Drain through a small closed region; fall back when its arc budget is exceeded. */
		template<flow_value F, typename EdgeList>
		constexpr bool compact_drain_region(compact_residual<F, EdgeList> &net, std::vector<F> &excess,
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
			compact_region sub(net, local, region);
			std::vector<F> sub_excess(region.size() + 1, 0);
			for (std::size_t i = 0; i < region.size(); ++i) sub_excess[i] = excess[region[i]];
			compact_drain(sub, sub_excess, 0, 0, 0);
			for (std::size_t i = 0; i < region.size(); ++i) excess[region[i]] = sub_excess[i];
			return true;
		}

	}

	/**
	 * @brief Maximum source-to-sink flow with per-edge flows and a minimum cut.
	 * @tparam Flow Computation type; void selects the edge capacity type. It must
	 * model flow_value, be semiregular, accept implicit integer zero, and be constructible from scanned capacities.
	 * bool is excluded because packed vector storage does not provide Flow references.
	 * @tparam EdgeList Const forward range of capacitated edges without lower bounds.
	 * @param n Number of vertices; valid ids are [0, n), excluding none.
	 * @param edges Directed edges; parallel edges and self-loops are supported.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre source, sink < n < 2^31; at most UINT32_MAX/2 input edges;
	 * endpoints < n and capacities nonnegative (asserted).
	 * @pre Capacities convert exactly to Flow. Their sum over non-loop edges
	 * leaving source fits `numeric_limits<Flow>::max()` (sum asserted).
	 * Flow arithmetic and numeric_limits must model bounded real arithmetic.
	 * Floating values and intermediate results must be finite; exact results
	 * require every intermediate addition/subtraction to be representable exactly.
	 * Dyadic inputs alone do not guarantee this at arbitrarily large magnitudes.
	 * @return Owned result in input iteration order. edge_flow is feasible;
	 * source_side certifies a minimum cut (no particular one); callers needing a
	 * specific cut can search the residual graph themselves, see residual_capacity.
	 * Self-loops carry zero. The input is neither modified nor retained.
	 * @complexity O(n^2 sqrt(m) + nm + n) time (nm dominates only past n^2 arcs), O(n + m) heap storage and O(1) call stack.
	 * Uses up to two highest-label push-relabel phases with gaps and global relabeling;
	 * no recursion per vertex, including on million-vertex paths. Allocation failures propagate.
	 */
	template<typename Flow = void, capacitated_edge_list EdgeList>
		requires(detail::flow_network<detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !bounded_capacitated_edge<std::ranges::range_value_t<EdgeList const>>
				 && !bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink) {
		using F = detail::flow_t<Flow, EdgeList>;
		atl_assert(source < n && sink < n && source != sink);
		detail::residual<F> net(n, edges);
		max_flow_result<F> r;

		std::vector<F> excess(n, 0);
		// the preflow saturates every source arc at once, and that much
		// excess can then gather at a single vertex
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
		detail::push_relabel_drain(net, excess, sink, source, sink, &r.source_side);
		bool pending = false;
		for (uint32 v = 0; v < n; ++v)
			if (v != source && v != sink && excess[v] > 0) {
				pending = true;
				break;
			}
		if (pending && !detail::drain_in_region(net, excess, source, sink))
			detail::push_relabel_drain(net, excess, source, source, sink);

		r.value = excess[sink];
		r.edge_flow = detail::edge_flows(net);
		return r;
	}

	/**
	 * @brief Maximum flow value using only the sink-directed preflow phase.
	 * @tparam Flow Computation type, void for the capacity type; requirements as in atl::graph::max_flow.
	 * @tparam EdgeList Const forward range of capacitated edges without lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed capacity edges in stable iteration order.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre All size, endpoint, conversion and arithmetic bounds of atl::graph::max_flow apply.
	 * @return Maximum value, with no edge witness or cut certificate.
	 * @complexity O(n^2 sqrt(m) + nm + n) time (nm dominates only past n^2 arcs), O(n + m) heap storage and O(1) call stack.
	 */
	template<typename Flow = void, capacitated_edge_list EdgeList>
		requires(detail::flow_network<detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !bounded_capacitated_edge<std::ranges::range_value_t<EdgeList const>>
				 && !bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_value(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink) {
		using F = detail::flow_t<Flow, EdgeList>;
		atl_assert(source < n && sink < n && source != sink);
		detail::residual<F> net(n, edges);

		std::vector<F> excess(n, 0);
		// the preflow saturates every source arc at once, and that much
		// excess can then gather at a single vertex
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
		detail::push_relabel_drain(net, excess, sink, source, sink);
		return excess[sink];
	}

	/**
	 * @brief Compact maximum source-to-sink flow with per-edge flows and a minimum cut.
	 * @tparam Flow Computation type; void selects the edge capacity type. It must
	 * model flow_value, be semiregular, accept implicit integer zero, and be constructible from scanned capacities.
	 * bool is excluded because packed vector storage does not provide Flow references.
	 * @tparam EdgeList Const random-access sized range of capacitated edges without lower bounds.
	 * @param n Number of vertices; valid ids are [0, n), excluding none.
	 * @param edges Directed edges; parallel edges and self-loops are supported.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre source, sink < n < 2^31; at most UINT32_MAX/2 input edges;
	 * endpoints < n and capacities nonnegative (asserted).
	 * @pre Capacities convert exactly to Flow. Their sum over non-loop edges
	 * leaving source fits `numeric_limits<Flow>::max()` (sum asserted).
	 * Flow arithmetic and numeric_limits must model bounded real arithmetic.
	 * Floating values and intermediate results must be finite; exact results
	 * require every intermediate addition/subtraction to be representable exactly.
	 * Dyadic inputs alone do not guarantee this at arbitrarily large magnitudes.
	 * @return Owned result in input iteration order. edge_flow is feasible;
	 * source_side certifies a minimum cut (no particular one); callers needing a
	 * specific cut can search the residual graph themselves, see residual_capacity.
	 * Self-loops carry zero. The input is neither modified nor retained.
	 * Accesses endpoints and capacities through input edge ids, trading extra input
	 * accesses for lower auxiliary memory. The edge list must remain valid and
	 * unchanged during the call; the result owns its storage and retains no references.
	 * @complexity O(n^2 sqrt(m) + nm + n) time (nm dominates only past n^2 arcs), O(n + m) heap storage and O(1) call stack.
	 * Uses up to two highest-label push-relabel phases with gaps and global relabeling;
	 * no recursion per vertex, including on million-vertex paths. Allocation failures propagate.
	 */
	template<typename Flow = void, capacitated_edge_list EdgeList>
		requires(std::ranges::random_access_range<EdgeList const> && std::ranges::sized_range<EdgeList const>
				 && detail::flow_network<detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !bounded_capacitated_edge<std::ranges::range_value_t<EdgeList const>>
				 && !bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_compact(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink) {
		using F = detail::flow_t<Flow, EdgeList>;
		atl_assert(source < n && sink < n && source != sink);
		detail::compact_residual<F, EdgeList> net(n, edges);
		max_flow_result<F> r;

		std::vector<F> excess(n, 0);
		// the preflow saturates every source arc at once, and that much
		// excess can then gather at a single vertex
		[[maybe_unused]] F saturated = 0;
		for (uint32 a = net.offset[source]; a < net.offset[source + 1]; ++a) {
			uint32 const w = net.head(a);
			F const amount = net.capacity(a);
			if (w == source || amount <= 0) continue;
			atl_assert(amount <= (std::numeric_limits<F>::max)() - saturated && ((saturated += amount), true));
			excess[w] += amount;
			net.push(a, amount);
		}
		detail::compact_drain(net, excess, sink, source, sink, &r.source_side);
		bool pending = false;
		for (uint32 v = 0; v < n; ++v)
			if (v != source && v != sink && excess[v] > 0) {
				pending = true;
				break;
			}
		if (pending && !detail::compact_drain_region(net, excess, source, sink))
			detail::compact_drain(net, excess, source, source, sink);

		r.value = excess[sink];
		r.edge_flow = std::move(net.flow);
		return r;
	}

	/**
	 * @brief Compact maximum flow value using only the sink-directed preflow phase.
	 * @tparam Flow Computation type, void for the capacity type; requirements as in atl::graph::max_flow.
	 * @tparam EdgeList Const random-access sized range of capacitated edges without lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed capacity edges in stable iteration order.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre All size, endpoint, conversion and arithmetic bounds of atl::graph::max_flow apply.
	 * @return Maximum value, with no edge witness or cut certificate.
	 * Accesses endpoints and capacities through input edge ids, trading extra input
	 * accesses for lower auxiliary memory. The edge list must remain valid and
	 * unchanged during the call; the result owns its storage and retains no references.
	 * @complexity O(n^2 sqrt(m) + nm + n) time (nm dominates only past n^2 arcs), O(n + m) heap storage and O(1) call stack.
	 */
	template<typename Flow = void, capacitated_edge_list EdgeList>
		requires(std::ranges::random_access_range<EdgeList const> && std::ranges::sized_range<EdgeList const>
				 && detail::flow_network<detail::flow_t<Flow, EdgeList>, EdgeList>
				 && !bounded_capacitated_edge<std::ranges::range_value_t<EdgeList const>>
				 && !bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>)
	[[nodiscard]] constexpr auto max_flow_compact_value(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink) {
		using F = detail::flow_t<Flow, EdgeList>;
		atl_assert(source < n && sink < n && source != sink);
		detail::compact_residual<F, EdgeList> net(n, edges);

		std::vector<F> excess(n, 0);
		// the preflow saturates every source arc at once, and that much
		// excess can then gather at a single vertex
		[[maybe_unused]] F saturated = 0;
		for (uint32 a = net.offset[source]; a < net.offset[source + 1]; ++a) {
			uint32 const w = net.head(a);
			F const amount = net.capacity(a);
			if (w == source || amount <= 0) continue;
			atl_assert(amount <= (std::numeric_limits<F>::max)() - saturated && ((saturated += amount), true));
			excess[w] += amount;
			net.push(a, amount);
		}
		detail::compact_drain(net, excess, sink, source, sink);
		return excess[sink];
	}

	/**
	 * @brief Find flows within edge bounds whose outgoing minus incoming flow is b[v].
	 * @tparam Flow Signed computation type, void for the capacity type; semiregular,
	 * constructible from capacities and any lower bounds, accepting implicit integer zero
	 * and modeling signed_flow_value.
	 * @tparam EdgeList Const forward range of capacity edges, optionally with lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed edges; absent lower bounds mean zero.
	 * @param b Supplies (positive) and demands (negative), taken by value as working storage.
	 * @pre b.size() == n, n < 2^31 - 2, endpoints < n, 0 <= lower <= capacity (asserted).
	 * The augmented edge count is at most UINT32_MAX/2 (asserted by the residual builder).
	 * @pre Capacity/lower conversions are exact. Every partial supply sum, each
	 * supply adjusted by lower bounds, each negated demand and total positive
	 * adjusted supply fits Flow (asserted). Floating arithmetic obeys atl::graph::max_flow's bounds.
	 * @return Per-input-edge feasible flows, or nullopt for unequal total supply/demand
	 * or infeasible bounds. Inputs are not retained; allocation failures propagate.
	 * @complexity O((n+2)^2 sqrt(m+n) + (n+2)(m+n)) time, O(n+m) heap storage, O(1) call stack.
	 */
	template<typename Flow = void, capacitated_edge_list EdgeList>
		requires detail::bounded_flow_network<detail::flow_t<Flow, EdgeList>, EdgeList>
	[[nodiscard]] constexpr auto feasible_flow(std::size_t n, EdgeList const &edges, std::vector<detail::flow_t<Flow, EdgeList>> b)
		-> std::optional<std::vector<detail::flow_t<Flow, EdgeList>>> {
		using F = detail::flow_t<Flow, EdgeList>;
		atl_assert(b.size() == n);
		atl_assert(n < (std::size_t(1) << 31) - 2);
		auto const lower_of = []<capacitated_edge Edge>(Edge const &e)
			requires(!bounded_capacitated_edge<Edge> || requires { F(graph::lower(e)); })
		{
			if constexpr (bounded_capacitated_edge<Edge>)
				return F(graph::lower(e));
			else
				return F(0);
		};

		std::vector<F> supply = std::move(b);
		F total = 0;
		for (auto const s : supply) detail::add_flow(total, s);
		if (total != 0) {
#ifdef ATL_ASSERT
			auto it = std::ranges::begin(edges);
			auto last = std::ranges::end(edges);
			for (; it != last; ++it) {
				auto const &e = *it;
				F const l = lower_of(e);
				atl_assert(graph::source(e) < n && graph::target(e) < n && l >= 0 && F(graph::capacity(e)) >= l);
			}
#endif
			return std::nullopt;
		}
		std::vector<flow_arc<F>> arcs;
		if constexpr (std::ranges::sized_range<EdgeList const>) {
			atl_assert(n <= arcs.max_size() && std::ranges::size(edges) <= arcs.max_size() - n);
			arcs.reserve(std::ranges::size(edges) + n);
		}
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				F const l = lower_of(e);
				vertex_id const from = graph::source(e), to = graph::target(e);
				atl_assert(from < n && to < n);
				F const c = F(graph::capacity(e));
				atl_assert(l >= 0 && c >= l);
				arcs.push_back({vertex_id(from), vertex_id(to),
								F(c - l)});
				if (from != to) {
					detail::add_flow(supply[from], F(-l));
					detail::add_flow(supply[to], l);
				}
			}
		}
		std::size_t const m = arcs.size();
		uint32 const super_s = uint32(n), super_t = uint32(n) + 1;
		F need = 0;
		for (uint32 v = 0; v < n; ++v) {
			if (supply[v] > 0) {
				arcs.push_back({super_s, v, supply[v]});
				detail::add_flow(need, supply[v]);
			} else if (supply[v] < 0) {
				atl_assert(supply[v] >= -(std::numeric_limits<F>::max)());
				arcs.push_back({v, super_t, F(-supply[v])});
			}
		}

		auto feasible = graph::max_flow(n + 2, arcs, super_s, super_t);
		if (feasible.value != need) return std::nullopt;
		feasible.edge_flow.resize(m);
		std::size_t i = 0;
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				feasible.edge_flow[i++] += lower_of(e);
			}
		}
		return std::move(feasible.edge_flow);
	}

	namespace detail {
		/**
		 * @brief The two bounded s-t entries differ only in the direction of
		 *        the second HLPP run: close the network with value-shortcut
		 *        arcs in *both* directions (so feasibility is the true b-flow
		 *        condition, not the folklore value >= 0 one), take any feasible
		 *        flow, then push @p is_forward (maximize) or backward
		 *        (minimize) in the shortcut-free residual. The augmentation's
		 *        minimum-cut certificate gives the Gale-Hoffman equality
		 *        either way.
		 */
		template<signed_flow_value F, capacitated_edge_list EdgeList>
			requires bounded_flow_network<F, EdgeList>
		[[nodiscard]] constexpr std::optional<max_flow_result<F>> bounded_extremal_flow(
			std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink, bool is_forward) {
			atl_assert(source < n && sink < n && source != sink && n < (std::size_t(1) << 31) - 2);
			std::vector<bounded_flow_arc<F>> closed;
			if constexpr (std::ranges::sized_range<EdgeList const>) {
				atl_assert(std::ranges::size(edges) <= closed.max_size() - 2);
				closed.reserve(std::ranges::size(edges) + 2);
			}
			F wide = 1;
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					F l = 0;
					if constexpr (bounded_capacitated_edge<std::remove_cvref_t<decltype(e)>>)
						l = F(graph::lower(e));
					closed.push_back({vertex_id(graph::source(e)), vertex_id(graph::target(e)), l,
									  F(graph::capacity(e))});
					atl_assert(graph::source(e) < n && graph::target(e) < n && l >= 0 && F(graph::capacity(e)) >= l);
					detail::add_flow(wide, F(graph::capacity(e)));
				}
			}
			std::size_t const m = closed.size();
			closed.push_back({sink, source, 0, wide});
			closed.push_back({source, sink, 0, wide});
			auto const base = graph::feasible_flow(n, closed, std::vector<F>(n, 0));
			if (!base) return std::nullopt;

			std::vector<flow_arc<F>> residual;
			atl_assert(m <= residual.max_size() / 2);
			residual.reserve(2 * m);
			for (std::size_t i = 0; i < m; ++i) {
				residual.push_back({closed[i].from, closed[i].to,
									F(closed[i].capacity - (*base)[i])});
				residual.push_back({closed[i].to, closed[i].from, F((*base)[i] - closed[i].lower)});
			}
			auto more = is_forward ? graph::max_flow(n, residual, source, sink)
								   : graph::max_flow(n, residual, sink, source);

			max_flow_result<F> r;
			F const shortcut = F((*base)[m] - (*base)[m + 1]);
			r.value = F(is_forward ? shortcut + more.value : shortcut - more.value);
			r.edge_flow.resize(m);
			for (std::size_t i = 0; i < m; ++i)
				r.edge_flow[i] = F((*base)[i] + more.edge_flow[2 * i] - more.edge_flow[2 * i + 1]);
			r.source_side = std::move(more.source_side);
			if (!is_forward) // reorient: the certificate cut contains the source
				for (auto &side : r.source_side) side = uint8(1 - side);
			return r;
		}
	}

	/**
	 * @brief Maximum bounded source-to-sink flow, allowing a negative optimal value.
	 * @tparam Flow Signed computation type, void for the capacity type; as in atl::graph::feasible_flow.
	 * @tparam EdgeList Const forward capacity range with optional lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed edges, in output order.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre source, sink < n < 2^31 - 2, source != sink; endpoints < n;
	 * 0 <= lower <= capacity; 1 + sum of all capacities fits Flow (asserted).
	 * @pre Conversions and floating arithmetic obey atl::graph::max_flow's bounds.
	 * The first reduction has m+2+n edges at most and the second has 2m;
	 * each actual augmented count must be at most UINT32_MAX/2 (asserted).
	 * @return nullopt when infeasible, otherwise an owned flow witness and cut S
	 * with value = sum upper(S->T) - sum lower(T->S). No input is retained.
	 * Allocation failures propagate.
	 * @complexity O((n+2)^2 sqrt(m+n) + (n+2)(m+n)) time, O(n+m) heap storage, O(1) call stack.
	 */
	template<typename Flow = void, capacitated_edge_list EdgeList>
		requires detail::bounded_flow_network<detail::flow_t<Flow, EdgeList>, EdgeList>
	[[nodiscard]] constexpr auto bounded_max_flow(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink) {
		return detail::bounded_extremal_flow<detail::flow_t<Flow, EdgeList>>(n, edges, source, sink,
																			 true);
	}

	/**
	 * @brief Minimum bounded source-to-sink flow, allowing negative values.
	 * @tparam Flow Signed computation type, void for the capacity type.
	 * @tparam EdgeList Const forward capacity range with optional lower bounds.
	 * @param n Number of vertices.
	 * @param edges Directed edges, in output order.
	 * @param source Source vertex.
	 * @param sink Distinct sink vertex.
	 * @pre All size, endpoint and arithmetic bounds of atl::graph::bounded_max_flow apply.
	 * @return nullopt when infeasible, otherwise an owned witness and source set S
	 * with value = sum lower(S->T) - sum upper(T->S). Allocation failures propagate.
	 * @complexity O((n+2)^2 sqrt(m+n) + (n+2)(m+n)) time, O(n+m) heap storage, O(1) call stack.
	 */
	template<typename Flow = void, capacitated_edge_list EdgeList>
		requires detail::bounded_flow_network<detail::flow_t<Flow, EdgeList>, EdgeList>
	[[nodiscard]] constexpr auto bounded_min_flow(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink) {
		return detail::bounded_extremal_flow<detail::flow_t<Flow, EdgeList>>(n, edges, source, sink,
																			 false);
	}
}
