#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/detail/edge_count.hpp>
#include <atl/graph/max_flow.hpp>
#include <atl/graph/partition.hpp>
#include <atl/graph/scc.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

namespace atl::graph {
	/**
	 * @brief What @ref atl::graph::bipartite_matching computes: a maximum matching as the two
	 * pair arrays (`none` = unmatched).
	 */
	struct bipartite_matching_result {
		std::size_t size = 0;			///< maximum matching cardinality
		std::vector<uint32> left_pair;	///< matched right vertex per left vertex, `none` if unmatched
		std::vector<uint32> right_pair; ///< matched left vertex per right vertex, `none` if unmatched
	};

	namespace detail {
		// The default observer compiles away; tests pass optional hooks to
		// count work, check shortest HK paths, and identify the scheduler winner.
		// All internal observer hooks must return normally (must not throw).
		struct matching_work_observer {
			constexpr void operator()(bool, uint64) const noexcept {}
		};

		// A typed view selects storage before entering search loops.
		template<typename Value>
		struct matching_index_view {
			std::vector<Value> &values;

			struct reference {
				Value &value;

				// NOLINTNEXTLINE(google-explicit-constructor): a proxy reference reads as its id, like std::vector<bool>::reference
				constexpr operator uint32() const {
					return value == (std::numeric_limits<Value>::max)() ? none : uint32(value);
				}

				constexpr reference &operator=(uint32 next) {
					value = Value(next);
					return *this;
				}
			};

			constexpr reference operator[](std::size_t position) { return {values[position]}; }

			constexpr std::size_t size() const { return values.size(); }

			constexpr bool empty() const { return values.empty(); }

			constexpr uint32 back() const {
				return values.back() == (std::numeric_limits<Value>::max)() ? none : uint32(values.back());
			}

			constexpr void reserve(std::size_t count) { values.reserve(count); }

			constexpr void clear() { values.clear(); }

			constexpr void push_back(uint32 value) { values.push_back(Value(value)); }

			constexpr void pop_back() { values.pop_back(); }
		};

		// Compact ids/distances; hot loops use a matching_index_view instead.
		struct matching_index_buffer {
			bool narrow = false;
			std::vector<uint16> compact;
			std::vector<uint32> large;

			constexpr uint32 operator[](std::size_t position) const {
				if (!narrow) return large[position];
				uint32 const value = compact[position];
				return value == (std::numeric_limits<uint16>::max)() ? none : value;
			}

			constexpr std::size_t size() const { return narrow ? compact.size() : large.size(); }

			constexpr std::size_t capacity() const { return narrow ? compact.capacity() : large.capacity(); }

			constexpr bool empty() const { return size() == 0; }

			constexpr uint32 back() const { return (*this)[size() - 1]; }

			constexpr void reserve(std::size_t count) {
				if (narrow)
					compact.reserve(count);
				else
					large.reserve(count);
			}

			constexpr void resize(std::size_t count) {
				if (narrow)
					compact.resize(count);
				else
					large.resize(count);
			}

			constexpr void clear() {
				if (narrow)
					compact.clear();
				else
					large.clear();
			}

			constexpr void push_back(uint32 value) {
				if (narrow)
					compact.push_back(uint16(value));
				else
					large.push_back(value);
			}
		};

		// Each engine owns its matching and scratch. A slice may end inside a
		// row, a relabel, or a path flip; no references to a suspended stack
		// frame are retained. The immutable CSR is the only shared storage.
		struct matching_engine {
			enum class step {
				auction,
				bid,
				relabel_clear,
				relabel_seed,
				relabel_bfs,
				greedy,
				collect_left,
				phase_init,
				forward,
				roots,
				dfs,
				flip,
				done
			};

			static constexpr bool needs_wide_labels(std::size_t l, std::size_t r) {
				return 2 * uint64(l) + r > (std::numeric_limits<uint32>::max)();
			}

			std::size_t left, right, limit;
			std::vector<uint32> const &lo, &lt, &ro, &rt;
			bool auction_first;
			bipartite_matching_result result;
			// Unsaturated half-distances; width is chosen once at construction.
			std::vector<uint32> level;
			std::vector<uint64> level_large;
			bool wide_labels;
			matching_index_buffer queue, dist;
			std::vector<uint32> ring, cursor, active;
			step state;
			uint64 ticks = 0;
			std::size_t head = 0, tail = 0, live = 0, at = 0, kept = 0, root_at = 0, active_count = 0;
			uint32 edge = 0, vertex = 0, bidder = 0, best = none, shortest = none, chosen = none, root = 0;
			uint64 best_level = 0;
			bool row_open = false, initial_rights = true, all_left_active = false, one_left_isolated = false, active_gaps = false;
			std::size_t phase_gap = 0, root_gap = 0;
			uint32 isolated_left = none;

			constexpr matching_engine(std::size_t l, std::size_t r, std::vector<uint32> const &left_offset,
									  std::vector<uint32> const &left_target, std::vector<uint32> const &right_offset,
									  std::vector<uint32> const &right_target, bool use_auction,
									  std::size_t cardinality_limit = (std::numeric_limits<std::size_t>::max)())
				: left(l), right(r), limit((std::min)({l, r, left_target.size(), cardinality_limit})), lo(left_offset), lt(left_target), ro(right_offset), rt(right_target),
				  auction_first(use_auction), result{0, std::vector<uint32>(l, none), std::vector<uint32>(r, none)},
				  wide_labels(needs_wide_labels(l, r)), state(use_auction ? step::auction : step::greedy) {
				queue.narrow = left <= (std::numeric_limits<uint16>::max)();
				// A reached left has at most right matched edges on a simple path.
				dist.narrow = queue.narrow || right < (std::numeric_limits<uint16>::max)();
				if (limit == 0) {
					state = step::done;
				} else if (use_auction) {
					if (wide_labels)
						level_large.resize(left);
					else
						level.resize(left);
					ring.resize(right + 1);
					for (uint32 w = 0; w < right; ++w) ring[w] = w;
					tail = live = right;
				}
			}

			matching_engine(matching_engine const &) = delete;
			matching_engine &operator=(matching_engine const &) = delete;
			matching_engine(matching_engine &&) = delete;
			matching_engine &operator=(matching_engine &&) = delete;

			constexpr void push(uint32 w) {
				ring[tail] = w;
				if (++tail == ring.size()) tail = 0;
				++live;
			}

			// Main's uncapped FIFO auction and vertex-period relabel clock.
			// Reserve whole rows outside the minimum-label edge loop.
			template<typename ObserveWork, typename Label, typename Index>
			constexpr void auction_slice(uint64 &allowance, ObserveWork &observe, std::vector<Label> &labels, matching_index_view<Index> pending) {
				constexpr Label infinity = (std::numeric_limits<Label>::max)();
				auto *ml = result.left_pair.data();
				auto *mr = result.right_pair.data();
				uint64 units = allowance;
				uint64 const period = uint64(left) + right;
				auto local_head = head, local_tail = tail, local_live = live, size = result.size;
				auto local_ticks = ticks;
				while (units != 0 && local_live != 0 && size != limit) {
					if (local_ticks == period) {
						// Reserve before touching relabel state; on failure all local
						// auction progress must still be committed for resumption.
						try {
							pending.reserve(left);
						} catch (...) {
							head = local_head;
							tail = local_tail;
							live = local_live;
							result.size = size;
							ticks = local_ticks;
							throw;
						}
						observe(true, period + lt.size());
						if (units < 3 * uint64(left) + lt.size()) {
							at = 0;
							state = step::relabel_clear;
							break;
						}
						units -= 2 * uint64(left);
						std::ranges::fill(labels, infinity);
						pending.clear();
						for (uint32 l = 0; l < left; ++l)
							if (ml[l] == none) {
								labels[l] = 0;
								pending.push_back(l);
							}
						for (std::size_t pos = 0; pos < pending.size(); ++pos) {
							uint32 const l = pending[pos];
							units -= 1 + uint64(lo[l + 1] - lo[l]);
							for (uint32 k = lo[l]; k < lo[l + 1]; ++k) {
								uint32 const u = mr[lt[k]];
								if (u != none && labels[u] > labels[l] + 1) {
									labels[u] = labels[l] + 1;
									pending.push_back(u);
								}
							}
						}
						local_ticks = 0;
						if (units == 0) break;
					}
					if (initial_rights) {
						// Original bidders are consecutive: reserve their entire
						// affordable CSR prefix outside the bidder loop.
						std::size_t end = local_head + std::size_t((std::min)(units, uint64(right - local_head)));
						auto const cost = [&](std::size_t stop) {
							return uint64(stop - local_head) + ro[stop] - ro[local_head];
						};
						if (cost(end) > units) {
							std::size_t low = local_head, high = end;
							while (low < high) {
								std::size_t const mid = low + (high - low + 1) / 2;
								if (cost(mid) <= units)
									low = mid;
								else
									high = mid - 1;
							}
							end = low;
						}
						std::size_t const begin = local_head;
						while (local_head < end && size != limit) {
							uint32 const w = uint32(local_head++);
							--local_live;
							uint32 selected = none;
							Label minimum_level = infinity;
							for (uint32 k = ro[w]; k < ro[w + 1]; ++k)
								if (labels[rt[k]] < minimum_level) {
									minimum_level = labels[rt[k]];
									selected = rt[k];
								}
							if (selected == none) continue;
							uint32 const old = ml[selected];
							if (old != none) {
								mr[old] = none;
								ring[local_tail] = old;
								if (++local_tail == ring.size()) local_tail = 0;
								++local_live;
							} else
								++size;
							ml[selected] = w;
							mr[w] = selected;
							labels[selected] = minimum_level + 1;
						}
						uint64 const work = uint64(local_head - begin) + ro[local_head] - ro[begin];
						units -= work;
						local_ticks += local_head - begin;
						observe(true, work);
						if (local_head == right) initial_rights = false;
						if (units == 0 || local_live == 0 || size == limit) break;
					}
					uint64 const reserved = units;
					uint64 credit = reserved;
					while (local_live != 0 && size != limit && local_ticks != period) {
						uint32 const w = ring[local_head];
						uint64 const work = ro[w + 1] - ro[w];
						if (work + 1 > credit) break;
						credit -= work + 1;
						++local_ticks;
						observe(true, 1);
						observe(true, work);
						if (++local_head == ring.size()) local_head = 0;
						--local_live;
						uint32 selected = none;
						Label minimum_level = infinity;
						for (uint32 k = ro[w]; k < ro[w + 1]; ++k)
							if (labels[rt[k]] < minimum_level) {
								minimum_level = labels[rt[k]];
								selected = rt[k];
							}
						if (selected == none) continue;
						uint32 const old = ml[selected];
						if (old != none) {
							mr[old] = none;
							ring[local_tail] = old;
							if (++local_tail == ring.size()) local_tail = 0;
							++local_live;
						} else
							++size;
						ml[selected] = w;
						mr[w] = selected;
						labels[selected] = minimum_level + 1;
					}
					units -= reserved - credit;
					if (units == 0 || local_live == 0 || size == limit) break;
					if (local_ticks == period) continue;
					// Preserve a partially inspected boundary bid.
					--units;
					++local_ticks;
					observe(true, 1);
					bidder = ring[local_head];
					if (initial_rights && local_head + 1 == right) initial_rights = false;
					if (++local_head == ring.size()) local_head = 0;
					--local_live;
					uint64 const work = ro[bidder + 1] - ro[bidder];
					observe(true, work);
					edge = ro[bidder];
					best = none;
					best_level = infinity;
					state = step::bid;
					break;
				}
				allowance = units;
				head = local_head;
				tail = local_tail;
				live = local_live;
				result.size = size;
				ticks = local_ticks;
				if (size == limit)
					state = step::done;
				else if (local_live == 0 && state == step::auction)
					state = step::done;
			}

			template<typename ObserveWork>
			constexpr void greedy_slice(uint64 &allowance, ObserveWork &observe) {
				auto *ml = result.left_pair.data();
				auto *mr = result.right_pair.data();
				uint64 units = allowance;
				std::size_t pos = at, size = result.size;
				while (pos < left && size != limit && units != 0) {
					uint32 begin = edge;
					if (!row_open) {
						--units;
						begin = lo[pos];
						if (lo[pos] != lo[pos + 1])
							++kept;
						else
							isolated_left = uint32(pos);
					}
					uint32 const end = begin + uint32((std::min)(units, uint64(lo[pos + 1] - begin)));
					uint32 k = begin;
					for (; k < end; ++k) {
						uint32 const w = lt[k];
						if (mr[w] == none) {
							ml[pos] = w;
							mr[w] = uint32(pos);
							++size;
							++k;
							break;
						}
					}
					units -= k - begin;
					if (ml[pos] == none && k != lo[pos + 1]) {
						edge = k;
						row_open = true;
						break;
					}
					++pos;
					row_open = false;
				}
				if constexpr (requires { observe.greedy_work(uint64{}); }) observe.greedy_work(allowance - units);
				at = pos;
				result.size = size;
				allowance = units;
				if (size == limit || (pos == left && size == kept))
					state = step::done;
				else if (pos == left) {
					active_count = kept;
					// Implicit ids are safe only when every left is active.
					all_left_active = kept == left;
					if (all_left_active) active_count = left;
					one_left_isolated = kept + 1 == left;
					active_gaps = left - kept <= kept / 4;
					if (!all_left_active && !one_left_isolated) active.resize(active_gaps ? left - kept : kept);
					queue.reserve(kept);
					dist.resize(left);
					cursor.resize(left);
					at = kept = 0;
					state = all_left_active || one_left_isolated ? step::phase_init : step::collect_left;
				}
			}

			// Units charge edge inspections and vertex/queue/stack operations.
			// Long scans reserve a chunk outside their edge loop.
			template<typename ObserveWork, typename Label, typename Index, typename Distance>
			constexpr bool run_typed(uint64 units, ObserveWork &observe, std::vector<Label> &labels, matching_index_view<Index> pending, matching_index_view<Distance> distances) {
				constexpr Label infinity = (std::numeric_limits<Label>::max)();
				uint64 const allowance = units;
				auto &ml = result.left_pair;
				auto &mr = result.right_pair;
				while (units != 0 && state != step::done && result.size != limit) {
					switch (state) {
					case step::auction:
						auction_slice(units, observe, labels, pending);
						break;
					case step::bid: {
						uint32 const end = edge + uint32((std::min)(units, uint64(ro[bidder + 1] - edge)));
						units -= end - edge;
						Label minimum_level = Label(best_level);
						uint32 selected = best;
						for (uint32 k = edge; k < end; ++k)
							if (labels[rt[k]] < minimum_level) {
								minimum_level = labels[rt[k]];
								selected = rt[k];
							}
						edge = end;
						best_level = minimum_level;
						best = selected;
						if (edge != ro[bidder + 1]) break;
						if (best != none) {
							uint32 const old = ml[best];
							if (old != none) {
								mr[old] = none;
								push(old);
							} else
								++result.size;
							ml[best] = bidder;
							mr[bidder] = best;
							labels[best] = Label(best_level + 1);
						}
						state = result.size == limit ? step::done : step::auction;
						break;
					}
					case step::relabel_clear: {
						std::size_t const end = at + std::size_t((std::min)(units, uint64(left - at)));
						units -= end - at;
						std::fill(labels.begin() + at, labels.begin() + end, infinity);
						at = end;
						if (at == left) {
							at = 0;
							pending.clear();
							state = step::relabel_seed;
						}
						break;
					}
					case step::relabel_seed: {
						std::size_t const end = at + std::size_t((std::min)(units, uint64(left - at)));
						units -= end - at;
						for (; at < end; ++at)
							if (ml[at] == none) {
								labels[at] = 0;
								pending.push_back(uint32(at));
							}
						if (at == left) {
							at = 0;
							row_open = false;
							state = step::relabel_bfs;
						}
						break;
					}
					case step::relabel_bfs: {
						if (!row_open) {
							if (at == pending.size()) {
								ticks = 0;
								state = step::auction;
								break;
							}
							--units;
							vertex = pending[at++];
							edge = lo[vertex];
							row_open = true;
						}
						uint32 const end = edge + uint32((std::min)(units, uint64(lo[vertex + 1] - edge)));
						units -= end - edge;
						for (; edge < end; ++edge) {
							uint32 const u = mr[lt[edge]];
							if (u != none && labels[u] > labels[vertex] + 1) {
								labels[u] = labels[vertex] + 1;
								pending.push_back(u);
							}
						}
						if (edge == lo[vertex + 1]) row_open = false;
						break;
					}
					case step::greedy:
						greedy_slice(units, observe);
						break;
					case step::collect_left: {
						std::size_t const end = at + std::size_t((std::min)(units, uint64(left - at)));
						units -= end - at;
						for (; at < end; ++at)
							if ((lo[at] != lo[at + 1]) != active_gaps) active[kept++] = uint32(at);
						if (at == left) {
							active.resize(kept);
							active_count = active_gaps ? left - kept : kept;
							ring.clear();
							at = 0;
							state = step::phase_init;
							pending.clear();
						}
						break;
					}
					case step::phase_init: {
						if (result.size == limit || active_count == 0) {
							state = step::done;
							break;
						}
						if (at == 0) {
							phase_gap = 0;
							observe(false, 1);
							if constexpr (requires { observe.hk_work(uint64{}); }) observe.hk_work(active_count);
							shortest = none;
						}
						std::size_t const end = at + std::size_t((std::min)(units, uint64(active_count - at)));
						units -= end - at;
						for (; at < end; ++at) {
							uint32 const l = active_left(at, phase_gap);
							distances[l] = none;
							cursor[l] = lo[l];
							if (ml[l] == none) {
								distances[l] = 0;
								pending.push_back(l);
							}
						}
						if (at == active_count) {
							at = 0;
							row_open = false;
							state = step::forward;
						}
						break;
					}
					case step::forward: {
						if (!row_open) {
							if (at == pending.size() || distances[pending[at]] >= shortest) {
								pending.clear();
								at = kept = 0;
								state = shortest == none ? step::done : step::roots;
								root_at = root_gap = 0;
								break;
							}
							--units;
							vertex = pending[at++];
							edge = lo[vertex];
							row_open = true;
							if constexpr (requires { observe.hk_work(uint64{}); }) observe.hk_work(lo[vertex + 1] - edge);
							if constexpr (requires { observe.hk_scan_left(vertex, uint64{}); }) observe.hk_scan_left(vertex, lo[vertex + 1] - edge);
						}
						uint32 const end = edge + uint32((std::min)(units, uint64(lo[vertex + 1] - edge)));
						units -= end - edge;
						uint32 const next = distances[vertex] + 1;
						for (; edge < end; ++edge) {
							uint32 const u = mr[lt[edge]];
							if (u == none)
								shortest = (std::min)(shortest, next);
							else if (distances[u] == none && next < shortest) {
								distances[u] = next;
								pending.push_back(u);
							}
						}
						if (edge == lo[vertex + 1]) row_open = false;
						break;
					}
					case step::roots: {
						if (result.size == limit) {
							state = step::done;
							break;
						}
						if (root_at == active_count) {
							at = 0;
							pending.clear();
							state = step::phase_init;
							break;
						}
						--units;
						root = active_left(root_at, root_gap);
						++root_at;
						if (ml[root] != none || distances[root] == none) break;
						pending.push_back(root);
						state = step::dfs;
						break;
					}
					case step::dfs: {
						if (pending.empty()) {
							state = step::roots;
							break;
						}
						uint32 const l = pending.back();
						if (cursor[l] == lo[l + 1]) {
							--units;
							distances[l] = none;
							pending.pop_back();
							break;
						}
						uint32 const begin = cursor[l];
						uint32 const end = begin + uint32((std::min)(units, uint64(lo[l + 1] - begin)));
						uint32 const next = distances[l] + 1;
						while (cursor[l] < end) {
							uint32 const w = lt[cursor[l]++], u = mr[w];
							if (u == none) {
								if (next != shortest) continue;
								chosen = w;
								state = step::flip;
								if constexpr (requires { observe.hk_augment(root, pending.size()); }) observe.hk_augment(root, pending.size());
								break;
							}
							if (distances[u] == next && next < shortest) {
								pending.push_back(u);
								break;
							}
						}
						units -= cursor[l] - begin;
						if constexpr (requires { observe.hk_work(uint64{}); }) observe.hk_work(cursor[l] - begin);
						break;
					}
					case step::flip: {
						std::size_t const count = std::size_t((std::min)(units, uint64(pending.size())));
						units -= count;
						for (std::size_t i = 0; i < count; ++i) {
							uint32 const l = pending.back(), old = ml[l];
							pending.pop_back();
							ml[l] = chosen;
							mr[chosen] = l;
							chosen = old;
						}
						if (pending.empty()) {
							++result.size;
							state = result.size == limit ? step::done : step::roots;
						}
						break;
					}
					case step::done:
						break;
					}
				}
				if (result.size == limit || (state == step::auction && live == 0)
					|| (state == step::phase_init && active_count == 0)
					|| (state == step::forward && !row_open && at == pending.size() && shortest == none)) state = step::done;
				if constexpr (requires { observe.engine_work(auction_first, uint64{}); }) observe.engine_work(auction_first, allowance - units);
				return state == step::done;
			}

			constexpr uint32 active_left(std::size_t position, std::size_t &gap) const {
				if (all_left_active) return uint32(position);
				if (one_left_isolated) return uint32(position + std::size_t(position >= isolated_left));
				if (active_gaps) {
					uint32 l = uint32(position + gap);
					while (gap < active.size() && l == active[gap]) {
						++gap;
						++l;
					}
					return l;
				}
				return active[position];
			}

			template<typename ObserveWork, typename Label>
			constexpr bool run_labels(uint64 units, ObserveWork &observe, std::vector<Label> &labels) {
				if (queue.narrow) return run_typed(units, observe, labels, matching_index_view<uint16>{queue.compact}, matching_index_view<uint16>{dist.compact});
				if (dist.narrow) return run_typed(units, observe, labels, matching_index_view<uint32>{queue.large}, matching_index_view<uint16>{dist.compact});
				return run_typed(units, observe, labels, matching_index_view<uint32>{queue.large}, matching_index_view<uint32>{dist.large});
			}

			template<typename ObserveWork>
			constexpr bool run(uint64 units, ObserveWork &observe) {
				if (wide_labels) return run_labels(units, observe, level_large);
				return run_labels(units, observe, level);
			}
		};

		/**
		 * @brief Maximum matching on two immutable CSR directions. Engines share
		 * only adjacency, and B allocates its state after A's initial allowance.
		 * Internal observer hooks must not throw. cardinality_limit must be a
		 * proved upper bound on maximum cardinality.
		 */
		template<typename ObserveWork = matching_work_observer>
		[[nodiscard]] constexpr bipartite_matching_result bipartite_matching_csr(std::size_t left, std::size_t right,
																				 std::vector<uint32> const &left_offset, std::vector<uint32> const &left_target,
																				 std::vector<uint32> const &right_offset, std::vector<uint32> const &right_target, ObserveWork observe_work = {},
																				 std::size_t cardinality_limit = (std::numeric_limits<std::size_t>::max)()) {
			atl_assert(left < none && right < none && left_target.size() <= none);
			matching_engine a(left, right, left_offset, left_target, right_offset, right_target, true, cardinality_limit);
			uint64 const start = 6'000'000;
			if (a.run(start, observe_work)) {
				if constexpr (requires { observe_work.engine_finished(true); }) observe_work.engine_finished(true);
				return std::move(a.result);
			}
			if constexpr (requires { observe_work.engine_started_b(); }) observe_work.engine_started_b();
			matching_engine b(left, right, left_offset, left_target, right_offset, right_target, false, cardinality_limit);
			// At ratio r, total charged work is at most
			// min((1 + 1/r) A + start, (r + 1) B + start), apart
			// from one final slice. Geometric growth bounds that rounding
			// by a constant fraction of work already performed. A keeps
			// the auction uncapped. B alone supplies the
			// O(V + m sqrt(V)) time bound; each engine uses O(V) scratch.
			uint64 slice = 256;
			bool finished = false, winner_a = false;
			while (!finished) {
				if (b.run(slice, observe_work)) {
					finished = true;
				} else if (a.run(99 * slice, observe_work)) {
					finished = winner_a = true;
				} else
					slice = (std::min)(slice + (slice + 7) / 8, (std::numeric_limits<uint64>::max)() / 99);
			}
			if constexpr (requires { observe_work.engine_finished(winner_a); }) observe_work.engine_finished(winner_a);
			return winner_a ? std::move(a.result) : std::move(b.result);
		}
	}

	/**
	 * @brief Maximum matching over separate left and right vertex ranges.
	 * @tparam EdgeList Const forward edge range; parallel edges are permitted.
	 * @param left Number of left vertices.
	 * @param right Number of right vertices.
	 * @param edges Edges with source in `[0, left)` and target in `[0, right)`.
	 * @return Owning mutual pair arrays with `none` for unmatched vertices and their cardinality.
	 * No particular maximum matching is selected when several exist. Input order
	 * is preserved within adjacency rows; no input references are retained.
	 * @pre Both side counts are less than `none`; the edge count is at most `none`
	 * and endpoints are in range (asserted). Edge iteration is stable during the call.
	 * @complexity O(V + m sqrt(V)) worst-case time, V = left + right:
	 * Fixed-ratio interleaving of an uncapped auction and left-first greedy
	 * plus Hopcroft-Karp, after a fixed allowance for the auction alone.
	 * The greedy plus Hopcroft-Karp engine supplies the worst-case bound.
	 * O(left + right + m)
	 * heap storage. All searches use queues or explicit stacks, including on
	 * million-vertex alternating paths. Unsaturated half-distance labels use uint32
	 * when 2*left+right fits below or equals UINT32_MAX, and uint64 otherwise.
	 * Outside an in-progress global relabel, labels at least `left` prove
	 * unreachability. Relabel periods use uint64.
	 * Allocation failures propagate.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr bipartite_matching_result bipartite_matching(std::size_t left, std::size_t right,
																		 EdgeList const &edges) {
		auto const m = detail::checked_edge_count(edges, none);
		atl_assert(left < none && right < none && m <= none);
		std::vector<uint32> left_offset(left + 1, 0), left_target(m), right_offset(right + 1, 0), right_target(m);
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				atl_assert(graph::source(e) < left && graph::target(e) < right);
				++left_offset[graph::source(e) + 1];
				++right_offset[graph::target(e) + 1];
			}
		}
		std::size_t active_left = 0, active_right = 0;
		for (std::size_t v = 0; v < left; ++v) {
			active_left += left_offset[v + 1] != 0;
			left_offset[v + 1] += left_offset[v];
		}
		for (std::size_t v = 0; v < right; ++v) {
			active_right += right_offset[v + 1] != 0;
			right_offset[v + 1] += right_offset[v];
		}
		{
			std::vector<uint32> cl(left_offset.begin(), left_offset.end() - 1), cr(right_offset.begin(), right_offset.end() - 1);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					left_target[cl[graph::source(e)]++] = graph::target(e);
					right_target[cr[graph::target(e)]++] = graph::source(e);
				}
			}
		}
		if ((std::min)(active_left, active_right) == 1) {
			// One edge attains the proven cardinality bound; no search is needed.
			bipartite_matching_result result{1, std::vector<uint32>(left, none), std::vector<uint32>(right, none)};
			for (uint32 l = 0; l < left; ++l)
				if (left_offset[l] != left_offset[l + 1]) {
					uint32 const w = left_target[left_offset[l]];
					result.left_pair[l] = w;
					result.right_pair[w] = l;
					break;
				}
			return result;
		}
		return detail::bipartite_matching_csr(left, right, left_offset, left_target, right_offset, right_target,
											  detail::matching_work_observer{}, (std::min)(active_left, active_right));
	}

	/**
	 * @brief A choice of vertices on both sides of a bipartite graph — what
	 * @ref atl::graph::minimum_vertex_cover and @ref atl::graph::maximum_independent_set produce.
	 */
	struct bipartite_vertex_set {
		std::size_t size = 0;	  ///< number of chosen vertices
		std::vector<uint8> left;  ///< 0/1: left vertex chosen
		std::vector<uint8> right; ///< 0/1: right vertex chosen
	};

	namespace detail {
		/**
		 * @brief The @ref atl::graph::minimum_vertex_cover construction on a prebuilt
		 *        left adjacency `to[offset[l] .. offset[l + 1])`.
		 * @pre @p matching is maximum for these edges (cardinality checked for a valid matching)
		 */
		[[nodiscard]] constexpr bipartite_vertex_set vertex_cover_csr(std::size_t left, std::size_t right,
																	  std::vector<uint32> const &offset, std::vector<uint32> const &to,
																	  bipartite_matching_result const &matching) {
			// alternating BFS from the free lefts: left -> any unmatched edge ->
			// right -> its matched left. (Scanning the one matched edge too is a
			// no-op: its endpoint is already in Z.)
			std::vector<uint8> zl(left, 0), zr(right, 0);
			std::vector<uint32> queue;
			queue.reserve(left);
			for (uint32 l = 0; l < left; ++l)
				if (matching.left_pair[l] == none) {
					zl[l] = 1;
					queue.push_back(l);
				}
			for (std::size_t at = 0; at < queue.size(); ++at) {
				uint32 const l = queue[at];
				for (uint32 k = offset[l]; k < offset[l + 1]; ++k) {
					uint32 const w = to[k];
					if (zr[w]) continue;
					zr[w] = 1;
					uint32 const l2 = matching.right_pair[w];
					if (l2 != none && !zl[l2]) {
						zl[l2] = 1;
						queue.push_back(l2);
					}
				}
			}

			bipartite_vertex_set cover{0, std::move(zl), std::move(zr)};
			for (uint32 l = 0; l < left; ++l) {
				cover.left[l] = !cover.left[l];
				cover.size += cover.left[l];
			}
			for (uint32 w = 0; w < right; ++w) cover.size += cover.right[w];
			atl_assert(cover.size == matching.size); // else the matching was not maximum
			return cover;
		}
	}

	/**
	 * @brief Minimum vertex cover by alternating reachability (König's theorem).
	 * @tparam EdgeList Const forward edge range.
	 * @param left Number of left vertices, less than `none`.
	 * @param right Number of right vertices, less than `none`.
	 * @param edges Stable input edges, at most `none`, with endpoints in range.
	 * @param matching A valid maximum matching of this graph.
	 * @return Owning 0/1 masks with size equal to the maximum matching's size.
	 * @pre Side counts, edge count, endpoints and pair-array sizes are asserted;
	 * validity and mutual consistency of the supplied matching are documented only.
	 * For a valid matching, equality of cover and matching sizes asserts maximum cardinality.
	 * @complexity O(left + right + m) time and heap storage; O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr bipartite_vertex_set minimum_vertex_cover(std::size_t left, std::size_t right, EdgeList const &edges,
																	  bipartite_matching_result const &matching) {
		atl_assert(matching.left_pair.size() == left && matching.right_pair.size() == right);
		auto const m = detail::checked_edge_count(edges, none);
		atl_assert(left < none && right < none && m <= none);
		std::vector<uint32> offset(left + 1, 0), to(m);
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				atl_assert(graph::source(e) < left && graph::target(e) < right);
				++offset[graph::source(e) + 1];
			}
		}
		for (std::size_t v = 0; v < left; ++v) offset[v + 1] += offset[v];
		{
			std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					to[cursor[graph::source(e)]++] = graph::target(e);
				}
			}
		}
		return detail::vertex_cover_csr(left, right, offset, to, matching);
	}

	/**
	 * @brief Complement of the minimum vertex cover, with owning 0/1 masks.
	 * @tparam EdgeList Const forward edge range.
	 * @param left Number of left vertices.
	 * @param right Number of right vertices.
	 * @param edges The same graph used to compute the matching.
	 * @param matching A valid maximum matching of this graph.
	 * @return A set of size `left + right - matching.size` containing no edge.
	 * @pre The minimum_vertex_cover preconditions hold, and `left + right` fits
	 * size_t (asserted). Matching validity and stable iteration are documented only.
	 * @complexity O(left + right + m) time and heap storage; O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr bipartite_vertex_set maximum_independent_set(std::size_t left, std::size_t right, EdgeList const &edges,
																		 bipartite_matching_result const &matching) {
		atl_assert(right <= (std::numeric_limits<std::size_t>::max)() - left);
		auto s = graph::minimum_vertex_cover(left, right, edges, matching);
		for (auto &c : s.left) c = !c;
		for (auto &c : s.right) c = !c;
		s.size = left + right - s.size;
		return s;
	}

	namespace detail {
		/**
		 * @brief Whether the edge list is a DAG — the assert-only guard of the
		 *        cover functions (Kahn's algorithm; zero cost in release
		 *        builds).
		 * @pre every endpoint is in `[0, n)` (asserted)
		 * @complexity O(n + m)
		 */
		template<edge_list EdgeList>
		[[nodiscard]] constexpr bool acyclic(std::size_t n, EdgeList const &edges) {
			auto const m = detail::checked_edge_count(edges, none);
			atl_assert(n < none && m <= none);
			std::vector<uint32> offset(n + 1, 0), to(m);
			std::vector<uint32> indegree(n, 0);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					atl_assert(graph::source(e) < n && graph::target(e) < n);
					++offset[graph::source(e) + 1];
					++indegree[graph::target(e)];
				}
			}
			for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
			{
				std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
				{
					auto edges_it = std::ranges::begin(edges);
					auto edges_last = std::ranges::end(edges);
					for (; edges_it != edges_last; ++edges_it) {
						auto const &e = *edges_it;
						to[cursor[graph::source(e)]++] = graph::target(e);
					}
				}
			}
			std::vector<uint32> queue;
			queue.reserve(n);
			for (uint32 v = 0; v < n; ++v)
				if (indegree[v] == 0) queue.push_back(v);
			for (std::size_t at = 0; at < queue.size(); ++at)
				for (uint32 k = offset[queue[at]]; k < offset[queue[at] + 1]; ++k)
					if (--indegree[to[k]] == 0) queue.push_back(to[k]);
			return queue.size() == n;
		}

		/**
		 * @brief Transitive closure of a DAG as a CSR, `to[offset[u] ..
		 *        offset[u + 1])` the vertices u reaches in increasing order —
		 *        one bitset row per vertex, filled in reverse topological order
		 *        so every edge to a not-yet-reached target costs n/64 word-ORs (an edge
		 *        to a reached one is skipped: its row is already contained).
		 * @pre @p edges form a DAG on `[0, n)` (both asserted); @p m is the checked edge count.
		 * @complexity O(n + m + (n + m) ceil(n/64) + q) time and O(n ceil(n/64) + m + q) storage, where q is the closure edge count
		 */
		template<edge_list EdgeList>
		[[nodiscard]] constexpr std::pair<std::vector<uint32>, std::vector<uint32>> closure_csr(
			std::size_t n, EdgeList const &edges, std::size_t m) {
			atl_assert(n < none && m <= none);
			std::vector<uint32> offset(n + 1, 0), to(m);
			std::vector<uint32> indegree(n, 0);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					atl_assert(graph::source(e) < n && graph::target(e) < n);
					++offset[graph::source(e) + 1];
					++indegree[graph::target(e)];
				}
			}
			for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
			{
				std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
				{
					auto edges_it = std::ranges::begin(edges);
					auto edges_last = std::ranges::end(edges);
					for (; edges_it != edges_last; ++edges_it) {
						auto const &e = *edges_it;
						to[cursor[graph::source(e)]++] = graph::target(e);
					}
				}
			}
			std::vector<uint32> topo;
			topo.reserve(n);
			for (uint32 v = 0; v < n; ++v)
				if (indegree[v] == 0) topo.push_back(v);
			for (std::size_t at = 0; at < topo.size(); ++at)
				for (uint32 k = offset[topo[at]]; k < offset[topo[at] + 1]; ++k)
					if (--indegree[to[k]] == 0) topo.push_back(to[k]);
			atl_assert(topo.size() == n); // a cycle makes chains meaningless

			std::size_t const words = n / 64 + (n % 64 != 0);
			atl_assert(words == 0 || n <= std::vector<uint64>().max_size() / words);
			std::vector<uint64> reach(n * words, 0);
			for (std::size_t i = topo.size(); i-- > 0;) {
				uint32 const u = topo[i];
				for (uint32 k = offset[u]; k < offset[u + 1]; ++k) {
					uint32 const v = to[k];
					uint64 &word = reach[u * words + v / 64];
					uint64 const bit = uint64(1) << (v % 64);
					// v already reached: its finished row arrived with it
					if (word & bit) continue;
					word |= bit;
					for (std::size_t w = 0; w < words; ++w) reach[u * words + w] |= reach[v * words + w];
				}
			}

			std::vector<uint32> closed_offset(n + 1, 0);
			for (std::size_t u = 0; u < n; ++u) {
				std::size_t bits = 0;
				for (std::size_t w = 0; w < words; ++w) bits += std::size_t(std::popcount(reach[u * words + w]));
				atl_assert(bits <= none - closed_offset[u]);
				closed_offset[u + 1] = closed_offset[u] + uint32(bits);
			}
			std::vector<uint32> closed(closed_offset[n]);
			for (std::size_t u = 0, k = 0; u < n; ++u)
				for (std::size_t w = 0; w < words; ++w)
					for (uint64 row = reach[u * words + w]; row; row &= row - 1)
						closed[k++] = uint32(w * 64) + uint32(std::countr_zero(row));
			return {std::move(closed_offset), std::move(closed)};
		}
	}

	/**
	 * @brief What @ref atl::graph::minimum_path_cover computes: vertex-disjoint paths through a
	 * DAG as successor/predecessor links (`none` at path ends).
	 */
	struct path_cover {
		std::size_t count = 0;	  ///< number of paths
		std::vector<uint32> next; ///< path successor per vertex, `none` at path ends
		std::vector<uint32> prev; ///< path predecessor per vertex, `none` at path starts

		/** @brief Reconstruct paths in increasing start-vertex order. @return Owning vertex lists, each start to end. @pre Links describe a path partition. @complexity O(n) time and heap storage; O(1) call stack. */
		[[nodiscard]] constexpr std::vector<std::vector<vertex_id>> paths() const {
			std::vector<std::vector<vertex_id>> out;
			if (prev.empty()) return out;
			atl_assert(next.size() == prev.size());
			atl_assert(count <= prev.size());
			out.reserve(count);
			for (uint32 v = 0; v < prev.size(); ++v) {
				if (prev[v] != none) continue;
				auto &path = out.emplace_back();
				for (uint32 at = v; at != none; at = next[at]) path.push_back(at);
			}
			return out;
		}
	};

	/**
	 * @brief Minimum path cover of a DAG — the fewest vertex-disjoint paths
	 *        (along edges) covering every vertex: split each vertex into
	 *        predecessor/successor copies, match, and each vertex's matched
	 *        right is its path successor; `n - matching` paths by König.
	 * @pre @p edges form a DAG (assert-checked in debug builds; on a cyclic
	 * input matched successors may contain cycles, so the result need not be
	 * a path cover).
	 * @tparam EdgeList Const forward edge range.
	 * @param n Number of vertices, less than `none`.
	 * @param edges Stable DAG edges, at most `none`, with endpoints in `[0, n)`.
	 * @return Owning links and the minimum number of paths, `n - matching.size`.
	 * @pre The size and endpoint bounds of bipartite_matching hold (asserted).
	 * @complexity O(n + m sqrt(n)) worst-case time, O(n + m) heap storage, O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr path_cover minimum_path_cover(std::size_t n, EdgeList const &edges) {
		atl_assert(detail::acyclic(n, edges));
		auto match = graph::bipartite_matching(n, n, edges);
		return {n - match.size, std::move(match.left_pair), std::move(match.right_pair)};
	}

	/**
	 * @brief What @ref atl::graph::minimum_chain_cover computes: the chain partition plus the
	 * maximum antichain that certifies it.
	 */
	struct chain_cover {
		std::size_t count = 0;		  ///< number of chains
		std::vector<uint32> next;	  ///< chain successor per vertex (a reachable vertex), `none` at chain ends
		std::vector<uint32> prev;	  ///< chain predecessor, `none` at chain starts
		std::vector<uint8> antichain; ///< 0/1: in a maximum antichain (exactly `count` vertices)

		/** @brief Reconstruct chains in increasing start-vertex order. @return Owning vertex lists, each start to end. @pre Links describe a chain partition. @complexity O(n) time and heap storage; O(1) call stack. */
		[[nodiscard]] constexpr std::vector<std::vector<vertex_id>> chains() const {
			std::vector<std::vector<vertex_id>> out;
			if (prev.empty()) return out;
			atl_assert(next.size() == prev.size());
			atl_assert(count <= prev.size());
			out.reserve(count);
			for (uint32 v = 0; v < prev.size(); ++v) {
				if (prev[v] != none) continue;
				auto &chain = out.emplace_back();
				for (uint32 at = v; at != none; at = next[at]) chain.push_back(at);
			}
			return out;
		}
	};

	namespace detail {
		/** @brief Decompose an integral covering flow, keeping each vertex on its first path. */
		template<typename Arc, flow_value Flow>
		[[nodiscard]] constexpr chain_cover chain_cover_from_flow(std::size_t n, std::vector<Arc> const &arcs,
																  max_flow_result<Flow> flow) {
			uint32 const source = uint32(2 * n), sink = source + 1;
			chain_cover result{std::size_t(flow.value), std::vector<uint32>(n, none),
							   std::vector<uint32>(n, none), std::vector<uint8>(n, 0)};
			for (uint32 v = 0; v < n; ++v)
				result.antichain[v] = flow.source_side[2 * v] && !flow.source_side[2 * v + 1];

			std::vector<uint32> offset(2 * n + 3, 0), index(arcs.size());
			for (auto const &arc : arcs) ++offset[arc.from + 1];
			for (std::size_t v = 0; v < 2 * n + 2; ++v) offset[v + 1] += offset[v];
			std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
			for (uint32 i = 0; i < arcs.size(); ++i) index[cursor[arcs[i].from]++] = i;
			cursor.assign(offset.begin(), offset.end() - 1);
			std::vector<uint8> seen(n, 0);
			for (std::size_t chain = 0; chain < result.count; ++chain) {
				uint32 last = none;
				for (uint32 at = source; at != sink;) {
					if (at < source && at % 2 == 0 && !seen[at / 2]) {
						uint32 const v = at / 2;
						seen[v] = 1;
						if (last != none) {
							result.next[last] = v;
							result.prev[v] = last;
						}
						last = v;
					}
					while (cursor[at] < offset[at + 1] && flow.edge_flow[index[cursor[at]]] == 0) ++cursor[at];
					atl_assert(cursor[at] < offset[at + 1]);
					uint32 const edge_index = index[cursor[at]];
					--flow.edge_flow[edge_index];
					at = arcs[edge_index].to;
				}
				atl_assert(last != none);
			}
			return result;
		}

		/**
		 * @brief Minimum covering flow on the original DAG, starting from n singleton paths.
		 *
		 * Cancel as much flow as possible from sink to source in the singleton
		 * cover's residual. Forward source/sink arcs can be omitted: they only
		 * return to the cancellation source or leave its unreachable sink. Every
		 * cancellation source edge has capacity one, so int32 arithmetic suffices.
		 * The split edges have lower bound one; all other original capacities
		 * are n+1, exceeding the cover size. Thus the minimum-flow cut's forward
		 * split edges certify a maximum antichain. Decompose the integral flow
		 * into paths, retaining each vertex only on its first path: skipping
		 * repeated vertices preserves reachability. An empty path would imply
		 * a smaller cover than the minimum flow, so every path yields a chain.
		 * @pre Stable DAG edges with endpoints in [0,n), n < 2^30-1 and
		 * m+3n <= UINT32_MAX/2 (asserted, as is acyclicity); m is the checked edge count.
		 * @return Minimum partition and maximum antichain, with unspecified ties.
		 * @complexity O(n^2 sqrt(m+n) + n(m+n)) time, O(n+m) heap storage,
		 * O(1) call stack; decomposition takes O(m+n^2) time.
		 */
		template<edge_list EdgeList>
		[[nodiscard]] constexpr chain_cover minimum_chain_cover_by_cancellation(std::size_t n, EdgeList const &edges, std::size_t m) {
			atl_assert(n < (std::size_t(1) << 30) - 1);
			atl_assert(uint64(2) * (uint64(m) + uint64(3) * n) <= none);
			uint32 const source = uint32(2 * n), sink = source + 1;
			int32 const wide = int32(n) + 1;
			std::vector<graph::flow_arc<int32>> arcs;
			arcs.reserve(m + 3 * n);
			for (uint32 v = 0; v < n; ++v) {
				arcs.push_back({2 * v, 2 * v + 1, wide - 1});
				arcs.push_back({2 * v, source, 1});
				arcs.push_back({sink, 2 * v + 1, 1});
			}
			{
				auto edges_it = std::ranges::begin(edges);
				auto const edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &edge = *edges_it;
					atl_assert(graph::source(edge) < n && graph::target(edge) < n);
					arcs.push_back({2 * graph::source(edge) + 1, 2 * graph::target(edge), wide});
				}
			}
			// Check the cached original edges so debug validation does not walk
			// the caller's range again. Dividing split endpoints restores the DAG.
			atl_assert(detail::acyclic(n, arcs | std::views::drop(3 * n) | std::views::transform([](graph::flow_arc<int32> const &edge) {
											  return graph::arc<>{edge.from / 2, edge.to / 2};
										  })));
			auto flow = graph::max_flow(2 * n + 2, arcs, sink, source);
			flow.value = int32(n) - flow.value;
			for (auto &side : flow.source_side) side = uint8(1 - side);
			for (std::size_t v = 0; v < n; ++v) {
				++flow.edge_flow[3 * v];
				for (std::size_t const index : {3 * v + 1, 3 * v + 2}) {
					flow.edge_flow[index] = 1 - flow.edge_flow[index];
					std::swap(arcs[index].from, arcs[index].to);
				}
			}
			return detail::chain_cover_from_flow(n, arcs, std::move(flow));
		}

		/** @brief Match the reachability closure and extract its Dilworth certificate. */
		template<edge_list EdgeList>
		[[nodiscard]] constexpr chain_cover minimum_chain_cover_by_closure(std::size_t n, EdgeList const &edges, std::size_t m) {
			// one closure CSR serves the matching and the cover; only the right
			// side's adjacency is derived (a transpose, already in left order)
			auto const [offset, to] = detail::closure_csr(n, edges, m);
			std::vector<uint32> in_offset(n + 1, 0), in_from(to.size());
			for (auto const v : to) ++in_offset[v + 1];
			std::size_t active_left = 0, active_right = 0;
			for (std::size_t v = 0; v < n; ++v) {
				active_left += offset[v] != offset[v + 1];
				active_right += in_offset[v + 1] != 0;
				in_offset[v + 1] += in_offset[v];
			}
			{
				std::vector<uint32> cursor(in_offset.begin(), in_offset.end() - 1);
				for (uint32 u = 0; u < n; ++u)
					for (uint32 k = offset[u]; k < offset[u + 1]; ++k) in_from[cursor[to[k]]++] = u;
			}
			auto match = detail::bipartite_matching_csr(n, n, offset, to, in_offset, in_from,
														matching_work_observer{}, (std::min)(active_left, active_right));
			// the antichain: both split copies outside the cover (König)
			auto const cover = detail::vertex_cover_csr(n, n, offset, to, match);
			chain_cover r{n - match.size, std::move(match.left_pair), std::move(match.right_pair),
						  std::vector<uint8>(n, 0)};
			for (uint32 v = 0; v < n; ++v) r.antichain[v] = !cover.left[v] && !cover.right[v];
			return r;
		}

		/** @brief Choose the dense method using input counts only; m <= none. */
		[[nodiscard]] constexpr bool chain_cover_use_closure(std::size_t n, std::size_t m) {
			// closure edge ids are uint32: at most n (n - 1) / 2 closure edges must fit
			if (n == 0 || uint64(n) * (n - 1) / 2 > none) return false;
			// Measured crossover: closure wins once about two ninths of all vertex
			// pairs are input edges, at every tested size. Its at most n^2 / 2
			// closure edges then stay within a constant factor of the input, and
			// cancellation's flow network needs more memory than the closure.
			// n < 2^17 here and m <= none keep both products within uint64.
			return 9 * uint64(m) >= uint64(n) * n;
		}
	}

	/**
	 * @brief Minimum chain cover and maximum antichain of a DAG's reachability
	 *        poset. Dense inputs use split-graph
	 *        matching on the transitive closure; other inputs cancel a covering
	 *        flow on the original DAG. Both construct owning partition links
	 *        and a maximum antichain. The two certify each other by Dilworth's
	 *        theorem: every antichain is at most every chain cover's size,
	 *        and these are equal. Choices among optimal results are unspecified.
	 * @pre @p edges form a DAG (assert-checked in debug builds).
	 * @tparam EdgeList Const forward edge range.
	 * @param n Number of vertices, less than `none`.
	 * @param edges Stable DAG edges, at most `none`, with endpoints in `[0, n)`.
	 * @return Owning chain links and a maximum-antichain mask of `count` vertices.
	 * @pre On the cancellation branch, n < 2^30-1 and m+3n <= UINT32_MAX/2
	 * (asserted). The closure branch runs only when every possible closure edge id fits uint32.
	 * @complexity Cancellation: O(n^2 sqrt(m+n) + n(m+n)) time, O(n+m) heap
	 * storage, including O(m+n^2) decomposition time. Closure:
	 * O(n + m + (n+m) ceil(n/64) + q sqrt(n)) conservative time,
	 * O(n ceil(n/64) + m + q) heap storage, where q is the closure edge count.
	 * Dispatch uses O(1) time for sized ranges, O(m) otherwise. O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr chain_cover minimum_chain_cover(std::size_t n, EdgeList const &edges) {
		auto const m = detail::checked_edge_count(edges, none);
		atl_assert(n < none);
		if (detail::chain_cover_use_closure(n, m)) return detail::minimum_chain_cover_by_closure(n, edges, m);
		return detail::minimum_chain_cover_by_cancellation(n, edges, m);
	}

	/**
	 * @brief Membership of an edge across *all* maximum matchings — what
	 * @ref atl::graph::matching_edge_roles decides per input edge.
	 */
	enum class matching_edge : uint8 {
		forbidden, ///< in no maximum matching
		allowed,   ///< in some maximum matching, but not all
		mandatory, ///< in every maximum matching
	};

	/**
	 * @brief Classify every edge by its role across the maximum matchings —
	 *        the fine (SCC) part of the Dulmage–Mendelsohn decomposition.
	 *
	 * Over the flow-residual digraph of any one maximum matching (unmatched
	 * edges left->right, matched edges right->left, plus source/sink arcs
	 * encoding the free vertices), one rerouting criterion decides
	 * everything: an edge's unit can be moved iff its endpoints share a
	 * strongly connected component. Same SCC = `allowed`; different SCCs =
	 * `mandatory` if matched, `forbidden` if not. Parallel copies classify
	 * themselves (the matched copy's arc and an unmatched copy's arc form a
	 * 2-cycle, so no specific copy is ever mandatory).
	 *
	 * Pay-per-use like the König functions: pass the graph again plus a
	 * **maximum** matching for it.
	 * @pre @p matching is a maximum matching of these edges with pair arrays
	 *      of sizes @p left and @p right (sizes asserted)
	 * @tparam EdgeList Const forward edge range.
	 * @param left Number of left vertices.
	 * @param right Number of right vertices.
	 * @param edges Stable graph edges in output order, including distinct parallel copies.
	 * @param matching A valid maximum matching for this graph (validity documented only).
	 * @return One role per input edge, in input iteration order.
	 * @pre `left + right + 2 < none` and `m + left + right < none` (asserted),
	 * so residual vertices and edges fit CSR ids and size_t on 32-bit targets.
	 * Endpoints and pair-array sizes are asserted; iteration must remain stable.
	 * @complexity O(left + right + m) time and heap storage, O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr std::vector<matching_edge> matching_edge_roles(std::size_t left, std::size_t right,
																		   EdgeList const &edges,
																		   bipartite_matching_result const &matching) {
		atl_assert(matching.left_pair.size() == left && matching.right_pair.size() == right);
		auto const m = detail::checked_edge_count(edges, none);
		atl_assert(left < none && right < none && m <= none);
		atl_assert(uint64(left) + right + 2 < none);
		atl_assert(uint64(m) + left + right < none);
		uint32 const s = uint32(left + right), t = s + 1;
		std::vector<arc<>> arcs;
		arcs.reserve(m + left + right);
		std::vector<uint8> matched_copy(left, 0); // one copy per pair plays the matched role
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				atl_assert(graph::source(e) < left && graph::target(e) < right);
				uint32 const l = graph::source(e), r = uint32(left) + graph::target(e);
				if (matching.left_pair[l] == graph::target(e) && !matched_copy[l]) {
					matched_copy[l] = 1;
					arcs.push_back({r, l});
				} else {
					arcs.push_back({l, r});
				}
			}
		}
		for (uint32 l = 0; l < left; ++l)
			arcs.push_back(matching.left_pair[l] == none ? arc<>{s, l} : arc<>{l, s});
		for (uint32 r = 0; r < right; ++r)
			arcs.push_back(matching.right_pair[r] == none ? arc<>{uint32(left) + r, t}
														  : arc<>{t, uint32(left) + r});

		auto const components = graph::scc(csr(left + right + 2, arcs));
		std::vector<matching_edge> kind(m);
		std::size_t i = 0;
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				uint32 const l = graph::source(e), r = uint32(left) + graph::target(e);
				if (components.same(l, r))
					kind[i] = matching_edge::allowed;
				else if (matching.left_pair[l] == graph::target(e))
					kind[i] = matching_edge::mandatory;
				else
					kind[i] = matching_edge::forbidden;
				++i;
			}
		}
		return kind;
	}
}
