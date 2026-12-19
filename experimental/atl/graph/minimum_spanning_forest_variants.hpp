#pragma once
#include <atl/graph/dense_prim.hpp>
#include <atl/graph/kruskal.hpp>
#include <atl/graph/kruskal_reconstruction_forest.hpp>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

/** @file
 * @brief Experimental MST contenders; never selected by the public library.
 * Same weight/ID order, normalized Prim ties, and result types as atl::graph.
 * Sorting scratch dies before endpoint gathering and DSU construction.
 */
namespace atl::experimental {
	/** @brief Sorting choices for the sequential-endpoint scan contenders. */
	enum class mst_order { pair_radix,
						   planes,
						   comparison,
						   hybrid,
						   radix11 };

	namespace mst_detail {
		using graph::vertex_id;

		struct endpoints {
			vertex_id from, to;
		};

		// Separate contiguous key/ID arrays move in lockstep, avoiding record padding.
		// Peak sorting payload: 2*(sizeof(U)+4)*m bytes, plus the histograms.
		template<unsigned Bits, typename U, typename Key>
		std::vector<vertex_id> pair_order(std::size_t count, Key const &key, bool comparison) {
			constexpr std::size_t digits = (sizeof(U) * 8 + Bits - 1) / Bits;
			constexpr std::size_t buckets = std::size_t(1) << Bits;
			std::array<std::array<std::size_t, buckets>, digits> histogram{};
			std::vector<U> keys(count);
			std::vector<vertex_id> ids(count);
			bool ordered = true, reversed = true;
			for (std::size_t i = 0; i < count; ++i) {
				ids[i] = vertex_id(i);
				keys[i] = key(vertex_id(i));
				if (i != 0) {
					ordered = ordered && keys[i - 1] <= keys[i];
					reversed = reversed && keys[i - 1] >= keys[i];
				}
				if (!comparison)
					for (std::size_t pass = 0; pass < digits; ++pass)
						++histogram[pass][std::size_t((keys[i] >> (pass * Bits)) & U(buckets - 1))];
			}
			if (ordered) return ids;
			if (reversed) {
				std::ranges::reverse(ids);
				for (std::size_t first = 0; first < count;) {
					auto last = first + 1;
					while (last < count && keys[ids[first]] == keys[ids[last]]) ++last;
					std::ranges::reverse(std::span(ids).subspan(first, last - first));
					first = last;
				}
				return ids;
			}
			if (comparison) {
				std::ranges::sort(ids, [&](vertex_id a, vertex_id b) { return keys[a] < keys[b] || (keys[a] == keys[b] && a < b); });
				return ids;
			}
			std::vector<U> next_keys(count);
			std::vector<vertex_id> next_ids(count);
			for (std::size_t pass = 0; pass < digits; ++pass) {
				auto &row = histogram[pass];
				if (std::ranges::find(row, count) != row.end()) continue;
				std::size_t offset = 0;
				for (auto &bucket : row) {
					auto size = bucket;
					bucket = offset;
					offset += size;
				}
				for (std::size_t i = 0; i < count; ++i) {
					auto destination = row[std::size_t((keys[i] >> (pass * Bits)) & U(buckets - 1))]++;
					next_keys[destination] = keys[i];
					next_ids[destination] = ids[i];
				}
				keys.swap(next_keys);
				ids.swap(next_ids);
			}
			return ids;
		}

		template<mst_order Order, typename R, typename Compare, typename Scan>
		void sorted(vertex_id n, R const &edges, Compare const &comp, Scan const &scan) {
			using W = graph::detail::list_weight_t<R>;
			auto gather = [&](auto const &ids, auto const &at, bool) {
				std::vector<endpoints> points(ids.size());
				for (std::size_t i = 0; i < ids.size(); ++i) {
					auto const &e = at(ids[i]);
					points[i] = {graph::source(e), graph::target(e)};
				}
				std::invoke(scan, ids, points, at);
			};
			if constexpr (Order != mst_order::planes && std::ranges::random_access_range<R const> && std::ranges::sized_range<R const>
						  && std::integral<W> && !std::same_as<W, bool>
						  && (std::same_as<Compare, std::less<>> || std::same_as<Compare, std::greater<>>)) {
				auto count = graph::detail::forest_checked_count(std::ranges::size(edges));
				using Difference = std::ranges::range_difference_t<R const>;
				if (uint64(count) > uint64((std::numeric_limits<Difference>::max)())) {
					graph::detail::forest_sorted(n, edges, comp, gather);
					return;
				}
				atl_assert(graph::detail::forest_valid_endpoints(n, edges));
				auto first = std::ranges::begin(edges);
				auto at = [first](vertex_id id) -> decltype(auto) { return first[std::ranges::range_difference_t<R const>(id)]; };
				using U = std::make_unsigned_t<W>;
				auto key = [&](vertex_id id) {
					U value = static_cast<U>(graph::weight(at(id)));
					if constexpr (std::is_signed_v<W>) value ^= U(U(1) << (sizeof(W) * 8 - 1));
					if constexpr (std::same_as<Compare, std::greater<>>) value = U(~value);
					return value;
				};
				std::vector<vertex_id> ids;
				if (n > 1) {
					if constexpr (Order == mst_order::radix11)
						ids = pair_order<11, U>(count, key, false);
					else if constexpr (Order == mst_order::hybrid) {
						// Experimental cache-simulation crossover; no production dispatch.
						if (count < 256)
							ids = pair_order<8, U>(count, key, true);
						else if (count <= (std::size_t(1) << 19))
							ids = pair_order<11, U>(count, key, false);
						else
							ids = pair_order<8, U>(count, key, false);
					} else
						ids = pair_order<8, U>(count, key, Order == mst_order::comparison);
				}
				gather(ids, at, false);
			} else {
				// Generic weights, comparators and forward ranges keep library ordering.
				graph::detail::forest_sorted(n, edges, comp, gather);
			}
		}
	}

	/** @brief Stable Kruskal with sorted compact endpoints. During the DSU scan only accepted
	 * weights are read from original records. O(m+n) space; same preconditions as kruskal.
	 * Pair-radix sorting peaks at 16/24 bytes per edge for 32/64-bit keys;
	 * endpoint scan payload is 12m + DSU + output bytes (input excluded).
	 */
	template<mst_order Order, typename Sum = void, typename R, typename Compare = std::less<>>
		requires graph::detail::forest_input<R, Sum, Compare>
	graph::kruskal_result<Sum> kruskal_by_sorted_endpoints(graph::vertex_id n, R const &edges, Compare comp = {}) {
		using graph::vertex_id;
		auto info = graph::detail::make_forest_info<Sum>(n);
		std::vector<vertex_id> selected;
		mst_detail::sorted<Order>(n, edges, comp, [&](auto const &ids, auto const &points, [[maybe_unused]] auto const &at) {
			if (ids.empty()) return;
			selected.reserve((std::min)(ids.size(), std::size_t(n - 1)));
			graph::detail::with_forest_dsu(n, [&](auto &sets) {
				for (std::size_t i = 0; i < ids.size(); ++i) {
					if (!sets.unite(points[i].from, points[i].to)) continue;
					selected.push_back(ids[i]);
					if constexpr (!std::same_as<Sum, void>) graph::detail::forest_add(info, graph::weight(at(ids[i])));
					if (--info.components <= 1) break;
				}
			});
		});
		if constexpr (std::same_as<Sum, void>)
			return {info.components, std::move(selected)};
		else
			return {info.components, std::move(info.total), std::move(selected)};
	}

	/** @brief Reconstruction using the same endpoint gather and library merge rules.
	 * O(m+n) space; same preconditions as kruskal_reconstruction_forest.
	 */
	template<mst_order Order, typename R, typename Compare = std::less<>>
		requires graph::detail::forest_input<R, void, Compare>
	auto reconstruction_by_sorted_endpoints(graph::vertex_id n, R const &edges, Compare comp = {}) {
		using graph::vertex_id;
		graph::kruskal_reconstruction_result<graph::detail::list_weight_t<R>> result;
		mst_detail::sorted<Order>(n, edges, comp, [&](auto const &ids, auto const &points, auto const &at) {
			if (ids.empty()) {
				result.roots.reserve(n);
				for (vertex_id v = 0; v < n; ++v) result.roots.push_back(v);
				return;
			}
			result.merges.reserve((std::min)(ids.size(), std::size_t(n - 1)));
			graph::detail::with_forest_dsu(n, [&](auto &sets) {
				std::vector<vertex_id> top(n);
				for (vertex_id v = 0; v < n; ++v) top[v] = v;
				for (std::size_t i = 0; i < ids.size(); ++i) {
					auto a = sets.find(points[i].from), b = sets.find(points[i].to);
					if (a == b) continue;
					auto left = top[a], right = top[b];
					if (left > right) std::swap(left, right);
					atl_assert(uint64(n) + uint64(result.merges.size()) + 1 <= uint64(graph::none));
					auto node = vertex_id(uint64(n) + uint64(result.merges.size()));
					result.merges.push_back({left, right, ids[i], graph::weight(at(ids[i]))});
					top[sets.link_roots(a, b)] = node;
					if (result.merges.size() == std::size_t(n - 1)) break;
				}
				if (result.merges.size() == std::size_t(n - 1)) {
					result.roots.push_back(vertex_id(uint64(n) + uint64(result.merges.size()) - 1));
					return;
				}
				result.roots.reserve(std::size_t(n) - result.merges.size());
				for (vertex_id v = 0; v < n; ++v)
					if (sets.find(v) == v && top[v] < n) result.roots.push_back(top[v]);
				std::ranges::fill(std::span(top).first(result.merges.size()), vertex_id(0));
				for (auto const &merge : result.merges) {
					if (merge.left >= n) top[merge.left - n] = 1;
					if (merge.right >= n) top[merge.right - n] = 1;
				}
				for (std::size_t i = 0; i < result.merges.size(); ++i)
					if (top[i] == 0) result.roots.push_back(vertex_id(uint64(n) + uint64(i)));
			});
		});
		atl_assert(uint64(n) * 2 - uint64(result.roots.size()) <= uint64(graph::none));
		return result;
	}

	/** @brief Separate Prim relaxation and selection. EqualTies reduces keys
	 * independently, then refines only equal keys by normalized endpoints.
	 * Plain arithmetic key arrays and byte visited flags; generic keys use optionals.
	 * Same cost-call, parent, comparator, sum and absence contracts as dense_prim.
	 */
	template<bool EqualTies = false, typename Sum = void, typename F, typename Compare = std::less<>>
		requires graph::detail::dense_forest_cost<F, Sum, Compare>
	graph::dense_prim_result<Sum> dense_prim_by_two_scan(graph::vertex_id n, F &&cost, Compare comp = {}) {
		using graph::vertex_id;
		using W = graph::detail::cost_weight_t<F>;
		constexpr bool compact = std::is_arithmetic_v<W> && !std::same_as<W, bool>;
		using Key = std::conditional_t<compact, W, std::optional<W>>;
		constexpr bool reduce_keys = EqualTies && compact && (std::same_as<Compare, std::less<>> || std::same_as<Compare, std::greater<>>);
		std::vector<Key> keys(n);
		if constexpr (reduce_keys) {
			W inactive;
			if constexpr (std::numeric_limits<W>::has_infinity)
				inactive = std::same_as<Compare, std::less<>> ? std::numeric_limits<W>::infinity() : -std::numeric_limits<W>::infinity();
			else if constexpr (std::same_as<Compare, std::less<>>)
				inactive = (std::numeric_limits<W>::max)();
			else
				inactive = (std::numeric_limits<W>::lowest)();
			std::ranges::fill(keys, inactive);
		}
		std::vector<uint8> used(n);
		std::vector<vertex_id> parent(n, graph::none);
		auto info = graph::detail::make_forest_info<Sum>(0);
		auto weight_at = [&](vertex_id v) -> W const & {
			if constexpr (compact)
				return keys[v];
			else
				return *keys[v];
		};
		auto pair = [&](vertex_id v) { return std::pair{(std::min)(v, parent[v]), (std::max)(v, parent[v])}; };
		vertex_id chosen = 0;
		for (vertex_id step = 0; step < n; ++step) {
			if (parent[chosen] == graph::none)
				++info.components;
			else
				graph::detail::forest_add(info, weight_at(chosen));
			used[chosen] = 1;
			if constexpr (reduce_keys) {
				if constexpr (std::numeric_limits<W>::has_infinity)
					keys[chosen] = std::same_as<Compare, std::less<>> ? std::numeric_limits<W>::infinity() : -std::numeric_limits<W>::infinity();
				else if constexpr (std::same_as<Compare, std::less<>>)
					keys[chosen] = (std::numeric_limits<W>::max)();
				else
					keys[chosen] = (std::numeric_limits<W>::lowest)();
			}
			for (vertex_id v = 0; v < n; ++v) {
				if (used[v]) continue;
				auto lo = (std::min)(chosen, v), hi = (std::max)(chosen, v);
				auto candidate = [&]() -> std::optional<W> {
					using Result = std::remove_cvref_t<std::invoke_result_t<F &, vertex_id, vertex_id>>;
					if constexpr (std::same_as<Result, std::optional<W>>)
						return std::invoke(cost, vertex_id(lo), vertex_id(hi));
					else
						return std::optional<W>(std::in_place, std::invoke(cost, vertex_id(lo), vertex_id(hi)));
				}();
				if (candidate && (parent[v] == graph::none || std::invoke(comp, *candidate, weight_at(v)) || (chosen < parent[v] && !std::invoke(comp, weight_at(v), *candidate)))) {
					if constexpr (compact)
						keys[v] = *candidate;
					else
						keys[v] = std::move(candidate);
					parent[v] = chosen;
				}
			}
			vertex_id next = graph::none, root = graph::none;
			if constexpr (reduce_keys) {
				// Visited/absent keys use a worst-key sentinel. Parent/used tests
				// below distinguish real extrema and infinities from absence.
				W best = keys[chosen];
				std::array<W, 4> minima{best, best, best, best};
				std::size_t v = 0;
				// Fixed lanes make the key-only min-scan amenable to GCC SLP
				// even at -O2, without endpoint loads or a best-index dependency.
				for (; std::size_t(n) - v >= minima.size(); v += minima.size())
					for (std::size_t lane = 0; lane < minima.size(); ++lane)
						minima[lane] = std::invoke(comp, keys[v + lane], minima[lane]) ? keys[v + lane] : minima[lane];
				for (auto value : minima) best = std::invoke(comp, value, best) ? value : best;
				for (; v < n; ++v) best = std::invoke(comp, keys[v], best) ? keys[v] : best;
				for (vertex_id candidate = 0; candidate < n; ++candidate)
					if (!used[candidate] && parent[candidate] != graph::none && keys[candidate] == best && (next == graph::none || pair(candidate) < pair(next))) next = candidate;
				if (next == graph::none)
					for (vertex_id candidate = 0; candidate < n; ++candidate)
						if (!used[candidate]) {
							root = candidate;
							break;
						}
			} else {
				for (vertex_id v = 0; v < n; ++v) {
					if (used[v]) continue;
					if (root == graph::none) root = v;
					if (parent[v] != graph::none && (next == graph::none || std::invoke(comp, weight_at(v), weight_at(next)) || (!std::invoke(comp, weight_at(next), weight_at(v)) && pair(v) < pair(next)))) next = v;
				}
			}
			chosen = next == graph::none ? root : next;
		}
		if constexpr (std::same_as<Sum, void>)
			return {info.components, std::move(parent)};
		else
			return {info.components, std::move(info.total), std::move(parent)};
	}

	// Lean array Prim for arithmetic weights under std::less<> / std::greater<> and plain (non-optional) costs:
	// sentinel keys, branch-light relaxation, tie rule evaluated only on equal keys.
	template<typename Sum = void, typename F, typename Compare = std::less<>>
	graph::dense_prim_result<Sum> dense_prim_by_lean(graph::vertex_id n, F &&cost, Compare comp = {}) {
		using graph::vertex_id;
		using W = std::remove_cvref_t<std::invoke_result_t<F &, vertex_id, vertex_id>>;
		static_assert(std::is_arithmetic_v<W> && (std::same_as<Compare, std::less<>> || std::same_as<Compare, std::greater<>>));
		constexpr W worst = std::same_as<Compare, std::less<>> ? (std::numeric_limits<W>::max)() : (std::numeric_limits<W>::lowest)();
		std::vector<W> key(n, worst);
		std::vector<vertex_id> parent(n, graph::none);
		std::vector<uint8> used(n);
		auto info = graph::detail::make_forest_info<Sum>(0);
		auto pair = [&](vertex_id v) { return std::pair{(std::min)(v, parent[v]), (std::max)(v, parent[v])}; };
		vertex_id chosen = 0;
		for (vertex_id step = 0; step < n; ++step) {
			if (parent[chosen] == graph::none)
				++info.components;
			else
				graph::detail::forest_add(info, key[chosen]);
			used[chosen] = 1;
			for (vertex_id v = 0; v < n; ++v) {
				if (used[v]) continue;
				W c = std::invoke(cost, (std::min)(chosen, v), (std::max)(chosen, v));
				// parent == none means absent; none compares greater than any chosen vertex.
				if (comp(c, key[v]) || (c == key[v] && chosen < parent[v])) {
					key[v] = c;
					parent[v] = chosen;
				}
			}
			vertex_id next = graph::none;
			W best = worst;
			for (vertex_id v = 0; v < n; ++v) {
				if (used[v]) continue;
				if (comp(key[v], best)) {
					best = key[v];
					next = v;
				} else if (key[v] == best && parent[v] != graph::none && (next == graph::none || pair(v) < pair(next)))
					next = v;
			}
			if (next == graph::none)
				for (vertex_id v = 0; v < n; ++v)
					if (!used[v]) {
						next = v;
						break;
					}
			if (next == graph::none) break;
			chosen = next;
		}
		if constexpr (std::same_as<Sum, void>)
			return {info.components, std::move(parent)};
		else
			return {info.components, std::move(info.total), std::move(parent)};
	}
}
