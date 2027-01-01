#pragma once
#include <atl/ds/dsu.hpp>
#include <atl/ds/meldable_heap_forest.hpp>
#include <atl/graph/detail/spanning_forest.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/detail/checked_arithmetic.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph {
	/** @brief Feasibility and opt-in total of a fixed-root minimum arborescence. */
	template<typename Sum = void>
	struct arborescence_info {
		bool is_feasible;
		Sum total{};
	};

	/** @brief Feasibility without weight accumulation. */
	template<>
	struct arborescence_info<void> {
		bool is_feasible;
	};

	/** @brief Original incoming edge IDs by vertex; the root has `none`. */
	template<typename Sum = void>
	struct minimum_arborescence_result {
		bool is_feasible;
		Sum total{};
		std::vector<vertex_id> parent_edge;
	};

	/** @brief Incoming edge IDs without weight accumulation. */
	template<>
	struct minimum_arborescence_result<void> {
		bool is_feasible;
		std::vector<vertex_id> parent_edge;
	};

	namespace detail {
		template<typename R, typename Sum>
		concept arborescence_input = weighted_edge_list<R> && std::is_arithmetic_v<list_weight_t<R>>
								  && forest_accumulator_v<Sum, list_weight_t<R>>;

		// Unsigned weights need signed reduced costs. Widen narrow integers too,
		// so neither integral promotion nor a small lazy tag truncates a shift.
		// Floating weights use the next wider floating type where one exists
		// (float -> double, double -> long double when it has more digits), so
		// reduced costs and composed shifts round less often; see the docs.
		template<typename W>
		using arborescence_float_key_t =
			std::conditional_t<(std::numeric_limits<W>::digits < std::numeric_limits<double>::digits), double,
							   std::conditional_t<(std::numeric_limits<W>::digits < std::numeric_limits<long double>::digits), long double, W>>;

		template<typename W>
		using arborescence_key_t = std::conditional_t<std::is_integral_v<W>,
													  std::conditional_t<(sizeof(W) < sizeof(int64)), int64,
																		 std::conditional_t<std::is_unsigned_v<W>, int128, W>>,
													  arborescence_float_key_t<W>>;

		template<typename Key>
		concept arborescence_key = std::numeric_limits<Key>::is_specialized && std::numeric_limits<Key>::is_signed;

		template<arborescence_key Key>
		[[nodiscard]] constexpr Key arborescence_add(Key a, Key b) {
			if constexpr (atl::integral<Key>) {
				Key checked{};
				atl_assert(!atl::detail::add_overflows(a, b, checked));
			}
			Key const result = Key(a + b);
			atl_assert(result - result == 0);
			return result;
		}

		template<arborescence_key Key>
		[[nodiscard]] constexpr Key arborescence_subtract(Key a, Key b) {
			if constexpr (atl::integral<Key>) {
				Key checked{};
				atl_assert(!atl::detail::sub_overflows(a, b, checked));
			}
			Key const result = Key(a - b);
			atl_assert(result - result == 0);
			return result;
		}

		template<arborescence_key Key>
		struct arborescence_entry {
			Key key;
			vertex_id id;
		};

		template<arborescence_key Key>
		struct arborescence_compare {
			constexpr bool operator()(arborescence_entry<Key> const &a, arborescence_entry<Key> const &b) const { return a.key > b.key; }
		};

		template<arborescence_key Key>
		struct arborescence_mapping {
			constexpr arborescence_entry<Key> operator()(Key shift, arborescence_entry<Key> value) const {
				value.key = arborescence_add(value.key, shift);
				return value;
			}
		};

		template<arborescence_key Key>
		struct arborescence_compose {
			constexpr Key operator()(Key newer, Key older) const { return arborescence_add(newer, older); }
		};

		template<arborescence_key Key>
		using arborescence_pairing_heap = atl::meldable_heap_forest<arborescence_entry<Key>, arborescence_compare<Key>, Key, arborescence_mapping<Key>, arborescence_compose<Key>>;

		template<typename Heap, typename Key>
		concept arborescence_heap = arborescence_key<Key> && requires(Heap &heap, vertex_id v, arborescence_entry<Key> entry, Key shift) {
			Heap(v);
			heap.reserve(std::size_t{});
			heap.push(v, entry);
			{ heap.pop(v) } -> std::same_as<arborescence_entry<Key>>;
			{ heap.empty(v) } -> std::convertible_to<bool>;
			heap.meld(v, v);
			heap.add_to_all(v, shift);
			{ heap.add_heap() } -> std::same_as<vertex_id>;
		};

		template<typename Sum, typename R>
			requires arborescence_input<R, Sum>
		[[nodiscard]] constexpr auto arborescence_materialize(vertex_id n, R const &edges, vertex_id root) {
			atl_assert(n < (uint32(1) << 31));
			atl_assert(root < n);
			std::vector<arc<list_weight_t<R>>> records;
			if constexpr (std::ranges::sized_range<R const>) {
				atl_assert(std::ranges::size(edges) < (uint32(1) << 31));
				records.reserve(std::size_t(std::ranges::size(edges)));
			}
			auto const last = std::ranges::end(edges);
			for (auto it = std::ranges::begin(edges); it != last; ++it) {
				auto const &e = *it;
				atl_assert(records.size() < (uint32(1) << 31) - 1);
				auto const from = graph::source(e), to = graph::target(e);
				auto const w = graph::weight(e);
				atl_assert(from < n && to < n);
				atl_assert(w - w == 0); // finite, including on constexpr MSVC
				records.push_back({from, to, w});
			}
			return records;
		}

		template<typename Sum, typename R>
			requires arborescence_input<R, Sum>
		[[nodiscard]] constexpr arborescence_info<Sum> arborescence_finish(R const &records, vertex_id root, std::vector<vertex_id> const &out) {
			arborescence_info<Sum> info{};
			info.is_feasible = !out.empty();
			if constexpr (!std::same_as<Sum, void>) {
				for (vertex_id v = 0; v < out.size(); ++v)
					if (v != root) info.total += static_cast<Sum>(graph::weight(records[out[v]]));
			}
			return info;
		}

		template<typename Sum, typename R, typename Heap>
			requires arborescence_input<R, Sum> && arborescence_heap<Heap, arborescence_key_t<list_weight_t<R>>>
		constexpr arborescence_info<Sum> arborescence_tarjan(vertex_id n, R const &edges, vertex_id root, std::vector<vertex_id> &out) {
			using Key = arborescence_key_t<list_weight_t<R>>;
			out.clear();
			auto const records = arborescence_materialize<Sum>(n, edges, root);
			if (n == 1) {
				out.assign(1, none);
				return arborescence_finish<Sum>(records, root, out);
			}
			if (records.size() < n - 1) return {};
			Heap heaps(n);
			heaps.reserve(records.size());
			{
				// Keep one cheapest parallel edge per ordered pair in linear time.
				// This bounds heap size by n^2, giving log n even for multigraphs.
				std::vector<vertex_id> head(n, none), next(records.size(), none), best(n, none), touched;
				touched.reserve(n);
				for (vertex_id i = 0; i < records.size(); ++i) {
					auto const &e = records[i];
					if (e.from == e.to || e.to == root) continue;
					next[i] = head[e.from];
					head[e.from] = i;
				}
				for (vertex_id from = 0; from < n; ++from) {
					touched.clear();
					for (vertex_id i = head[from]; i != none; i = next[i]) {
						auto const &e = records[i];
						if (best[e.to] == none) touched.push_back(e.to);
						if (best[e.to] == none || e.weight < records[best[e.to]].weight) best[e.to] = i;
					}
					for (auto to : touched) {
						vertex_id const id = best[to];
						heaps.push(to, {Key(records[id].weight), id});
						best[to] = none;
					}
				}
			}
			// DSU uses union by size; `active` maps its representative to a node
			// in the immutable contraction forest. No walk climbs that forest.
			atl::dsu sets(n);
			std::vector<vertex_id> active(n);

			struct contraction {
				vertex_id selected = none, child = none, sibling = none, mark = none;
				vertex_id representative = none, begin = 0, end = 0;
			};

			std::vector<contraction> nodes(n);
			nodes.reserve(std::size_t(n) * 2 - 1);
			for (vertex_id v = 0; v < n; ++v) {
				active[v] = v;
				nodes[v].representative = v;
			}
			auto current = [&](vertex_id v) { return active[sets.find(v)]; };
			nodes[root].mark = root;
			for (vertex_id start = 0; start < n; ++start) {
				vertex_id u = current(start);
				while (nodes[u].mark == none) {
					nodes[u].mark = start;
					arborescence_entry<Key> entry{};
					for (;;) {
						if (heaps.empty(u)) return {}; // unreachable contracted set
						entry = heaps.pop(u);
						if (current(records[entry.id].from) != u) break;
					}
					nodes[u].selected = entry.id;
					if (!heaps.empty(u)) heaps.add_to_all(u, arborescence_subtract(Key{}, entry.key));
					u = current(records[entry.id].from);
					if (nodes[u].mark != start) continue;
					// Contract exactly the cycle, retaining every child's selected
					// edge and its independently reduced heap (also for nested cycles).
					vertex_id const cycle = heaps.add_heap();
					atl_assert(cycle == nodes.size());
					nodes.emplace_back();
					vertex_id v = u;
					do {
						vertex_id const next = current(records[nodes[v].selected].from);
						nodes[v].sibling = nodes[cycle].child;
						nodes[cycle].child = v;
						heaps.meld(cycle, v);
						v = next;
					} while (v != u);
					vertex_id const representative = nodes[u].representative;
					for (v = nodes[cycle].child; v != none; v = nodes[v].sibling)
						sets.unite(representative, nodes[v].representative);
					nodes[cycle].representative = representative;
					active[sets.find(representative)] = cycle;
					u = cycle;
				}
			}
			// Assign contiguous leaf intervals with an iterative DFS. Expansion
			// then scans each child once to locate the replaced cycle edge.
			std::vector<vertex_id> order;
			order.reserve(nodes.size());
			std::vector<vertex_id> stack;
			stack.reserve(nodes.size());
			vertex_id position = 0;
			for (vertex_id v = 0; v < nodes.size(); ++v) {
				if (current(nodes[v].representative) != v) continue;
				stack.push_back(v);
				while (!stack.empty()) {
					vertex_id const x = stack.back();
					stack.pop_back();
					order.push_back(x);
					nodes[x].begin = position;
					if (x < n) nodes[x].end = ++position;
					for (vertex_id child = nodes[x].child; child != none; child = nodes[child].sibling) stack.push_back(child);
				}
			}
			for (auto it = order.rbegin(); it != order.rend(); ++it) {
				auto &node = nodes[*it];
				for (vertex_id child = node.child; child != none; child = nodes[child].sibling)
					node.end = (std::max)(node.end, nodes[child].end);
			}
			for (auto x : order) {
				if (x < n) continue;
				vertex_id const entering = nodes[x].selected;
				atl_assert(entering != none);
				vertex_id const target_position = nodes[records[entering].to].begin;
				for (vertex_id child = nodes[x].child; child != none; child = nodes[child].sibling)
					if (nodes[child].begin <= target_position && target_position < nodes[child].end) nodes[child].selected = entering;
			}
			out.resize(n, none);
			for (vertex_id v = 0; v < n; ++v) out[v] = nodes[v].selected;
			return arborescence_finish<Sum>(records, root, out);
		}

		template<typename Sum>
			requires(std::same_as<Sum, void> || std::movable<Sum>)
		[[nodiscard]] constexpr minimum_arborescence_result<Sum> arborescence_own(arborescence_info<Sum> info, std::vector<vertex_id> out) {
			if constexpr (std::same_as<Sum, void>)
				return {info.is_feasible, std::move(out)};
			else
				return {info.is_feasible, std::move(info.total), std::move(out)};
		}
	}
}
