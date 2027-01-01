#pragma once
#include <atl/graph/minimum_arborescence.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace atl::experimental {
	namespace detail {
		/** @brief Rank-leftist heap with lazy addition; iterative meld uses a logarithmic right spine. */
		template<graph::detail::arborescence_key Key>
		class arborescence_leftist_heap {
			struct node {
				graph::detail::arborescence_entry<Key> entry{};
				Key lazy{};
				graph::vertex_id left = 0, right = 0, rank = 0;
			};

			std::vector<node> nodes_{1};
			std::vector<graph::vertex_id> roots_;

			constexpr void apply(graph::vertex_id x, Key shift) {
				if (x == 0) return;
				nodes_[x].entry.key = graph::detail::arborescence_add(nodes_[x].entry.key, shift);
				nodes_[x].lazy = graph::detail::arborescence_add(nodes_[x].lazy, shift);
			}

			constexpr void push_down(graph::vertex_id x) {
				auto &value = nodes_[x];
				apply(value.left, value.lazy);
				apply(value.right, value.lazy);
				value.lazy = Key{};
			}

			constexpr graph::vertex_id meld_roots(graph::vertex_id a, graph::vertex_id b) {
				// Each right spine has at most 31 nodes in the supported domain.
				graph::vertex_id path[64]{};
				std::size_t length = 0;
				while (a != 0 && b != 0) {
					if (nodes_[b].entry.key < nodes_[a].entry.key) std::swap(a, b);
					push_down(a);
					path[length++] = a;
					a = nodes_[a].right;
				}
				graph::vertex_id merged = a != 0 ? a : b;
				while (length != 0) {
					graph::vertex_id const x = path[--length];
					auto &value = nodes_[x];
					value.right = merged;
					if (nodes_[value.left].rank < nodes_[value.right].rank) std::swap(value.left, value.right);
					value.rank = nodes_[value.right].rank + 1;
					merged = x;
				}
				return merged;
			}

		public:
			constexpr explicit arborescence_leftist_heap(graph::vertex_id n) : roots_(n) {}

			constexpr void reserve(std::size_t count) { nodes_.reserve(count + 1); }

			constexpr graph::vertex_id add_heap() {
				roots_.push_back(0);
				return graph::vertex_id(roots_.size() - 1);
			}

			[[nodiscard]] constexpr bool empty(graph::vertex_id heap) const { return roots_[heap] == 0; }

			constexpr void push(graph::vertex_id heap, graph::detail::arborescence_entry<Key> entry) {
				atl_assert(nodes_.size() < (uint32(1) << 31));
				nodes_.push_back({entry, Key{}, 0, 0, 1});
				roots_[heap] = meld_roots(roots_[heap], graph::vertex_id(nodes_.size() - 1));
			}

			constexpr graph::detail::arborescence_entry<Key> pop(graph::vertex_id heap) {
				graph::vertex_id const x = roots_[heap];
				push_down(x);
				roots_[heap] = meld_roots(nodes_[x].left, nodes_[x].right);
				return nodes_[x].entry;
			}

			constexpr void meld(graph::vertex_id into, graph::vertex_id from) {
				roots_[into] = meld_roots(roots_[into], roots_[from]);
				roots_[from] = 0;
			}

			constexpr void add_to_all(graph::vertex_id heap, Key shift) { apply(roots_[heap], shift); }
		};
	}

	/** @brief Tarjan contraction with a rank-leftist heap instead of the library pairing heap. */
	template<typename Sum = void, typename R>
		requires graph::detail::arborescence_input<R, Sum>
	[[nodiscard]] constexpr graph::minimum_arborescence_result<Sum> minimum_arborescence_by_leftist_heap(graph::vertex_id n, R const &edges, graph::vertex_id root) {
		using Heap = detail::arborescence_leftist_heap<graph::detail::arborescence_key_t<graph::detail::list_weight_t<R>>>;
		std::vector<graph::vertex_id> out;
		auto info = graph::detail::arborescence_tarjan<Sum, R, Heap>(n, edges, root, out);
		return graph::detail::arborescence_own(std::move(info), std::move(out));
	}

	/**
	 * @brief Chu-Liu/Edmonds: rescan all edges per contraction round, O(nm+n) time.
	 * Iterative expansion stores O(nm+n) history; intended as a small-input oracle.
	 * Same input/result contracts as minimum_arborescence.
	 */
	template<typename Sum = void, typename R>
		requires graph::detail::arborescence_input<R, Sum>
	[[nodiscard]] constexpr graph::minimum_arborescence_result<Sum> minimum_arborescence_by_chu_liu_edmonds(graph::vertex_id n, R const &edges, graph::vertex_id root) {
		using Key = graph::detail::arborescence_key_t<graph::detail::list_weight_t<R>>;
		auto const records = graph::detail::arborescence_materialize<Sum>(n, edges, root);

		struct edge_record {
			graph::vertex_id from, to, original, previous;
			Key key;
		};

		struct round_record {
			std::vector<edge_record> edges;
			std::vector<graph::vertex_id> selected;
		};

		std::vector<round_record> history;
		std::vector<edge_record> current;
		current.reserve(records.size());
		for (graph::vertex_id i = 0; i < records.size(); ++i) {
			auto const &e = records[i];
			if (e.from != e.to && e.to != root) current.push_back({e.from, e.to, i, graph::none, Key(e.weight)});
		}
		graph::vertex_id count = n, current_root = root;
		std::vector<graph::vertex_id> selected;
		for (;;) {
			selected.assign(count, graph::none);
			for (graph::vertex_id i = 0; i < current.size(); ++i) {
				auto const &e = current[i];
				if (e.from == e.to || e.to == current_root) continue;
				if (selected[e.to] == graph::none || e.key < current[selected[e.to]].key) selected[e.to] = i;
			}
			for (graph::vertex_id v = 0; v < count; ++v)
				if (v != current_root && selected[v] == graph::none) return graph::detail::arborescence_own(graph::arborescence_info<Sum>{}, std::vector<graph::vertex_id>{});
			std::vector<graph::vertex_id> component(count, graph::none), seen(count, graph::none);
			graph::vertex_id cycles = 0;
			for (graph::vertex_id start = 0; start < count; ++start) {
				graph::vertex_id v = start;
				while (v != current_root && component[v] == graph::none && seen[v] == graph::none) {
					seen[v] = start;
					v = current[selected[v]].from;
				}
				if (v == current_root || component[v] != graph::none || seen[v] != start) continue;
				graph::vertex_id u = v;
				do {
					component[u] = cycles;
					u = current[selected[u]].from;
				} while (u != v);
				++cycles;
			}
			if (cycles == 0) break;
			for (graph::vertex_id v = 0; v < count; ++v)
				if (component[v] == graph::none) component[v] = cycles++;
			std::vector<edge_record> next;
			next.reserve(current.size());
			for (graph::vertex_id i = 0; i < current.size(); ++i) {
				auto const &e = current[i];
				if (component[e.from] == component[e.to] || e.to == current_root) continue;
				next.push_back({component[e.from], component[e.to], e.original, i, graph::detail::arborescence_subtract(e.key, current[selected[e.to]].key)});
			}
			current_root = component[current_root];
			count = cycles;
			history.push_back({std::move(current), std::move(selected)});
			current = std::move(next);
		}
		while (!history.empty()) {
			auto previous = std::move(history.back());
			history.pop_back();
			for (auto id : selected)
				if (id != graph::none) {
					graph::vertex_id const old = current[id].previous;
					previous.selected[previous.edges[old].to] = old;
				}
			current = std::move(previous.edges);
			selected = std::move(previous.selected);
		}
		std::vector<graph::vertex_id> out(n, graph::none);
		for (graph::vertex_id v = 0; v < n; ++v)
			if (v != root) out[v] = current[selected[v]].original;
		auto info = graph::detail::arborescence_finish<Sum>(records, root, out);
		return graph::detail::arborescence_own(std::move(info), std::move(out));
	}
}
