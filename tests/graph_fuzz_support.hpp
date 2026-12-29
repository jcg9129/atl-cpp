#pragma once

#include <atl/graph/max_flow.hpp>
#include <atl/types/int128.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::graph_fuzz {
	namespace g = atl::graph;
	using I = atl::int64;
	using W = atl::int128;
	using V = g::vertex_id;
	using Edge = g::flow_arc<I, I>;
	using Bounded = g::bounded_flow_arc<I, I>;

	/** @brief Small replayable multigraphs; zero capacities, loops and parallel copies are intentional. */
	inline std::vector<Edge> random_edges(std::mt19937_64 &random, std::size_t n, std::size_t m, I capacity = 3) {
		std::vector<Edge> edges;
		for (std::size_t i = 0; i < m && n != 0; ++i)
			edges.push_back({V(random() % n), V(random() % n), I(random() % std::uint64_t(capacity + 1)), I(random() % 9) - 4});
		return edges;
	}

	template<typename E>
	W lower(E const &edge) {
		if constexpr (requires { edge.lower; })
			return W(edge.lower);
		else
			return 0;
	}

	/** @brief Independent matrix Edmonds-Karp; widened arithmetic also covers unsigned capacities. */
	template<typename E>
	W edmonds_karp(std::size_t n, std::vector<E> const &edges, V source, V sink) {
		std::vector<std::vector<W>> residual(n, std::vector<W>(n, 0));
		for (auto const &edge : edges)
			if (edge.from != edge.to) residual[edge.from][edge.to] += W(edge.capacity);
		W value = 0;
		for (;;) {
			std::vector<std::size_t> parent(n, n), queue{source};
			parent[source] = source;
			for (std::size_t head = 0; head < queue.size(); ++head)
				for (std::size_t v = 0; v < n; ++v)
					if (parent[v] == n && residual[queue[head]][v] > 0) {
						parent[v] = queue[head];
						queue.push_back(v);
					}
			if (parent[sink] == n) return value;
			W delta = residual[parent[sink]][sink];
			for (std::size_t v = sink; v != source; v = parent[v]) delta = (std::min)(delta, residual[parent[v]][v]);
			for (std::size_t v = sink; v != source; v = parent[v]) {
				residual[parent[v]][v] -= delta;
				residual[v][parent[v]] += delta;
			}
			value += delta;
		}
	}

	/** @brief Enumerate every source-containing, sink-excluding subset, independently of residual reachability. */
	template<typename E>
	W minimum_cut(std::size_t n, std::vector<E> const &edges, V source, V sink) {
		REQUIRE(n <= 6);
		std::optional<W> best;
		for (unsigned mask = 0; mask < (1u << n); ++mask) {
			if (!(mask & (1u << source)) || (mask & (1u << sink))) continue;
			W cost = 0;
			for (auto const &edge : edges)
				if ((mask & (1u << edge.from)) && !(mask & (1u << edge.to))) cost += W(edge.capacity);
			if (!best || cost < *best) best = cost;
		}
		return *best;
	}

	/** @brief Capacity and conservation certificate with arithmetic wider than the solver's. */
	template<typename E, typename F>
	std::vector<W> divergence(std::size_t n, std::vector<E> const &edges, std::vector<F> const &flow) {
		REQUIRE(flow.size() == edges.size());
		std::vector<W> balance(n, 0);
		for (std::size_t i = 0; i < edges.size(); ++i) {
			CAPTURE(i);
			REQUIRE(W(flow[i]) >= lower(edges[i]));
			REQUIRE(W(flow[i]) <= W(edges[i].capacity));
			balance[edges[i].from] += W(flow[i]);
			balance[edges[i].to] -= W(flow[i]);
		}
		return balance;
	}

	inline std::vector<W> terminal_balance(std::size_t n, V source, V sink, W value) {
		std::vector<W> result(n, 0);
		result[source] = value;
		result[sink] = -value;
		return result;
	}

	/** @brief Exhaust all integral edge flows; callers keep the product of capacity widths small. */
	template<typename E, typename Visit>
	void enumerate_flows(std::size_t n, std::vector<E> const &edges, Visit visit) {
		std::vector<I> balance(n, 0);
		auto recurse = [&](auto &&self, std::size_t at, I cost) -> void {
			if (at == edges.size()) {
				visit(balance, cost);
				return;
			}
			auto const &edge = edges[at];
			for (I f = I(lower(edge)); f <= I(edge.capacity); ++f) {
				balance[edge.from] += f;
				balance[edge.to] -= f;
				I price = 0;
				if constexpr (requires { edge.cost; }) price = f * I(edge.cost);
				self(self, at + 1, cost + price);
				balance[edge.from] -= f;
				balance[edge.to] += f;
			}
		};
		recurse(recurse, 0, 0);
	}

	struct Extrema {
		std::optional<I> minimum, maximum;
	};

	template<typename E>
	Extrema brute_extrema(std::size_t n, std::vector<E> const &edges, V source, V sink) {
		Extrema result;
		enumerate_flows(n, edges, [&](auto const &balance, I) {
			for (std::size_t v = 0; v < n; ++v)
				if (v != source && v != sink && balance[v] != 0) return;
			I const value = balance[source];
			if (!result.minimum || value < *result.minimum) result.minimum = value;
			if (!result.maximum || value > *result.maximum) result.maximum = value;
		});
		return result;
	}

	struct Optimum {
		I value = 0, cost = 0;
	};

	template<typename E>
	Optimum brute_cost_max(std::size_t n, std::vector<E> const &edges, V source, V sink, I limit) {
		std::optional<Optimum> best;
		enumerate_flows(n, edges, [&](auto const &balance, I cost) {
			I const value = balance[source];
			if (value < 0 || value > limit) return;
			for (std::size_t v = 0; v < n; ++v)
				if (v != source && v != sink && balance[v] != 0) return;
			if (!best || value > best->value || (value == best->value && cost < best->cost)) best = Optimum{value, cost};
		});
		return *best;
	}

	template<typename E>
	std::optional<I> brute_feasible_cost(std::size_t n, std::vector<E> const &edges, std::vector<I> const &supply) {
		std::optional<I> best;
		enumerate_flows(n, edges, [&](auto const &balance, I cost) {
			if (balance == supply && (!best || cost < *best)) best = cost;
		});
		return best;
	}

	/** @brief Bellman-Ford SSP, used only when the input has no negative cycle. */
	inline Optimum bellman_ford_ssp(std::size_t n, std::vector<Edge> const &edges, V source, V sink, I limit) {
		struct Arc {
			V from, to;
			I capacity, cost;
		};

		std::vector<Arc> residual;
		for (auto const &edge : edges) {
			residual.push_back({edge.from, edge.to, edge.capacity, edge.cost});
			residual.push_back({edge.to, edge.from, 0, -edge.cost});
		}
		Optimum result;
		while (result.value < limit) {
			I const infinity = (std::numeric_limits<I>::max)() / 4;
			std::vector<I> distance(n, infinity);
			std::vector<std::size_t> parent(n, residual.size());
			distance[source] = 0;
			for (std::size_t pass = 1; pass < n; ++pass) {
				bool changed = false;
				for (std::size_t i = 0; i < residual.size(); ++i) {
					auto const &arc = residual[i];
					if (arc.capacity > 0 && distance[arc.from] != infinity && distance[arc.to] > distance[arc.from] + arc.cost) {
						distance[arc.to] = distance[arc.from] + arc.cost;
						parent[arc.to] = i;
						changed = true;
					}
				}
				if (!changed) break;
			}
			if (distance[sink] == infinity) break;
			I delta = limit - result.value;
			for (V v = sink; v != source; v = residual[parent[v]].from) delta = (std::min)(delta, residual[parent[v]].capacity);
			for (V v = sink; v != source; v = residual[parent[v]].from) {
				auto const i = parent[v];
				residual[i].capacity -= delta;
				residual[i ^ 1].capacity += delta;
			}
			result.value += delta;
			result.cost += delta * distance[sink];
		}
		return result;
	}

	/** @brief Brute injections in either matrix orientation (at most eight vertices per side). */
	template<typename C>
	W brute_assignment(std::vector<std::vector<C>> const &costs) {
		std::size_t const rows = costs.size(), cols = rows ? costs[0].size() : 0;
		std::size_t const small = (std::min)(rows, cols), large = (std::max)(rows, cols);
		std::vector<bool> used(large, false);
		std::optional<W> best;
		auto recurse = [&](auto &&self, std::size_t at, W cost) -> void {
			if (at == small) {
				if (!best || cost < *best) best = cost;
				return;
			}
			for (std::size_t v = 0; v < large; ++v)
				if (!used[v]) {
					used[v] = true;
					self(self, at + 1, cost + W(rows <= cols ? costs[at][v] : costs[v][at]));
					used[v] = false;
				}
		};
		recurse(recurse, 0, 0);
		return *best;
	}

	/** @brief Textbook DFS augmenting paths, independent of the library's matching engines. */
	inline std::size_t dfs_matching(std::size_t left, std::size_t right, std::vector<g::arc<>> const &edges) {
		std::vector<std::vector<V>> adjacent(left);
		for (auto const &edge : edges) adjacent[edge.from].push_back(edge.to);
		std::vector<std::size_t> paired(right, left);
		std::size_t count = 0;
		for (std::size_t u = 0; u < left; ++u) {
			std::vector<bool> seen(right, false);
			auto augment = [&](auto &&self, std::size_t v) -> bool {
				for (V w : adjacent[v])
					if (!seen[w]) {
						seen[w] = true;
						if (paired[w] == left || self(self, paired[w])) {
							paired[w] = v;
							return true;
						}
					}
				return false;
			};
			if (augment(augment, u)) ++count;
		}
		return count;
	}

	/** @brief Enumerate maximum matchings by distinct input edge ids, including parallel copies. */
	struct MatchingEnumeration {
		std::size_t size = 0, count = 0;
		std::vector<std::size_t> occurrences;
	};

	inline MatchingEnumeration enumerate_matchings(std::size_t left, std::size_t right, std::vector<g::arc<>> const &edges) {
		MatchingEnumeration result{0, 0, std::vector<std::size_t>(edges.size(), 0)};
		std::vector<bool> used(right, false);
		std::vector<std::size_t> selected;
		auto recurse = [&](auto &&self, std::size_t u) -> void {
			if (u == left) {
				if (selected.size() > result.size) {
					result.size = selected.size();
					result.count = 0;
					std::ranges::fill(result.occurrences, 0);
				}
				if (selected.size() == result.size) {
					++result.count;
					for (auto i : selected) ++result.occurrences[i];
				}
				return;
			}
			self(self, u + 1);
			for (std::size_t i = 0; i < edges.size(); ++i)
				if (edges[i].from == u && !used[edges[i].to]) {
					used[edges[i].to] = true;
					selected.push_back(i);
					self(self, u + 1);
					selected.pop_back();
					used[edges[i].to] = false;
				}
		};
		recurse(recurse, 0);
		return result;
	}

	/** @brief Sweep a returning API, retry on the same inputs and replace a previously owned output. */
	template<typename Call, typename Check>
	void allocation_retry(Call call, Check check) {
		auto const allocations = fuzz::allocation_sweep(
			[&] { return call(); },
			[&](auto &output) { output = call(); },
			[&](auto &output, bool) { check(output); output = call(); check(output); });
		REQUIRE(allocations > 0);
	}

	/** @brief Deliberately input-only range for compile-time API-boundary checks. */
	template<typename E>
	struct InputOnly {
		struct iterator {
			using value_type = E;
			using difference_type = std::ptrdiff_t;
			using iterator_concept = std::input_iterator_tag;
			E const *pointer = nullptr;

			E const &operator*() const { return *pointer; }

			iterator &operator++() {
				++pointer;
				return *this;
			}

			void operator++(int) { ++*this; }

			bool operator==(iterator const &) const = default;
		};

		std::span<E const> values;

		iterator begin() const { return {values.data()}; }

		iterator end() const { return {values.data() + values.size()}; }
	};
}
