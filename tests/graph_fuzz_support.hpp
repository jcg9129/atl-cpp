#pragma once

#include <atl/graph/max_flow.hpp>
#include <atl/graph/partition.hpp>
#include <atl/types/int128.hpp>
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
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

	using Rows = std::vector<std::vector<V>>;

	/** @brief Small trees with shuffled labels and adjacency order, including uniform Prüfer trees. */
	inline Rows shaped_tree(std::mt19937_64 &random, std::uint64_t step, std::size_t maximum = 12) {
		auto const shape = step % 9;
		std::size_t const n = shape == 0 ? 1 : shape == 1 ? 2
														  : 3 + std::size_t(random() % (maximum - 2));
		Rows rows(n);
		std::vector<V> labels(n);
		std::iota(labels.begin(), labels.end(), V(0));
		std::ranges::shuffle(labels, random);
		auto link = [&](V u, V v) {
			rows[labels[u]].push_back(labels[v]);
			rows[labels[v]].push_back(labels[u]);
		};
		if (shape == 7) {
			std::vector<V> code(n - 2), degree(n, 1);
			for (auto &v : code) {
				v = V(random() % n);
				++degree[v];
			}
			for (auto v : code) {
				V leaf = 0;
				while (degree[leaf] != 1) ++leaf;
				link(leaf, v);
				--degree[leaf];
				--degree[v];
			}
			V a = 0, b = 0;
			while (degree[a] != 1) ++a;
			b = a + 1;
			while (degree[b] != 1) ++b;
			link(a, b);
		} else {
			for (V v = 1; v < n; ++v) {
				V p = V(random() % v);
				if (shape == 2 || shape == 3) p = v - 1;
				if (shape == 4) p = 0;
				if (shape == 5) p = v % 2 ? v - 1 : v - 2;
				if (shape == 6) p = (v - 1) / 2;
				link(p, v);
			}
		}
		for (auto &row : rows) std::ranges::shuffle(row, random);
		return rows;
	}

	/** @brief Delete symmetric edges to exercise disconnected forests without a second generator. */
	inline Rows tree_forest(Rows rows, std::mt19937_64 &random) {
		for (V u = 0; u < rows.size(); ++u)
			for (auto v : std::vector<V>(rows[u]))
				if (u < v && random() % 3 == 0) {
					std::erase(rows[u], v);
					std::erase(rows[v], u);
				}
		return rows;
	}

	/** @brief Plain BFS parent/depth arrays; every reference query walks parents, with no library traversal. */
	struct tree_model {
		std::vector<V> parent, depth, root;

		explicit tree_model(Rows const &rows, V first = g::none)
			: parent(rows.size(), g::none), depth(rows.size(), 0), root(rows.size(), g::none) {
			auto grow = [&](V s) {
				std::vector<V> queue{s};
				root[s] = s;
				for (std::size_t i = 0; i < queue.size(); ++i)
					for (auto v : rows[queue[i]])
						if (root[v] == g::none) {
							parent[v] = queue[i];
							depth[v] = depth[queue[i]] + 1;
							root[v] = s;
							queue.push_back(v);
						}
			};
			if (first != g::none) grow(first);
			for (V v = 0; v < rows.size(); ++v)
				if (root[v] == g::none) grow(v);
		}

		V ancestor(V v, V k) const {
			while (k != 0 && v != g::none) {
				v = parent[v];
				--k;
			}
			return v;
		}

		V common(V u, V v) const {
			if (root[u] != root[v]) return g::none;
			while (depth[u] > depth[v]) u = parent[u];
			while (depth[v] > depth[u]) v = parent[v];
			while (u != v) {
				u = parent[u];
				v = parent[v];
			}
			return u;
		}

		std::vector<V> path(V u, V v) const {
			V const top = common(u, v);
			if (top == g::none) return {};
			std::vector<V> result, tail;
			for (; u != top; u = parent[u]) result.push_back(u);
			result.push_back(top);
			for (; v != top; v = parent[v]) tail.push_back(v);
			result.insert(result.end(), tail.rbegin(), tail.rend());
			return result;
		}
	};

	/** @brief Components of the induced forest after removing a candidate; used to brute-force centroids. */
	inline std::vector<std::vector<V>> tree_components(Rows const &rows, std::vector<bool> allowed, V removed = g::none) {
		if (removed != g::none) allowed[removed] = false;
		std::vector<std::vector<V>> result;
		for (V s = 0; s < rows.size(); ++s) {
			if (!allowed[s]) continue;
			std::vector<V> queue{s};
			allowed[s] = false;
			for (std::size_t i = 0; i < queue.size(); ++i)
				for (auto v : rows[queue[i]])
					if (allowed[v]) {
						allowed[v] = false;
						queue.push_back(v);
					}
			result.push_back(std::move(queue));
		}
		return result;
	}

	inline std::vector<V> brute_centroids(Rows const &rows, std::vector<bool> const &allowed) {
		std::size_t best = rows.size();
		std::vector<V> result;
		for (V v = 0; v < rows.size(); ++v) {
			if (!allowed[v]) continue;
			std::size_t largest = 0;
			for (auto const &part : tree_components(rows, allowed, v)) largest = (std::max)(largest, part.size());
			if (largest < best) {
				best = largest;
				result.clear();
			}
			if (largest == best) result.push_back(v);
		}
		return result;
	}

	using WeightedRows = std::vector<std::vector<g::edge<int>>>;

	/** @brief Symmetric signed weights, including zero; labels make distinct edge payloads easy to inspect. */
	inline WeightedRows tree_weights(Rows const &rows) {
		WeightedRows result(rows.size());
		for (V u = 0; u < rows.size(); ++u)
			for (auto v : rows[u]) result[u].push_back({v, int(((std::min)(u, v) * 7 + (std::max)(u, v)) % 9) - 4});
		return result;
	}

	inline int tree_edge_weight(WeightedRows const &rows, V u, V v) {
		for (auto const &edge : rows[u])
			if (edge.to == v) return edge.weight;
		FAIL("reference edge missing");
		return 0;
	}

	inline int tree_path_weight(tree_model const &model, WeightedRows const &rows, V u, V v) {
		auto const path = model.path(u, v);
		int result = 0;
		for (std::size_t i = 1; i < path.size(); ++i) result += tree_edge_weight(rows, path[i - 1], path[i]);
		return result;
	}

	/** @brief Replayable shapes shared by traversal, shortest paths, ordering and storage tests. */
	inline Rows shaped_rows(std::mt19937_64 &random, std::uint64_t step, std::size_t maximum = 12) {
		auto const shape = step % 12;
		std::size_t const n = shape == 0 ? 0 : shape == 1 ? 1
														  : 2 + std::size_t(random() % (maximum - 1));
		Rows rows(n);
		for (V u = 0; u < n; ++u) {
			if (shape == 2 && u + 1 < n) rows[u].push_back(u + 1); // path
			if (shape == 3 && u == 0)
				for (V v = 1; v < n; ++v) rows[u].push_back(v); // star
			if (shape == 4) rows[u].push_back(V((u + 1) % n));	// cycle
			if (shape == 5) rows[u].push_back(u);				// separate loops
			if (shape >= 6 || shape == 1)
				for (V v = 0; v < n; ++v) {
					if (shape == 6 && u >= v) continue; // DAG
					if (shape == 7 && (u < n / 2) != (v < n / 2)) continue;
					if (random() % (shape == 8 ? 2 : 5) == 0) {
						rows[u].push_back(v);
						if (shape == 9 || random() % 7 == 0) rows[u].push_back(v);
					}
				}
		}
		return rows;
	}

	/** @brief Reflexive transitive closure, independent of the traversal algorithms. */
	inline std::vector<std::vector<bool>> reachability(Rows const &rows) {
		std::vector<std::vector<bool>> reach(rows.size(), std::vector<bool>(rows.size()));
		for (std::size_t u = 0; u < rows.size(); ++u) {
			reach[u][u] = true;
			for (auto v : rows[u]) reach[u][v] = true;
		}
		for (std::size_t k = 0; k < rows.size(); ++k)
			for (std::size_t u = 0; u < rows.size(); ++u)
				for (std::size_t v = 0; v < rows.size(); ++v) reach[u][v] = reach[u][v] || (reach[u][k] && reach[k][v]);
		return reach;
	}

	/** @brief An edge list preserving each source row's order, with distinguishable parallel weights. */
	inline std::vector<g::arc<int>> numbered_arcs(Rows const &rows) {
		std::vector<g::arc<int>> arcs;
		for (V u = 0; u < rows.size(); ++u)
			for (auto v : rows[u]) arcs.push_back({u, v, int(arcs.size())});
		return arcs;
	}

	/** @brief One edge id per undirected copy, plus independently shuffled symmetric rows. */
	struct undirected_sample {
		Rows rows;
		std::vector<g::arc<>> edges;
	};

	/** @brief Extend the shared shapes with cacti and trees with extra chords; preserve loops and copies. */
	inline undirected_sample shaped_undirected(std::mt19937_64 &random, std::uint64_t step, std::size_t maximum = 8) {
		auto const shape = step % 16;
		Rows source;
		if (shape < 12) {
			source = shaped_rows(random, shape, maximum);
		} else {
			source.resize(2 + std::size_t(random() % (maximum - 1)));
			for (V v = 1; v < source.size(); ++v) {
				V const p = shape == 12 ? v - 1 : V(random() % v);
				source[p].push_back(v);
				if (shape == 12 && v % 2 == 0) source[v].push_back(v - 2); // chain of triangles
			}
			if (shape >= 13)
				for (unsigned i = 0; i < shape - 12; ++i)
					source[random() % source.size()].push_back(V(random() % source.size()));
		}
		std::vector<V> labels(source.size());
		std::iota(labels.begin(), labels.end(), V(0));
		std::ranges::shuffle(labels, random);
		undirected_sample sample{Rows(source.size()), {}};
		for (V u = 0; u < source.size(); ++u)
			for (auto v : source[u]) {
				auto const a = labels[u], b = labels[v];
				sample.edges.push_back({a, b});
				sample.rows[a].push_back(b);
				sample.rows[b].push_back(a);
			}
		for (auto &row : sample.rows) std::ranges::shuffle(row, random);
		return sample;
	}

	/** @brief Small weighted multigraph shared by forest and counting tests. */
	template<typename Weight = I>
	struct weighted_sample {
		V n;
		std::vector<g::arc<Weight>> edges;
	};

	/** @brief Weight the existing shapes, shuffle input IDs, and bound exhaustive subset enumeration. */
	template<typename Weight = I>
	weighted_sample<Weight> shaped_weighted(std::mt19937_64 &random, std::uint64_t step, std::size_t maximum = 8, std::size_t edge_limit = 10) {
		auto sample = shaped_undirected(random, step, maximum);
		std::ranges::shuffle(sample.edges, random);
		if (sample.edges.size() > edge_limit) sample.edges.resize(edge_limit);
		weighted_sample<Weight> result{V(sample.rows.size()), {}};
		for (auto const &e : sample.edges) {
			Weight value = Weight(I(random() % 9) - 4);
			switch ((step / 16) % 5) {
			case 0:
				value = Weight(0);
				break;
			case 1:
				value = Weight(random() % 3);
				break;
			case 2:
				value = random() % 2 ? (std::numeric_limits<Weight>::lowest)() : (std::numeric_limits<Weight>::max)();
				break;
			case 3:
				value = random() % 2 ? Weight((std::numeric_limits<Weight>::lowest)() + 1) : Weight((std::numeric_limits<Weight>::max)() - 1);
				break;
			default:
				break;
			}
			result.edges.push_back({e.from, e.to, value});
		}
		return result;
	}

	/** @brief Independent union by relabeling every vertex; no library DSU or graph algorithms. */
	struct forest_labels {
		std::vector<V> label;
		V count;

		explicit forest_labels(V n) : label(n), count(n) { std::iota(label.begin(), label.end(), V(0)); }

		bool join(V a, V b) {
			V const old = label[b], replacement = label[a];
			if (old == replacement) return false;
			for (auto &entry : label)
				if (entry == old) entry = replacement;
			--count;
			return true;
		}
	};

	struct forest_answer {
		V components;
		W total = 0;
		std::vector<V> ids;
	};

	/** @brief Sort by weight and input ID, then O(V E) relabeling; reverse_ties models custom sorters. */
	template<typename Weight, typename Compare = std::less<>>
	forest_answer label_kruskal(V n, std::vector<g::arc<Weight>> const &edges, Compare comp = {}, bool reverse_ties = false) {
		std::vector<V> order(edges.size());
		std::iota(order.begin(), order.end(), V(0));
		std::sort(order.begin(), order.end(), [&](V a, V b) {
			if (comp(edges[a].weight, edges[b].weight)) return true;
			if (comp(edges[b].weight, edges[a].weight)) return false;
			return reverse_ties ? a > b : a < b;
		});
		forest_labels labels(n);
		forest_answer result{n, 0, {}};
		for (auto i : order)
			if (labels.join(edges[i].from, edges[i].to)) {
				result.ids.push_back(i);
				result.total += W(edges[i].weight);
			}
		result.components = labels.count;
		return result;
	}

	/** @brief Every acyclic subset spanning all original components; at most ten edges in callers. */
	template<typename Weight>
	std::pair<V, W> subset_forest(V n, std::vector<g::arc<Weight>> const &edges, bool maximum = false) {
		REQUIRE(edges.size() <= 10);
		forest_labels all(n);
		for (auto const &e : edges) all.join(e.from, e.to);
		std::optional<W> best;
		for (std::uint64_t mask = 0; mask < (std::uint64_t(1) << edges.size()); ++mask) {
			if (std::size_t(std::popcount(mask)) != std::size_t(n - all.count)) continue;
			forest_labels selected(n);
			bool acyclic = true;
			W sum = 0;
			for (std::size_t i = 0; i < edges.size(); ++i)
				if ((mask >> i) & 1u) {
					acyclic &= selected.join(edges[i].from, edges[i].to);
					sum += W(edges[i].weight);
				}
			if (acyclic && selected.count == all.count && (!best || (maximum ? sum > *best : sum < *best))) best = sum;
		}
		REQUIRE(best.has_value());
		return {all.count, *best};
	}

	/** @brief BFS by scanning the edge list; deletion is by edge id, so parallel copies remain distinct. */
	inline std::vector<V> undirected_labels(std::size_t n, std::vector<g::arc<>> const &edges, V removed = g::none, std::vector<bool> const &deleted = {}) {
		std::vector<V> labels(n, g::none);
		for (V s = 0; s < n; ++s) {
			if (s == removed || labels[s] != g::none) continue;
			std::vector<V> queue{s};
			labels[s] = s;
			for (std::size_t head = 0; head < queue.size(); ++head)
				for (std::size_t i = 0; i < edges.size(); ++i) {
					if (!deleted.empty() && deleted[i]) continue;
					auto const &e = edges[i];
					if (e.from == removed || e.to == removed) continue;
					V const v = e.from == queue[head] ? e.to : e.to == queue[head] ? e.from
																				   : g::none;
					if (v != g::none && labels[v] == g::none) {
						labels[v] = s;
						queue.push_back(v);
					}
				}
		}
		return labels;
	}

	/** @brief BFS roots are the minimum vertex of each part; removed vertices have the sentinel label. */
	inline std::size_t label_count(std::vector<V> const &labels) {
		std::size_t count = 0;
		for (std::size_t v = 0; v < labels.size(); ++v) count += labels[v] == v;
		return count;
	}

	inline std::vector<bool> deletion_bridges(std::size_t n, std::vector<g::arc<>> const &edges) {
		auto const baseline = label_count(undirected_labels(n, edges));
		std::vector<bool> deleted(edges.size()), result(edges.size());
		for (std::size_t i = 0; i < edges.size(); ++i) {
			deleted[i] = true;
			result[i] = label_count(undirected_labels(n, edges, g::none, deleted)) > baseline;
			deleted[i] = false;
		}
		return result;
	}

	/** @brief Check dense ids, same(), and the complete owning flat-group interface against BFS-style roots. */
	inline void check_partition(g::vertex_partition const &out, std::vector<V> const &labels) {
		REQUIRE(out.component.size() == labels.size());
		REQUIRE(out.count() == label_count(labels));
		for (V u = 0; u < labels.size(); ++u) {
			REQUIRE(out.component[u] < out.count());
			bool agrees = true;
			for (V v = 0; v < labels.size(); ++v) agrees &= out.same(u, v) == (labels[u] == labels[v]);
			REQUIRE(agrees);
		}
		auto const groups = out.groups();
		REQUIRE(groups.count() == out.count());
		REQUIRE(groups.size() == out.count());
		REQUIRE(groups.empty() == (out.count() == 0));
		REQUIRE(groups.offsets.size() == out.count() + 1);
		REQUIRE(groups.offsets.front() == 0);
		REQUIRE(groups.offsets.back() == labels.size());
		REQUIRE(groups.members.size() == labels.size());
		std::size_t c = 0;
		for (auto group : groups) {
			std::vector<V> expected;
			for (V v = 0; v < labels.size(); ++v)
				if (out.component[v] == c) expected.push_back(v);
			REQUIRE_FALSE(expected.empty());
			REQUIRE(std::ranges::equal(group, expected));
			REQUIRE(std::ranges::equal(groups[c], expected));
			REQUIRE(std::ranges::equal(groups.begin()[std::ptrdiff_t(c)], expected));
			++c;
		}
		REQUIRE(c == out.count());
		REQUIRE(groups.end() - groups.begin() == std::ptrdiff_t(out.count()));
	}

	/** @brief Sized input-only input for APIs that explicitly accept a single pass. */
	template<typename E>
	struct SizedInput : InputOnly<E> {
		mutable std::size_t begin_calls = 0;

		auto begin() const {
			REQUIRE(begin_calls++ == 0);
			return InputOnly<E>::begin();
		}

		std::size_t size() const { return this->values.size(); }
	};

}
