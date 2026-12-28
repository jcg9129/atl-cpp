#pragma once

#include <atl/types/vertex.hpp>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <set>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::link_cut_fuzz {
	using id = atl::uint32;
	inline constexpr id none = atl::graph::none;

	// Keep feature detection at type level for MSVC's discarded-branch handling.
	template<typename S>
	inline constexpr bool has_values = requires(S &s) { s.at(0); };
	template<typename S>
	inline constexpr bool has_edges = requires(S &s) { s.edge_count(); };
	template<typename S>
	inline constexpr bool has_subtrees = requires(S &s) { s.subtree_fold(0); };
	template<typename S>
	inline constexpr bool has_try_fold = requires(S &s) { s.try_fold(0, 0); };

	struct affine {
		int a = 1, b = 0;
	};

	template<typename S>
	inline constexpr bool has_lazy = requires(S &s, affine f) { s.apply(0, 0, f); };

	struct word {
		int hash = 0;
		id width = 0;
		bool operator==(word const &) const = default;
	};

	inline int power(int base, id exponent, int modulus) {
		int result = 1;
		for (; exponent; --exponent) result = result * base % modulus;
		return result;
	}

	// Polynomial concatenation is noncommutative. Affine maps of its symbols
	// distribute over concatenation, including the empty word on hidden vertices.
	// Policies own storage so copies also exercise policy allocation failures.
	template<bool Ordered>
	struct word_op {
		std::vector<int> config{97, 7};
		std::function<void()> const *observe = nullptr;

		word operator()(word a, word b) const {
			if (observe && *observe) (*observe)();
			return {(a.hash * (Ordered ? power(config[1], b.width, config[0]) : 1) + b.hash) % config[0], a.width + b.width};
		}
	};

	template<bool Ordered>
	struct word_mapping {
		std::vector<int> config{97, 7};
		std::function<void()> const *observe = nullptr;

		word operator()(affine f, word x) const {
			if (observe && *observe) (*observe)();
			int ones = 0;
			for (id i = 0; i < x.width; ++i) ones = (ones * (Ordered ? config[1] : 1) + 1) % config[0];
			return {(f.a * x.hash + f.b * ones) % config[0], x.width};
		}
	};

	struct affine_compose {
		std::vector<int> modulus{97};

		affine operator()(affine f, affine g) const { return {f.a * g.a % modulus[0], (f.a * g.b + f.b) % modulus[0]}; }
	};

	template<bool Ordered = true>
	struct words {
		using value_type = word;
		using operation = word_op<Ordered>;
		using mapping = word_mapping<Ordered>;

		word identity() const { return {}; }

		word sample(std::mt19937_64 &random) const { return {static_cast<int>(random() % 97), 1}; }

		// Oracle concatenation uses repeated scalar shifts, independent of power().
		word combine(word a, word b) const {
			if constexpr (Ordered)
				for (id i = 0; i < b.width; ++i) a.hash = a.hash * 7 % 97;
			return {(a.hash + b.hash) % 97, a.width + b.width};
		}

		word mapped(affine f, word x) const {
			// The model only maps individual vertex/edge symbols.
			return x.width ? word{(f.a * x.hash + f.b) % 97, 1} : x;
		}
	};

	struct additive {
		using value_type = std::int64_t;
		using operation = std::plus<>;
		using inversion = std::negate<>;

		value_type identity() const { return 0; }

		value_type sample(std::mt19937_64 &random) const { return static_cast<value_type>(random() % 21) - 10; }

		value_type combine(value_type a, value_type b) const { return a + b; }
	};

	struct modular_add {
		std::vector<int> modulus{97};
		std::function<void()> const *observe = nullptr;

		int operator()(int a, int b) const {
			if (observe && *observe) (*observe)();
			return (a + b) % modulus[0];
		}
	};

	struct modular_inverse {
		std::vector<int> modulus{97};

		int operator()(int a) const { return (modulus[0] - a) % modulus[0]; }
	};

	struct modular {
		using value_type = int;
		using operation = modular_add;
		using inversion = modular_inverse;

		int identity() const { return 0; }

		int sample(std::mt19937_64 &random) const { return static_cast<int>(random() % 97); }

		int combine(int a, int b) const { return (a + b) % 97; }
	};

	// Adjacency sets, explicit component roots and scalar values: no auxiliary
	// tree state is shared with the implementation. All walks are ordinary BFS.
	template<typename Algebra>
	struct forest {
		using value_type = typename Algebra::value_type;
		Algebra algebra;
		std::vector<std::set<id>> adjacent;
		std::vector<id> roots;
		std::vector<value_type> vertices, weights;
		std::vector<std::pair<id, id>> endpoints;
		std::vector<id> free_ids;

		explicit forest(id n = 0) : adjacent(n), roots(n), vertices(n, algebra.identity()), weights(n ? n - 1 : 0, algebra.identity()), endpoints(n ? n - 1 : 0, {none, none}) {
			std::iota(roots.begin(), roots.end(), id(0));
			for (id i = n; i > 1; --i) free_ids.push_back(i - 2);
		}

		id size() const { return static_cast<id>(adjacent.size()); }

		bool connected(id u, id v) const { return roots[u] == roots[v]; }

		std::vector<id> path(id u, id v) const {
			std::vector<id> previous(size(), none), queue{u};
			previous[u] = u;
			for (std::size_t i = 0; i < queue.size() && previous[v] == none; ++i)
				for (auto w : adjacent[queue[i]])
					if (previous[w] == none) {
						previous[w] = queue[i];
						queue.push_back(w);
					}
			if (previous[v] == none) return {};
			std::vector<id> result{v};
			while (result.back() != u) result.push_back(previous[result.back()]);
			std::reverse(result.begin(), result.end());
			return result;
		}

		id parent(id v) const {
			auto p = path(v, roots[v]);
			return p.size() > 1 ? p[1] : none;
		}

		void make_root(id v) {
			auto old = roots[v];
			for (auto &r : roots)
				if (r == old) r = v;
		}

		id edge(id u, id v) const {
			for (id e = 0; e < endpoints.size(); ++e) {
				auto [a, b] = endpoints[e];
				if ((a == u && b == v) || (a == v && b == u)) return e;
			}
			return none;
		}

		id link(id u, id v, value_type value, bool edge_values) {
			auto old = roots[u], target = roots[v];
			for (auto &r : roots)
				if (r == old) r = target;
			adjacent[u].insert(v);
			adjacent[v].insert(u);
			if (!edge_values) return none;
			auto e = free_ids.back();
			free_ids.pop_back();
			endpoints[e] = {u, v};
			weights[e] = value;
			return e;
		}

		void cut(id u, id v, bool edge_values) {
			auto old_root = roots[u];
			adjacent[u].erase(v);
			adjacent[v].erase(u);
			// Determine the root's side with BFS after removing the edge.
			auto const detached = path(u, old_root).empty() ? u : v;
			for (auto w : side(detached, none)) roots[w] = detached;
			if (edge_values) {
				auto e = edge(u, v);
				endpoints[e] = {none, none};
				free_ids.push_back(e);
			}
		}

		std::vector<id> side(id v, id blocked) const {
			std::vector<id> result{v};
			std::vector<bool> seen(size());
			seen[v] = true;
			if (blocked != none) seen[blocked] = true;
			for (std::size_t i = 0; i < result.size(); ++i)
				for (auto w : adjacent[result[i]])
					if (!seen[w]) {
						seen[w] = true;
						result.push_back(w);
					}
			return result;
		}

		value_type fold_vertices(std::vector<id> const &list) const {
			auto result = algebra.identity();
			for (auto v : list) result = algebra.combine(result, vertices[v]);
			return result;
		}

		value_type fold(id u, id v, bool edge_values) const {
			auto p = path(u, v);
			if (!edge_values) return fold_vertices(p);
			auto result = algebra.identity();
			for (std::size_t i = 1; i < p.size(); ++i) result = algebra.combine(result, weights[edge(p[i - 1], p[i])]);
			return result;
		}
	};

	template<typename P>
	inline constexpr bool has_config = requires(P &p) { p.config.resize(0); };
	template<typename P>
	inline constexpr bool has_modulus = requires(P &p) { p.modulus.resize(0); };

	template<typename P>
	P policy(id n) {
		P result;
		if constexpr (has_config<P>) result.config.resize(n + 2, 97);
		if constexpr (has_modulus<P>) result.modulus.resize(n + 1, 97);
		return result;
	}

	template<typename S, typename A = words<>>
	S make(id n, A const &a = {}) {
		if constexpr (!has_values<S>)
			return S(n);
		else if constexpr (has_subtrees<S>)
			return S(n, a.identity(), policy<typename A::operation>(n), policy<typename A::inversion>(n));
		else if constexpr (has_lazy<S>)
			return S(n, a.identity(), affine{}, policy<typename A::operation>(n), policy<typename A::mapping>(n), policy<affine_compose>(n));
		else
			return S(n, a.identity(), policy<typename A::operation>(n));
	}

	template<typename S, typename A>
	void check_pair(S &s, forest<A> const &m, id u, id v) {
		auto path = m.path(u, v);
		REQUIRE(s.connected(u, v) == !path.empty());
		auto const distance = path.empty() ? none : static_cast<id>(path.size() - 1);
		REQUIRE(s.distance(u, v) == distance);
		id lca = none;
		if (!path.empty()) {
			auto a = m.path(u, m.roots[u]), b = m.path(v, m.roots[v]);
			for (auto w : a)
				if (std::find(b.begin(), b.end(), w) != b.end()) {
					lca = w;
					break;
				}
		}
		REQUIRE(s.lca(u, v) == lca);
		for (auto k : {id(0), distance == none ? id(1) : distance / 2, distance == none ? id(1) : distance, static_cast<id>(path.size())})
			REQUIRE(s.path_vertex(u, v, k) == (k < path.size() ? path[k] : none));
		if constexpr (has_values<S>) {
			if constexpr (has_try_fold<S>) {
				auto result = s.try_fold(u, v);
				REQUIRE(result.has_value() == !path.empty());
				if (result) REQUIRE(*result == m.fold(u, v, has_edges<S>));
			}
			if (!path.empty()) {
				REQUIRE(s.fold(u, v) == m.fold(u, v, has_edges<S>));
				REQUIRE(s.fold(v, u) == m.fold(v, u, has_edges<S>));
			}
		}
	}

	template<typename S, typename A>
	void check(S &s, forest<A> const &m) {
		REQUIRE(s.size() == m.size());
		REQUIRE(s.empty() == (m.size() == 0));
		for (id v = 0; v < m.size(); ++v) {
			INFO("vertex=" << v);
			auto to_root = m.path(v, m.roots[v]);
			auto depth = static_cast<id>(to_root.size() - 1);
			REQUIRE(s.root(v) == m.roots[v]);
			REQUIRE(s.parent(v) == m.parent(v));
			REQUIRE(s.depth(v) == depth);
			for (auto k : {id(0), depth / 2, depth, depth + 1}) REQUIRE(s.ancestor(v, k) == (k < to_root.size() ? to_root[k] : none));
			if constexpr (has_values<S> && !has_edges<S>) REQUIRE(s.at(v) == m.vertices[v]);
			if constexpr (has_subtrees<S>) {
				auto subtree = m.side(v, m.parent(v));
				REQUIRE(s.subtree_size(v) == subtree.size());
				REQUIRE(s.subtree_fold(v) == m.fold_vertices(subtree));
				REQUIRE(s.component_size(v) == m.side(v, none).size());
				for (auto p : m.adjacent[v]) {
					auto side = m.side(v, p);
					REQUIRE(s.subtree_size(v, p) == side.size());
					REQUIRE(s.subtree_fold(v, p) == m.fold_vertices(side));
				}
			}
		}
		if constexpr (has_edges<S>) {
			std::size_t count = 0;
			for (id e = 0; e < m.endpoints.size(); ++e)
				if (m.endpoints[e].first != none) {
					++count;
					REQUIRE(s.at(e) == m.weights[e]);
				}
			REQUIRE(s.edge_count() == count);
			for (id u = 0; u < m.size(); ++u)
				for (id v = 0; v < m.size(); ++v) REQUIRE(s.edge(u, v) == m.edge(u, v));
		}
		// Check again after subtree/edge-side queries: observations preserve roots.
		for (id v = 0; v < m.size(); ++v) REQUIRE(s.root(v) == m.roots[v]);
	}

	template<typename S, typename A>
	void assign(S &s, forest<A> &m, std::mt19937_64 &random) {
		std::vector<id> order(m.size());
		std::iota(order.begin(), order.end(), id(0));
		std::shuffle(order.begin(), order.end(), random);
		std::vector<std::int64_t> parents(m.size(), -1);
		std::vector<typename A::value_type> weights(m.size());
		for (id i = 0; i < m.size(); ++i) {
			auto v = order[i];
			weights[v] = m.algebra.sample(random);
			if (i && random() % 4)
				parents[v] = order[random() % i];
			else if (random() % 2)
				parents[v] = random() % 2 ? std::int64_t(none) : std::int64_t(v);
		}
		if constexpr (has_edges<S>)
			s.assign_parents(parents, weights);
		else
			s.assign_parents(parents);
		// Edge IDs follow vertex order, independent of the shuffled generation.
		for (id v = 0; v < m.size(); ++v)
			if (parents[v] >= 0 && parents[v] != none && parents[v] != v) {
				auto p = static_cast<id>(parents[v]);
				m.adjacent[v].insert(p);
				m.adjacent[p].insert(v);
				if constexpr (has_edges<S>) {
					auto e = m.free_ids.back();
					m.free_ids.pop_back();
					m.endpoints[e] = {v, p};
					m.weights[e] = weights[v];
				}
			}
		for (id v = 0; v < m.size(); ++v) {
			auto r = v;
			while (parents[r] >= 0 && parents[r] != none && parents[r] != r) r = static_cast<id>(parents[r]);
			m.roots[v] = r;
		}
	}

	template<typename S, typename A>
	void transfer(S &s, forest<A> const &m, std::uint64_t choice) {
		switch (choice % 4) {
		case 0: {
			S copy(s);
			check(copy, m);
			auto destination = make<S>(2, A{});
			destination = copy;
			check(destination, m);
			break;
		}
		case 1: {
			S moved(std::move(s));
			REQUIRE(s.empty());
			REQUIRE(s.size() == 0);
			s = make<S>(1, A{});
			check(s, forest<A>(1));
			s = std::move(moved);
			REQUIRE(moved.empty());
			moved = make<S>(2, A{});
			check(moved, forest<A>(2));
			break;
		}
		case 2: {
			auto *alias = &s;
			s = *alias;
			break;
		}
		default: {
			S saved(s);
			auto *alias = &s;
			s = std::move(*alias);
			REQUIRE(s.empty());
			REQUIRE(s.size() == 0);
			s = std::move(saved);
			break;
		}
		}
	}

	template<typename S, typename A = words<>>
	void run() {
		S s = make<S>(1, A{});
		forest<A> m(1);
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			// Long-lived forests churn for 97 operations. Cover every small size,
			// then a larger forest, and continue after bulk parent assignment.
			if (step % 97 == 0) {
				id n = static_cast<id>((step / 97) % 13 + 1);
				if (n == 13) n = 48;
				s = make<S>(n, A{});
				m = forest<A>(n);
				if constexpr (has_values<S> && !has_edges<S>)
					for (id i = 0; i < n; ++i) {
						m.vertices[i] = m.algebra.sample(random);
						s.set(i, m.vertices[i]);
					}
				if (step % 194 == 0) assign(s, m, random);
			}
			auto u = static_cast<id>(random() % m.size()), v = static_cast<id>(random() % m.size());
			auto op = random() % 12;
			INFO("operation=" << op << " u=" << u << " v=" << v << " n=" << m.size());
			switch (op) {
			case 0:
				s.make_root(u);
				m.make_root(u);
				break;
			case 1:
			case 2:
				if (!m.connected(u, v)) {
					auto w = m.algebra.sample(random);
					auto e = m.link(u, v, w, has_edges<S>);
					if constexpr (has_edges<S>)
						REQUIRE(s.link(u, v, w) == e);
					else
						s.link(u, v);
				}
				break;
			case 3:
			case 4:
				if (!m.adjacent[u].empty()) {
					v = *std::next(m.adjacent[u].begin(), static_cast<std::ptrdiff_t>(random() % m.adjacent[u].size()));
					if constexpr (has_edges<S>) {
						if (op == 4)
							s.cut(m.edge(u, v));
						else
							s.cut(u, v);
					} else
						s.cut(u, v);
					m.cut(u, v, has_edges<S>);
				}
				break;
			case 5:
				if (auto p = m.parent(u); p != none) {
					s.cut_from_parent(u);
					m.cut(u, p, has_edges<S>);
				}
				break;
			case 6:
			case 7:
				if constexpr (has_values<S>) {
					auto target = u;
					if constexpr (has_edges<S>) target = m.adjacent[u].empty() ? none : m.edge(u, *m.adjacent[u].begin());
					if (target != none) {
						auto &old = has_edges<S> ? m.weights[target] : m.vertices[target];
						auto next = m.algebra.sample(random);
						if (op == 6)
							s.set(target, next);
						else
							s.update(target, [&](auto snapshot) {
								REQUIRE(snapshot == old);
								REQUIRE(s.connected(u, v) == m.connected(u, v));
								if (m.connected(u, v)) REQUIRE(s.fold(u, v) == m.fold(u, v, has_edges<S>));
								if constexpr (has_subtrees<S>) REQUIRE(s.subtree_fold(u) == m.fold_vertices(m.side(u, m.parent(u))));
								return next;
							});
						old = next;
					}
				}
				break;
			case 8:
			case 9:
				if constexpr (has_lazy<S>) {
					if (m.connected(u, v)) {
						// Consecutive tags before observation keep pending compositions live.
						for (unsigned repeat = 0; repeat < (op == 9 ? 3U : 1U); ++repeat) {
							affine f{static_cast<int>(random() % 5), static_cast<int>(random() % 97)};
							s.apply(u, v, f);
							auto p = m.path(u, v);
							if constexpr (has_edges<S>) {
								for (std::size_t i = 1; i < p.size(); ++i) {
									auto e = m.edge(p[i - 1], p[i]);
									m.weights[e] = m.algebra.mapped(f, m.weights[e]);
								}
							} else
								for (auto w : p) m.vertices[w] = m.algebra.mapped(f, m.vertices[w]);
						}
					}
				}
				break;
			case 10:
				transfer(s, m, random());
				break;
			default:
				if (step % 17 == 0) {
					for (id a = 0; a < m.size(); ++a)
						while (!m.adjacent[a].empty()) {
							auto b = *m.adjacent[a].begin();
							s.cut(a, b);
							m.cut(a, b, has_edges<S>);
						}
					auto vertices = m.vertices;
					m = forest<A>(m.size());
					m.vertices = std::move(vertices);
					assign(s, m, random);
				}
				break;
			}
			check(s, m);
			check_pair(s, m, u, v);
			check_pair(s, m, v, u);
			REQUIRE(s.root(u) == m.roots[u]);
			REQUIRE(s.root(v) == m.roots[v]);
		});
	}

	// Full observations outside allocation injection: Catch and oracle allocations
	// must not consume the failure budget. On mutation failure only destruction
	// and reassignment are required; copy failures preserve both existing objects.
	template<typename S, typename A>
	void allocations() {
		auto make_state = [](id n) {
			auto s = make<S>(n, A{});
			forest<A> m(n);
			std::mt19937_64 random(n);
			if constexpr (has_values<S> && !has_edges<S>)
				for (id i = 0; i < n; ++i) {
					m.vertices[i] = m.algebra.sample(random);
					s.set(i, m.vertices[i]);
				}
			assign(s, m, random);
			if constexpr (has_lazy<S>) {
				for (auto f : {affine{2, 3}, affine{3, 5}}) {
					s.apply(0, m.roots[0], f);
					auto p = m.path(0, m.roots[0]);
					if constexpr (has_edges<S>) {
						for (std::size_t i = 1; i < p.size(); ++i) {
							auto e = m.edge(p[i - 1], p[i]);
							m.weights[e] = m.algebra.mapped(f, m.weights[e]);
						}
					} else
						for (auto v : p) m.vertices[v] = m.algebra.mapped(f, m.vertices[v]);
				}
			}
			return std::pair(std::move(s), std::move(m));
		};
		auto verify = [](auto &state) {
			check(state.first, state.second);
			for (id u = 0; u < state.second.size(); ++u)
				for (id v = 0; v < state.second.size(); ++v) check_pair(state.first, state.second, u, v);
		};
		fuzz::allocation_sweep([] { return std::optional<S>{}; }, [](auto &s) { s.emplace(make<S>(8, A{})); }, [](auto &s, bool failed) {
			if (failed) REQUIRE_FALSE(s.has_value());
			else check(*s, forest<A>(8)); });
		if constexpr (has_values<S> && !has_edges<S>) {
			std::mt19937_64 random(71);
			forest<A> m(8);
			for (auto &v : m.vertices) v = m.algebra.sample(random);
			fuzz::allocation_sweep([] { return std::optional<S>{}; }, [&](auto &s) {
				if constexpr (has_subtrees<S>) s.emplace(m.vertices, A{}.identity(), policy<typename A::operation>(8), policy<typename A::inversion>(8));
				else if constexpr (has_lazy<S>) s.emplace(m.vertices, A{}.identity(), affine{}, policy<typename A::operation>(8), policy<typename A::mapping>(8), policy<affine_compose>(8));
				else s.emplace(m.vertices, A{}.identity(), policy<typename A::operation>(8)); }, [&](auto &s, bool failed) {
				if (failed) REQUIRE_FALSE(s.has_value());
				else check(*s, m); });
		}
		fuzz::allocation_sweep([&] { return std::pair(make_state(8), std::optional<S>{}); }, [](auto &state) { state.second.emplace(state.first.first); }, [&](auto &state, bool failed) {
			verify(state.first);
			if (failed) REQUIRE_FALSE(state.second.has_value());
			else check(*state.second, state.first.second); });
		fuzz::allocation_sweep([&] { return std::pair(make_state(8), make_state(3)); }, [](auto &state) { state.second.first = state.first.first; }, [&](auto &state, bool failed) {
			verify(state.first);
			if (failed) verify(state.second);
			else check(state.second.first, state.first.second);
			state.second.first = make<S>(1, A{});
			check(state.second.first, forest<A>(1)); });
		std::vector<id> parents{none, 0, 1, 1, none, 4, 5, 6};
		std::vector<typename A::value_type> weights(8, A{}.identity());
		forest<A> assigned(8);
		for (id v = 0; v < parents.size(); ++v)
			if (parents[v] != none) assigned.link(v, parents[v], weights[v], has_edges<S>);
		fuzz::allocation_sweep([] { return make<S>(8, A{}); }, [&](auto &s) {
			if constexpr (has_edges<S>) s.assign_parents(parents, weights);
			else s.assign_parents(parents); }, [&](auto &s, bool failed) {
			if (!failed) {
				check(s, assigned);
				for (id u = 0; u < assigned.size(); ++u)
					for (id v = 0; v < assigned.size(); ++v) check_pair(s, assigned, u, v);
			}
			s = make<S>(2, A{});
			check(s, forest<A>(2)); });
		if constexpr (has_edges<S>) {
			// A copied full tree has no spare free-ID capacity: releasing an edge
			// can allocate even though normal link/cut churn is allocation-free.
			for (unsigned mode = 0; mode < 3; ++mode) {
				fuzz::allocation_sweep([] {
					auto original = make<S>(8, A{});
					for (id v = 1; v < 8; ++v) original.link(v, v - 1, A{}.identity());
					return S(original); }, [&](auto &s) {
					if (mode == 0) s.cut(3, 4);
					else if (mode == 1) s.cut(s.edge(3, 4));
					else s.cut_from_parent(4); }, [](auto &s, bool failed) {
					if (!failed) { REQUIRE(s.edge_count() == 6); REQUIRE_FALSE(s.connected(3, 4)); }
					s = make<S>(2, A{});
					check(s, forest<A>(2)); });
			}
			fuzz::allocation_sweep([] { auto original = make<S>(8, A{}); return S(original); }, [&](auto &s) { s.link(0, 1, weights[0]); }, [](auto &s, bool failed) {
				if (!failed) { REQUIRE(s.edge_count() == 1); REQUIRE(s.connected(0, 1)); }
				s = make<S>(2, A{});
				check(s, forest<A>(2)); });
		}
	}
}
