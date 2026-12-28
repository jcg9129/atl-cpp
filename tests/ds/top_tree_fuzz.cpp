#include <atl/ds/top_tree.hpp>
#include "../dynamic_tree_fuzz_support.hpp"

namespace {
	using namespace atl_test::dynamic_tree_fuzz;
	namespace tc = atl::top_clusters;

	// Ordered polynomial words on the spine; commutative sums on hanging
	// vertices. The reverse callable swaps both directions. Affine tags act
	// on symbols modulo 97, independently on the spine and hanging region.
	struct cluster {
		word down, up, spine, light;
		bool operator==(cluster const &) const = default;
	};

	template<bool Ordered>
	struct compress_words {
		std::vector<int> config{97, 7};
		std::function<void()> const *observe = nullptr;

		cluster operator()(cluster const &a, cluster const &b) const {
			if (observe && *observe) (*observe)();
			auto ordered = [&](word x, word y) {
				return word{(x.hash * (Ordered ? power(config[1], y.width, config[0]) : 1) + y.hash) % config[0], x.width + y.width};
			};
			auto sum = [&](word x, word y) { return word{(x.hash + y.hash) % config[0], x.width + y.width}; };
			return {ordered(a.down, b.down), ordered(b.up, a.up), sum(a.spine, b.spine), sum(a.light, b.light)};
		}
	};

	struct vertex_words {
		cluster operator()(word light, word v) const { return {v, v, v, light}; }
	};

	struct edge_words {
		word operator()(cluster const &c) const { return {(c.spine.hash + c.light.hash) % 97, c.spine.width + c.light.width}; }
	};

	struct reverse_words {
		cluster operator()(cluster c) const {
			std::swap(c.down, c.up);
			return c;
		}
	};

	template<bool Ordered>
	struct map_cluster {
		word_mapping<Ordered> ordered;
		word_mapping<false> sum;

		cluster operator()(affine spine, affine light, cluster c) const {
			return {ordered(spine, c.down), ordered(spine, c.up), sum(spine, c.spine), sum(light, c.light)};
		}
	};

	template<typename Reverse, bool Lazy, bool Edges>
	using tree = atl::top_tree<word, cluster, word, compress_words<!std::same_as<Reverse, atl::commutative_fold_t>>,
							   word_op<false>, vertex_words, edge_words, Reverse, std::conditional_t<Lazy, affine, void>,
							   std::conditional_t<Lazy, word_mapping<false>, void>,
							   std::conditional_t<Lazy, map_cluster<!std::same_as<Reverse, atl::commutative_fold_t>>, void>,
							   std::conditional_t<Lazy, word_mapping<false>, void>, std::conditional_t<Lazy, affine_compose, void>,
							   std::conditional_t<Edges, atl::edge_values_t, void>>;

	template<typename S>
	S make_top(id n) {
		constexpr bool callable = std::same_as<S, tree<reverse_words, has_lazy<S>, has_edges<S>>>;
		if constexpr (has_lazy<S> && callable)
			return S(n, word{}, cluster{}, word{}, {}, {}, {}, {}, reverse_words{}, affine{});
		else if constexpr (has_lazy<S>)
			return S(n, word{}, cluster{}, word{}, {}, {}, {}, {}, affine{});
		else if constexpr (callable)
			return S(n, word{}, cluster{}, word{}, {}, {}, {}, {}, reverse_words{});
		else
			return S(n, word{}, cluster{}, word{});
	}

	template<typename S>
	using model_for = forest<words<!std::same_as<S, tree<atl::commutative_fold_t, has_lazy<S>, has_edges<S>>>>>;

	template<typename A>
	word sum_region(forest<A> const &m, std::vector<id> const &list, bool edges) {
		word result;
		words<false> sum;
		for (auto v : list) result = sum.combine(result, m.vertices[v]);
		if (edges)
			for (id e = 0; e < m.endpoints.size(); ++e) {
				auto [u, v] = m.endpoints[e];
				if (u != none && std::find(list.begin(), list.end(), u) != list.end() && std::find(list.begin(), list.end(), v) != list.end())
					result = sum.combine(result, m.weights[e]);
			}
		return result;
	}

	template<typename A>
	cluster expected(forest<A> const &m, std::vector<id> const &region, std::vector<id> const &path, bool edges) {
		cluster c;
		std::vector<word> symbols;
		for (std::size_t i = 0; i < path.size(); ++i) {
			if (edges && i) symbols.push_back(m.weights[m.edge(path[i - 1], path[i])]);
			symbols.push_back(m.vertices[path[i]]);
		}
		for (auto w : symbols) {
			c.down = m.algebra.combine(c.down, w);
			c.spine = words<false>{}.combine(c.spine, w);
		}
		for (auto i = symbols.rbegin(); i != symbols.rend(); ++i) c.up = m.algebra.combine(c.up, *i);
		auto total = sum_region(m, region, edges);
		c.light = {(total.hash + 97 - c.spine.hash) % 97, total.width - c.spine.width};
		return c;
	}

	template<typename S>
	void verify_top(S &s, model_for<S> const &m) {
		REQUIRE(s.size() == m.size());
		REQUIRE(s.empty() == (m.size() == 0));
		for (id u = 0; u < m.size(); ++u) {
			INFO("vertex=" << u);
			REQUIRE(s.at_vertex(u) == m.vertices[u]);
			if constexpr (!has_edges<S>) REQUIRE(s.at(u) == m.vertices[u]);
			REQUIRE(s.subtree_fold(u) == expected(m, m.side(u, m.parent(u)), {u}, has_edges<S>));
			REQUIRE(s.component_fold(u) == expected(m, m.side(u, none), m.path(m.roots[u], u), has_edges<S>));
			for (auto p : m.adjacent[u]) REQUIRE(s.subtree_fold(u, p) == expected(m, m.side(u, p), {u}, has_edges<S>));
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
		for (id u = 0; u < m.size(); ++u) REQUIRE(s.root(u) == m.roots[u]);
	}

	template<typename S>
	void pair_top(S &s, model_for<S> const &m, id u, id v) {
		rooted_check(s, m, u, v);
		if (m.connected(u, v)) {
			REQUIRE(s.fold(u, v) == expected(m, m.side(u, none), m.path(u, v), has_edges<S>));
			REQUIRE(s.fold(v, u) == expected(m, m.side(v, none), m.path(v, u), has_edges<S>));
		}
		REQUIRE(s.root(u) == m.roots[u]);
		REQUIRE(s.root(v) == m.roots[v]);
	}

	template<typename S>
	void run_top() {
		auto s = make_top<S>(1);
		model_for<S> m(1);
		atl_test::fuzz::sequence([&](auto &random, std::uint64_t step) {
			if (step % 19 == 0) {
				id n = static_cast<id>((step / 19) % 13 + 1);
				if (n == 13) n = 28;
				s = make_top<S>(n);
				m = model_for<S>(n);
				for (id v = 0; v < n; ++v) s.set_vertex(v, m.vertices[v] = m.algebra.sample(random));
				if (step % 38 == 0) assign(s, m, random);
			}
			auto u = static_cast<id>(random() % m.size()), v = static_cast<id>(random() % m.size());
			auto op = random() % 15;
			INFO("operation=" << op << " u=" << u << " v=" << v);
			if (op == 0) {
				s.make_root(u);
				m.make_root(u);
			} else if (op < 4 && !m.connected(u, v)) {
				auto w = m.algebra.sample(random);
				auto e = m.link(u, v, w, has_edges<S>);
				if constexpr (has_edges<S>)
					REQUIRE(s.link(u, v, w) == e);
				else
					s.link(u, v);
			} else if (op == 4 || op == 5) {
				if (!m.adjacent[u].empty()) {
					v = *std::next(m.adjacent[u].begin(), static_cast<std::ptrdiff_t>(random() % m.adjacent[u].size()));
					if constexpr (has_edges<S>) {
						if (op == 5)
							s.cut(m.edge(u, v));
						else
							s.cut(u, v);
					} else
						s.cut(u, v);
					m.cut(u, v, has_edges<S>);
				}
			} else if (op == 6) {
				if (auto p = m.parent(u); p != none) {
					s.cut_from_parent(u);
					m.cut(u, p, has_edges<S>);
				}
			} else if (op == 7 || op == 8) {
				bool edge = has_edges<S> && op == 7 && !m.adjacent[u].empty();
				auto target = edge ? m.edge(u, *m.adjacent[u].begin()) : u;
				auto &old = edge ? m.weights[target] : m.vertices[u];
				auto next = m.algebra.sample(random);
				auto callback = [&](word snapshot) { REQUIRE(snapshot == old); pair_top(s, m, u, v); return next; };
				if (edge) {
					if (random() % 2)
						s.set(target, next);
					else
						s.update(target, callback);
				} else if (op == 8) {
					if (random() % 2)
						s.set_vertex(u, next);
					else
						s.update_vertex(u, callback);
				} else {
					if constexpr (!has_edges<S>) {
						if (random() % 2)
							s.set(u, next);
						else
							s.update(u, callback);
					} else
						s.update_vertex(u, callback);
				}
				old = next;
			} else if (op >= 9 && op <= 12) {
				if constexpr (has_lazy<S>) {
					auto p = m.adjacent[u].empty() ? none : *std::next(m.adjacent[u].begin(), static_cast<std::ptrdiff_t>(random() % m.adjacent[u].size()));
					if (op != 9 || m.connected(u, v))
						for (unsigned repeat = 0; repeat < 3; ++repeat) {
							affine f{static_cast<int>(random() % 5), static_cast<int>(random() % 97)};
							auto region = op == 9 ? m.path(u, v) : m.side(u, op == 10 ? m.parent(u) : op == 11 ? p
																											   : none);
							if (op == 9)
								s.apply(u, v, f);
							else if (op == 10)
								s.subtree_apply(u, f);
							else if (op == 11 && p != none)
								s.subtree_apply(u, p, f);
							else
								s.component_apply(u, f);
							for (auto w : region) m.vertices[w] = m.algebra.mapped(f, m.vertices[w]);
							if constexpr (has_edges<S>)
								for (id e = 0; e < m.endpoints.size(); ++e) {
									auto [a, b] = m.endpoints[e];
									if (a != none && std::find(region.begin(), region.end(), a) != region.end() && std::find(region.begin(), region.end(), b) != region.end())
										m.weights[e] = m.algebra.mapped(f, m.weights[e]);
								}
						}
				}
			} else if (op == 13) {
				transfers(s, m, random(), make_top<S>, verify_top<S>);
			} else if (op == 14) {
				for (id a = 0; a < m.size(); ++a)
					while (!m.adjacent[a].empty()) {
						auto b = *m.adjacent[a].begin();
						s.cut(a, b);
						m.cut(a, b, has_edges<S>);
					}
				auto vertices = std::move(m.vertices);
				m = model_for<S>(m.size());
				m.vertices = std::move(vertices);
				assign(s, m, random);
			}
			verify_top(s, m);
			pair_top(s, m, u, v);
		},
								 260);
	}

	template<typename S>
	void allocation_top() {
		auto state = [](id n) {
			auto s = make_top<S>(n);
			model_for<S> m(n);
			for (id v = 0; v < n; ++v) {
				s.set_vertex(v, m.vertices[v] = {static_cast<int>(v + 1), 1});
				if (v) {
					auto e = m.link(v, v - 1, word{static_cast<int>(v), 1}, has_edges<S>);
					if constexpr (has_edges<S>)
						s.link(v, v - 1, m.weights[e]);
					else
						s.link(v, v - 1);
				}
			}
			if constexpr (has_lazy<S>) {
				for (auto f : {affine{2, 3}, affine{3, 5}}) {
					s.component_apply(0, f);
					for (auto &x : m.vertices) x = m.algebra.mapped(f, x);
					if constexpr (has_edges<S>)
						for (auto &x : m.weights) x = m.algebra.mapped(f, x);
				}
			}
			return std::pair(std::move(s), std::move(m));
		};
		std::vector<id> parents{none, 0, 1, 2, 3, 4, 5, 6};
		std::vector<word> weights(8, {3, 1});
		auto assign_chain = [&](auto &s) {
			if constexpr (has_edges<S>)
				s.assign_parents(parents, weights);
			else
				s.assign_parents(parents);
		};
		allocation_contracts(make_top<S>, state, verify_top<S>, assign_chain, [](auto &s) {
			if constexpr (has_edges<S>) s.link(0, 1, word{3, 1});
			else s.link(0, 1); }, [](auto &s) { s.cut(4, 3); });
		if constexpr (has_edges<S>) {
			for (unsigned mode = 0; mode < 2; ++mode) {
				atl_test::fuzz::allocation_sweep([&] {
					auto original = make_top<S>(8);
					assign_chain(original);
					return S(original); }, [&](auto &s) {
					if (mode == 0) s.cut(s.edge(3, 4));
					else s.cut_from_parent(4); }, [](auto &s, bool failed) {
					if (!failed) { REQUIRE(s.edge_count() == 6); REQUIRE_FALSE(s.connected(3, 4)); }
					s = make_top<S>(2);
					REQUIRE_FALSE(s.connected(0, 1)); });
			}
		}
	}
}

TEST_CASE("top_tree: differential tiers, orientation, roots and affine regions", "[top_tree][fuzz]") {
	SECTION("void reverse vertices") { run_top<tree<void, false, false>>(); }
	SECTION("void reverse lazy vertices") { run_top<tree<void, true, false>>(); }
	SECTION("callable reverse vertices") { run_top<tree<reverse_words, false, false>>(); }
	SECTION("callable reverse lazy vertices") { run_top<tree<reverse_words, true, false>>(); }
	SECTION("commutative vertices") { run_top<tree<atl::commutative_fold_t, false, false>>(); }
	SECTION("commutative lazy vertices") { run_top<tree<atl::commutative_fold_t, true, false>>(); }
	SECTION("void reverse edges") { run_top<tree<void, false, true>>(); }
	SECTION("void reverse lazy edges") { run_top<tree<void, true, true>>(); }
	SECTION("callable reverse edges") { run_top<tree<reverse_words, false, true>>(); }
	SECTION("callable reverse lazy edges") { run_top<tree<reverse_words, true, true>>(); }
	SECTION("commutative edges") { run_top<tree<atl::commutative_fold_t, false, true>>(); }
	SECTION("commutative lazy edges") { run_top<tree<atl::commutative_fold_t, true, true>>(); }
}

TEST_CASE("top_tree: failed storage or policy copy preserves destination", "[top_tree][allocations][regression]") {
	SECTION("vertices") { allocation_top<tree<void, false, false>>(); }
	SECTION("lazy vertices") { allocation_top<tree<reverse_words, true, false>>(); }
	SECTION("edges") { allocation_top<tree<reverse_words, false, true>>(); }
	SECTION("lazy edges") { allocation_top<tree<atl::commutative_fold_t, true, true>>(); }
}

namespace {
	using sum_model = forest<additive>;
	template<typename S>
	inline constexpr bool extremes = requires(S &s) { s.path_min(0, 0); };

	template<typename S>
	void verify_sums(S &s, sum_model const &m) {
		REQUIRE(s.size() == m.size());
		for (id v = 0; v < m.size(); ++v) {
			REQUIRE(s.at(v) == m.vertices[v]);
			REQUIRE(s.at_vertex(v) == m.vertices[v]);
			auto all = m.side(v, none), sub = m.side(v, m.parent(v));
			REQUIRE(s.component_sum(v) == m.fold_vertices(all));
			REQUIRE(s.component_size(v) == all.size());
			REQUIRE(s.component_fold(v).total().count == all.size());
			REQUIRE(s.subtree_sum(v) == m.fold_vertices(sub));
			REQUIRE(s.subtree_size(v) == sub.size());
			REQUIRE(s.subtree_fold(v).total().sum == m.fold_vertices(sub));
			auto minmax = [&](auto const &list) {
				long long lo = m.vertices[list[0]], hi = lo;
				for (auto w : list) {
					lo = std::min(lo, static_cast<long long>(m.vertices[w]));
					hi = std::max(hi, static_cast<long long>(m.vertices[w]));
				}
				return std::pair(lo, hi);
			};
			if constexpr (extremes<S>) {
				auto [lo, hi] = minmax(all);
				REQUIRE(s.component_min(v) == lo);
				REQUIRE(s.component_max(v) == hi);
				auto [slo, shi] = minmax(sub);
				REQUIRE(s.subtree_min(v) == slo);
				REQUIRE(s.subtree_max(v) == shi);
			}
			for (auto p : m.adjacent[v]) {
				auto side = m.side(v, p);
				REQUIRE(s.subtree_sum(v, p) == m.fold_vertices(side));
				REQUIRE(s.subtree_size(v, p) == side.size());
				if constexpr (extremes<S>) {
					auto [lo, hi] = minmax(side);
					REQUIRE(s.subtree_min(v, p) == lo);
					REQUIRE(s.subtree_max(v, p) == hi);
				}
			}
			REQUIRE(s.root(v) == m.roots[v]);
		}
	}

	template<typename S>
	void run_sums() {
		S s(1);
		sum_model m(1);
		atl_test::fuzz::sequence([&](auto &random, std::uint64_t step) {
			if (step % 23 == 0) {
				id n = static_cast<id>((step / 23) % 13 + 1);
				if (n == 13) n = 32;
				s = S(n);
				m = sum_model(n);
				for (id v = 0; v < n; ++v) s.set(v, m.vertices[v] = m.algebra.sample(random));
				assign(s, m, random);
			}
			auto u = static_cast<id>(random() % m.size()), v = static_cast<id>(random() % m.size());
			auto op = random() % 13;
			INFO("ready-made operation=" << op << " u=" << u << " v=" << v);
			auto value = m.algebra.sample(random);
			if (op == 0) {
				s.make_root(u);
				m.make_root(u);
			} else if (op < 3 && !m.connected(u, v)) {
				s.link(u, v);
				m.link(u, v, 0, false);
			} else if (op == 3 && !m.adjacent[u].empty()) {
				v = *m.adjacent[u].begin();
				s.cut(v, u);
				m.cut(v, u, false);
			} else if (op == 4 && m.parent(u) != none) {
				auto p = m.parent(u);
				s.cut_from_parent(u);
				m.cut(u, p, false);
			} else if (op == 5) {
				s.set_vertex(u, value);
				m.vertices[u] = value;
			} else if (op == 6) {
				s.update(u, [&](auto old) { REQUIRE(old == m.vertices[u]); REQUIRE(s.component_sum(u) == m.fold_vertices(m.side(u, none))); return value; });
				m.vertices[u] = value;
			} else if (op >= 7 && op <= 10) {
				auto p = m.adjacent[u].empty() ? none : *std::next(m.adjacent[u].begin(), static_cast<std::ptrdiff_t>(random() % m.adjacent[u].size()));
				auto region = op == 7 ? m.path(u, v) : m.side(u, op == 8 ? m.parent(u) : op == 9 ? p
																								 : none);
				if (!region.empty()) {
					for (unsigned repeat = 0; repeat < 3; ++repeat) {
						value = m.algebra.sample(random);
						bool assign_value = false;
						if constexpr (extremes<S>) assign_value = random() % 2;
						if constexpr (extremes<S>) {
							if (assign_value) {
								if (op == 7)
									s.path_assign(u, v, value);
								else if (op == 8)
									s.subtree_assign(u, value);
								else if (op == 9 && p != none)
									s.subtree_assign(u, p, value);
								else
									s.component_apply(u, tc::extremes_tag<long long>::assign_of(value));
							}
						}
						if (!assign_value) {
							if (op == 7)
								s.path_add(u, v, value);
							else if (op == 8)
								s.subtree_add(u, value);
							else if (op == 9 && p != none)
								s.subtree_add(u, p, value);
							else
								s.component_apply(u, S::tag_type::add_of(value));
						}
						for (auto w : region) m.vertices[w] = assign_value ? value : m.vertices[w] + value;
					}
				}
			} else if (op == 11) {
				transfers(s, m, random(), [](id n) { return S(n); }, verify_sums<S>);
			}
			verify_sums(s, m);
			rooted_check(s, m, u, v);
			if (m.connected(u, v)) {
				auto path = m.path(u, v);
				REQUIRE(s.path_sum(u, v) == m.fold_vertices(path));
				REQUIRE(s.fold(u, v).spine.count == path.size());
				if constexpr (extremes<S>) {
					long long lo = m.vertices[u], hi = lo;
					for (auto w : path) {
						lo = std::min(lo, static_cast<long long>(m.vertices[w]));
						hi = std::max(hi, static_cast<long long>(m.vertices[w]));
					}
					REQUIRE(s.path_min(u, v) == lo);
					REQUIRE(s.path_max(u, v) == hi);
				}
			}
		},
								 310);
	}

	long long length(sum_model const &m, id u, id v) {
		auto path = m.path(u, v);
		long long result = 0;
		for (std::size_t i = 1; i < path.size(); ++i) result += m.weights[m.edge(path[i - 1], path[i])];
		return result;
	}

	void check_diameter(tc::diameter_path<long long> const &c, sum_model const &m, std::vector<id> const &region, id top, id bottom) {
		long long diameter = 0, from_top = 0, from_bottom = 0;
		for (auto a : region) {
			from_top = std::max(from_top, length(m, top, a));
			from_bottom = std::max(from_bottom, length(m, bottom, a));
			for (auto b : region) diameter = std::max(diameter, length(m, a, b));
		}
		auto contains = [&](id v) { return std::find(region.begin(), region.end(), v) != region.end(); };
		REQUIRE(c.length == length(m, top, bottom));
		REQUIRE(c.diameter.length == diameter);
		REQUIRE(contains(c.diameter.first));
		REQUIRE(contains(c.diameter.second));
		REQUIRE(length(m, c.diameter.first, c.diameter.second) == diameter);
		REQUIRE(c.from_top.distance == from_top);
		REQUIRE(contains(c.from_top.vertex));
		REQUIRE(length(m, top, c.from_top.vertex) == from_top);
		REQUIRE(c.from_bottom.distance == from_bottom);
		REQUIRE(contains(c.from_bottom.vertex));
		REQUIRE(length(m, bottom, c.from_bottom.vertex) == from_bottom);
	}

	void check_marked(tc::marked_path<long long> const &c, sum_model const &m, std::vector<id> const &region, id top, id bottom) {
		long long top_sum = 0, bottom_sum = 0;
		id count = 0;
		for (auto a : region)
			if (m.vertices[a]) {
				++count;
				top_sum += length(m, top, a);
				bottom_sum += length(m, bottom, a);
			}
		REQUIRE(c.length == length(m, top, bottom));
		REQUIRE(c.count == count);
		REQUIRE(c.top_sum == top_sum);
		REQUIRE(c.bottom_sum == bottom_sum);
	}

	using diameter_tree = atl::diameter_top_tree<long long>;
	using marked_tree = atl::marked_distance_top_tree<long long>;

	diameter_tree make_diameter(id n) {
		std::vector<tc::diameter_value<long long>> values;
		for (id v = 0; v < n; ++v) values.push_back(tc::diameter_value<long long>::of_vertex(v));
		return diameter_tree(std::move(values));
	}

	void verify_diameter(diameter_tree &s, sum_model const &m) {
		for (id v = 0; v < m.size(); ++v) {
			auto region = m.side(v, none);
			auto c = s.component_fold(v);
			check_diameter(c, m, region, m.roots[v], v);
			REQUIRE(s.diameter(v) == c.diameter.length);
			auto [a, b] = s.diameter_endpoints(v);
			REQUIRE(a < m.size());
			REQUIRE(b < m.size());
			REQUIRE(m.connected(a, v));
			REQUIRE(m.connected(b, v));
			REQUIRE(length(m, a, b) == c.diameter.length);
			auto far = s.farthest(v);
			REQUIRE(far.vertex < m.size());
			REQUIRE(m.connected(v, far.vertex));
			REQUIRE(far.distance == c.from_bottom.distance);
			REQUIRE(length(m, v, far.vertex) == far.distance);
			REQUIRE(s.eccentricity(v) == far.distance);
			check_diameter(s.subtree_fold(v), m, m.side(v, m.parent(v)), v, v);
			for (auto p : m.adjacent[v]) check_diameter(s.subtree_fold(v, p), m, m.side(v, p), v, v);
			REQUIRE(s.root(v) == m.roots[v]);
		}
	}

	void verify_marked(marked_tree &s, sum_model const &m) {
		for (id v = 0; v < m.size(); ++v) {
			auto c = s.component_fold(v);
			check_marked(c, m, m.side(v, none), m.roots[v], v);
			REQUIRE(s.marked_distance_sum(v) == c.bottom_sum);
			REQUIRE(s.marked_count(v) == c.count);
			REQUIRE(s.is_marked(v) == bool(m.vertices[v]));
			check_marked(s.subtree_fold(v), m, m.side(v, m.parent(v)), v, v);
			for (auto p : m.adjacent[v]) check_marked(s.subtree_fold(v, p), m, m.side(v, p), v, v);
			REQUIRE(s.root(v) == m.roots[v]);
		}
	}

	void run_distances() {
		auto d = make_diameter(1);
		marked_tree s(1);
		sum_model m(1);
		atl_test::fuzz::sequence([&](auto &random, std::uint64_t step) {
			if (step % 19 == 0) {
				id n = static_cast<id>((step / 19) % 13 + 1);
				if (n == 13) n = 20;
				d = make_diameter(n);
				s = marked_tree(n);
				m = sum_model(n);
				std::vector<id> parents(n, none);
				std::vector<long long> weights(n);
				for (id v = 1; v < n; ++v)
					if (random() % 4) {
						parents[v] = static_cast<id>(random() % v);
						weights[v] = static_cast<long long>(random() % 10);
						m.link(v, parents[v], weights[v], true);
					}
				d.assign_parents(parents, weights);
				s.assign_parents(parents, weights);
			}
			auto u = static_cast<id>(random() % m.size()), v = static_cast<id>(random() % m.size());
			auto op = random() % 9;
			INFO("distance operation=" << op << " u=" << u << " v=" << v);
			if (op == 0) {
				d.make_root(u);
				s.make_root(u);
				m.make_root(u);
			} else if (op < 3 && !m.connected(u, v)) {
				auto w = static_cast<long long>(random() % 10);
				auto e = m.link(u, v, w, true);
				REQUIRE(d.link(u, v, w) == e);
				REQUIRE(s.link(u, v, w) == e);
			} else if (op == 3 || op == 4) {
				if (!m.adjacent[u].empty()) {
					v = *m.adjacent[u].begin();
					if (op == 3) {
						d.cut(u, v);
						s.cut(v, u);
					} else {
						d.cut(m.edge(u, v));
						s.cut(m.edge(u, v));
					}
					m.cut(u, v, true);
				}
			} else if (op == 5 && !m.adjacent[u].empty()) {
				auto e = m.edge(u, *m.adjacent[u].begin());
				auto w = static_cast<long long>(random() % 10);
				d.update(e, [&](auto old) { REQUIRE(old.length == m.weights[e]); REQUIRE(d.root(u) == m.roots[u]); return tc::diameter_value<long long>(w); });
				s.set(e, tc::marked_value<long long>(w));
				m.weights[e] = w;
			} else if (op == 6) {
				m.vertices[u] = random() % 2;
				s.set_marked(u, m.vertices[u]);
			} else if (op == 7) {
				transfers(d, m, random(), make_diameter, verify_diameter);
				transfers(s, m, random(), [](id n) { return marked_tree(n); }, verify_marked);
			} else if (op == 8 && m.parent(u) != none) {
				auto p = m.parent(u);
				d.cut_from_parent(u);
				s.cut_from_parent(u);
				m.cut(u, p, true);
			}
			verify_diameter(d, m);
			verify_marked(s, m);
			rooted_check(d, m, u, v);
			rooted_check(s, m, v, u);
			if (m.connected(u, v)) {
				check_diameter(d.fold(u, v), m, m.side(u, none), u, v);
				check_marked(s.fold(u, v), m, m.side(u, none), u, v);
				REQUIRE(d.path_length(u, v) == length(m, u, v));
			}
			std::size_t count = 0;
			for (id e = 0; e < m.endpoints.size(); ++e)
				if (m.endpoints[e].first != none) {
					++count;
					REQUIRE(d.at(e).length == m.weights[e]);
					REQUIRE(s.at(e).length == m.weights[e]);
				}
			REQUIRE(d.edge_count() == count);
			REQUIRE(s.edge_count() == count);
			for (id a = 0; a < m.size(); ++a)
				for (id b = 0; b < m.size(); ++b) {
					REQUIRE(d.edge(a, b) == m.edge(a, b));
					REQUIRE(s.edge(a, b) == m.edge(a, b));
				}
		},
								 250);
	}
}

TEST_CASE("top_tree: ready-made sums and extrema against forest walks", "[top_tree][fuzz]") {
	SECTION("sum") { run_sums<atl::sum_top_tree<long long>>(); }
	SECTION("extremes") { run_sums<atl::extremes_top_tree<long long>>(); }
}

TEST_CASE("top_tree: diameter and marked distances under reroots and weight changes", "[top_tree][fuzz]") { run_distances(); }

TEST_CASE("top_tree: cut edges disappear and freed ids replace pending values", "[top_tree][fuzz]") {
	using S = tree<reverse_words, true, true>;
	auto s = make_top<S>(5);
	auto first = s.link(0, 1, word{2, 1});
	auto second = s.link(2, 3, word{3, 1});
	s.apply(0, 1, affine{2, 1});
	s.cut(first);
	s.cut(3, 2);
	REQUIRE(s.edge(0, 1) == none);
	REQUIRE(s.edge(1, 0) == none);
	REQUIRE(s.edge(2, 3) == none);
	REQUIRE(s.edge_count() == 0);
	REQUIRE(s.link(1, 2, word{9, 1}) == second);
	REQUIRE(s.link(3, 4, word{8, 1}) == first);
	REQUIRE(s.at(second) == word{9, 1});
	REQUIRE(s.at(first) == word{8, 1});
	REQUIRE(s.fold(3, 4).down == word{8, 1});
	REQUIRE(s.edge_count() == 2);
}
