#include <atl/ds/euler_tour_tree.hpp>
#include "../dynamic_tree_fuzz_support.hpp"

namespace {
	using namespace atl_test::dynamic_tree_fuzz;
	using model = forest<words<false>>;

	template<typename S>
	inline constexpr bool lazy = requires(S &s) { s.component_apply(0, affine{}); };

	template<typename S>
	S make_tree(id n) {
		if constexpr (!has_values<S>)
			return S(n);
		else if constexpr (lazy<S>)
			return S(n, word{}, affine{}, word_op<false>{}, word_mapping<false>{}, affine_compose{});
		else
			return S(n, word{}, word_op<false>{});
	}

	template<typename S>
	void verify(S &s, model const &m) {
		REQUIRE(s.size() == m.size());
		REQUIRE(s.empty() == (m.size() == 0));
		for (id u = 0; u < m.size(); ++u) {
			INFO("vertex=" << u);
			REQUIRE(s.component_size(u) == m.side(u, none).size());
			for (id v = 0; v < m.size(); ++v) REQUIRE(s.connected(u, v) == m.connected(u, v));
			if constexpr (has_values<S>) {
				REQUIRE(s.at(u) == m.vertices[u]);
				REQUIRE(s.component_fold(u) == m.fold_vertices(m.side(u, none)));
				for (auto p : m.adjacent[u]) REQUIRE(s.subtree_fold(u, p) == m.fold_vertices(m.side(u, p)));
			}
		}
	}

	template<typename S>
	void run_tours() {
		auto s = make_tree<S>(1);
		model m(1);
		atl_test::fuzz::sequence([&](auto &random, std::uint64_t step) {
			if (step % 71 == 0) {
				id n = static_cast<id>((step / 71) % 13 + 1);
				if (n == 13) n = 36;
				s = make_tree<S>(n);
				m = model(n);
				if constexpr (has_values<S>)
					for (id v = 0; v < n; ++v) s.set(v, m.vertices[v] = m.algebra.sample(random));
				if (step % 142 == 0) assign(s, m, random);
			}
			auto u = static_cast<id>(random() % m.size()), v = static_cast<id>(random() % m.size());
			auto op = random() % 10;
			INFO("operation=" << op << " u=" << u << " v=" << v);
			if (op < 3 && !m.connected(u, v)) {
				s.link(u, v);
				m.link(u, v, {}, false);
			} else if (op < 5 && !m.adjacent[u].empty()) {
				v = *std::next(m.adjacent[u].begin(), static_cast<std::ptrdiff_t>(random() % m.adjacent[u].size()));
				s.cut(u, v);
				m.cut(u, v, false);
			} else if (op == 5) {
				if constexpr (has_values<S>) {
					auto next = m.algebra.sample(random);
					if (random() % 2)
						s.set(u, next);
					else
						s.update(u, [&](word old) {
							REQUIRE(old == m.vertices[u]);
							REQUIRE(s.component_fold(u) == m.fold_vertices(m.side(u, none)));
							if (!m.adjacent[u].empty()) {
								auto p = *m.adjacent[u].begin();
								REQUIRE(s.subtree_fold(u, p) == m.fold_vertices(m.side(u, p)));
							}
							return next;
						});
					m.vertices[u] = next;
				}
			} else if (op == 6 || op == 7) {
				if constexpr (lazy<S>) {
					auto p = op == 6 || m.adjacent[u].empty() ? none : *std::next(m.adjacent[u].begin(), static_cast<std::ptrdiff_t>(random() % m.adjacent[u].size()));
					for (unsigned repeat = 0; repeat < 3; ++repeat) {
						affine f{static_cast<int>(random() % 5), static_cast<int>(random() % 97)};
						if (p == none)
							s.component_apply(u, f);
						else
							s.subtree_apply(u, p, f);
						for (auto w : m.side(u, p)) m.vertices[w] = m.algebra.mapped(f, m.vertices[w]);
					}
				}
			} else if (op == 8) {
				transfers(s, m, random(), make_tree<S>, verify<S>);
			} else if (op == 9) {
				for (id a = 0; a < m.size(); ++a)
					while (!m.adjacent[a].empty()) {
						auto b = *m.adjacent[a].begin();
						s.cut(a, b);
						m.cut(a, b, false);
					}
				assign(s, m, random);
			}
			verify(s, m);
		});
	}

	using plain = atl::euler_tour_tree<word, word_op<false>>;
	using tagged = atl::euler_tour_tree<word, word_op<false>, affine, word_mapping<false>, affine_compose>;

	template<typename S>
	void allocation_tests() {
		auto state = [](id n) {
			auto s = make_tree<S>(n);
			model m(n);
			for (id v = 0; v < n; ++v) {
				if constexpr (has_values<S>) s.set(v, m.vertices[v] = {static_cast<int>(v + 1), 1});
				if (v) {
					s.link(v, v - 1);
					m.link(v, v - 1, {}, false);
				}
			}
			if constexpr (lazy<S>) {
				for (auto f : {affine{2, 3}, affine{3, 5}}) {
					s.component_apply(0, f);
					for (auto &x : m.vertices) x = m.algebra.mapped(f, x);
				}
			}
			return std::pair(std::move(s), std::move(m));
		};
		std::vector<id> parents{none, 0, 1, 2, 3, 4, 5, 6};
		allocation_contracts(make_tree<S>, state, verify<S>, [&](auto &s) { s.assign_parents(parents); }, [](auto &s) { s.link(0, 1); }, [](auto &s) { s.cut(4, 3); });
	}
}

TEST_CASE("euler_tour_tree: differential components and both edge sides", "[euler_tour_tree][fuzz]") {
	SECTION("structure") { run_tours<atl::euler_tour_tree<>>(); }
	SECTION("commutative values") { run_tours<plain>(); }
	SECTION("affine lazy values") { run_tours<tagged>(); }
}

TEST_CASE("euler_tour_tree: failed storage or policy copy preserves destination", "[euler_tour_tree][allocations][regression]") {
	SECTION("structure") { allocation_tests<atl::euler_tour_tree<>>(); }
	SECTION("values") { allocation_tests<plain>(); }
	SECTION("lazy values") { allocation_tests<tagged>(); }
}
