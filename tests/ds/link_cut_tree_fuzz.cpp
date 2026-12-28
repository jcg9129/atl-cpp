#include <atl/ds/link_cut_tree.hpp>
#include "../link_cut_fuzz_support.hpp"

using namespace atl_test::link_cut_fuzz;

template<bool Ordered, bool Lazy, bool Edges>
using tree = atl::link_cut_tree<word, word_op<Ordered>, std::conditional_t<Lazy, affine, void>,
								std::conditional_t<Lazy, word_mapping<Ordered>, void>, std::conditional_t<Lazy, affine_compose, void>,
								std::conditional_t<Ordered, void, atl::commutative_fold_t>, std::conditional_t<Edges, atl::edge_values_t, void>>;

TEST_CASE("link_cut_tree: replayable differential tiers and transfers", "[link_cut_tree][fuzz]") {
	SECTION("structure") { run<atl::link_cut_tree<>>(); }
	SECTION("ordered vertices") { run<tree<true, false, false>>(); }
	SECTION("ordered lazy vertices") { run<tree<true, true, false>>(); }
	SECTION("commutative vertices") { run<tree<false, false, false>, words<false>>(); }
	SECTION("commutative lazy vertices") { run<tree<false, true, false>, words<false>>(); }
	SECTION("ordered edges") { run<tree<true, false, true>>(); }
	SECTION("ordered lazy edges") { run<tree<true, true, true>>(); }
	SECTION("commutative edges") { run<tree<false, false, true>, words<false>>(); }
	SECTION("commutative lazy edges") { run<tree<false, true, true>, words<false>>(); }
}

TEST_CASE("link_cut_tree: failed storage or policy copy preserves destination", "[link_cut_tree][allocations][regression]") {
	SECTION("structure") { allocations<atl::link_cut_tree<>, words<>>(); }
	SECTION("values") { allocations<tree<true, false, false>, words<>>(); }
	SECTION("lazy values") { allocations<tree<true, true, false>, words<>>(); }
	SECTION("edges") { allocations<tree<true, false, true>, words<>>(); }
	SECTION("lazy edges") { allocations<tree<true, true, true>, words<>>(); }
}

TEST_CASE("link_cut_tree: edge ids reuse the last freed slot and replace its value", "[link_cut_tree][fuzz]") {
	auto s = make<tree<true, true, true>>(5);
	auto first = s.link(0, 1, word{2, 1});
	auto second = s.link(2, 3, word{3, 1});
	s.apply(0, 1, affine{2, 1});
	s.cut(first);
	s.cut(2, 3);
	REQUIRE(s.edge(0, 1) == none);
	REQUIRE(s.edge(3, 2) == none);
	REQUIRE(s.link(1, 2, word{9, 1}) == second);
	REQUIRE(s.link(3, 4, word{8, 1}) == first);
	REQUIRE(s.at(second) == word{9, 1});
	REQUIRE(s.at(first) == word{8, 1});
	REQUIRE(s.fold(3, 4) == word{8, 1});
}

TEST_CASE("link_cut_tree: algebra policies can observe const forest state", "[link_cut_tree][callbacks]") {
	using S = tree<true, true, true>;
	std::function<void()> observe;
	S s(4, word{}, affine{}, word_op<true>{{97, 7}, &observe}, word_mapping<true>{{97, 7}, &observe}, affine_compose{});
	observe = [&] { REQUIRE(s.size() == 4); REQUIRE_FALSE(s.empty()); REQUIRE(s.edge(0, 0) == none); };
	auto e = s.link(0, 1, word{3, 1});
	s.link(1, 2, word{4, 1});
	s.apply(0, 2, affine{2, 3});
	s.update(e, [&](word old) {
		REQUIRE(s.connected(0, 2));
		REQUIRE(s.fold(0, 2) == word{74, 2});
		return word{old.hash + 1, 1};
	});
	REQUIRE(s.at(e) == word{10, 1});
}

namespace {
	struct concatenate {
		std::vector<int> operator()(std::vector<int> const &a, std::vector<int> const &b) const {
			auto result = a;
			result.insert(result.end(), b.begin(), b.end());
			return result;
		}
	};
}

TEST_CASE("link_cut_tree: allocating edge link remains assignable after failure", "[link_cut_tree][allocations]") {
	using S = atl::edge_link_cut_tree<std::vector<int>, concatenate>;
	std::vector<int> const weight{2, 3, 5};
	REQUIRE(atl_test::fuzz::allocation_sweep([] { return S(5, std::vector<int>{}, concatenate{}); },
											 [&](auto &s) { s.link(0, 1, weight); }, [&](auto &s, bool failed) {
			if (!failed) {
				REQUIRE(s.at(s.edge(0, 1)) == weight);
				REQUIRE(s.fold(0, 1) == weight);
				REQUIRE(s.root(0) == 1);
			}
			// Mutations need not roll back. Reassignment must repair the object.
			s = S(3, std::vector<int>{}, concatenate{});
			auto e = s.link(1, 2, weight);
			REQUIRE(s.at(e) == weight);
			REQUIRE(s.edge_count() == 1); })
			> 0);
}
