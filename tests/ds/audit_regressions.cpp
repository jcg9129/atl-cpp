#include <atl/ds/binary_indexed_tree.hpp>
#include <atl/ds/coordinate_compression.hpp>
#include <atl/ds/dual_segment_tree.hpp>
#include <atl/ds/dynamic_lazy_segment_tree.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/meldable_heap_forest.hpp>
#include <atl/ds/persistent_lazy_segment_tree.hpp>
#include <atl/ds/segment_tree_beats.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>
#include "move_probe.hpp"

namespace {
	template<typename Compression>
	constexpr bool boolean_coordinates_are_valid() {
		Compression c(atl::sorted_unique, std::vector<bool>{false, true});
		return !c[0] && c[1];
	}

	template<typename Compression>
	concept safe_boolean_coordinates = requires {
		typename std::enable_if_t<boolean_coordinates_are_valid<Compression>()>;
	};

	struct coordinate_order {
		bool descending = false; ///< Whether larger coordinates precede smaller ones.

		constexpr bool operator()(int a, int b) const { return descending ? a > b : a < b; }
	};

	constexpr auto maximum = [](int a, int b) { return a < b ? b : a; };
	constexpr auto twos = [](std::size_t width) { return width ? 2 : 0; };
}

TEST_CASE("audit: Boolean coordinate access is valid in constant evaluation", "[audit][coordinate_compression]") {
	STATIC_REQUIRE(safe_boolean_coordinates<atl::coordinate_compression<bool>>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::declval<atl::coordinate_compression<int> const &>()[0]), int const &>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::declval<atl::coordinate_compression<bool> const &>()[0]),
								  std::vector<bool>::const_reference>);
	atl::coordinate_compression<bool> c(atl::sorted_unique, std::vector<bool>{false, true});
	REQUIRE_FALSE(c[0]);
	REQUIRE(c[1]);
}

TEST_CASE("audit: copying coordinates preserves comparator state", "[audit][coordinate_compression]") {
	using compression = atl::coordinate_compression<int, coordinate_order>;
	compression a(std::vector{1, 2, 3}, std::identity{}, coordinate_order{true});
	compression b(a);
	compression const &source = a;
	compression c(source);
	auto deduced = atl::coordinate_compression(a);
	for (std::size_t i = 0; i < a.size(); ++i) {
		REQUIRE(b[i] == a[i]);
		REQUIRE(c[i] == a[i]);
		REQUIRE(deduced[i] == a[i]);
	}
	REQUIRE(b.rank(3) == a.rank(3));
	REQUIRE(c.rank(3) == a.rank(3));
	REQUIRE(deduced.rank(3) == a.rank(3));
	compression rebuilt(a, std::identity{}, coordinate_order{});
	REQUIRE(rebuilt[0] == 1);
	REQUIRE(rebuilt.rank(3) == 2);
}

namespace {
	struct const_member_order {
		bool const descending; ///< Order direction; no default member initializer.

		constexpr bool operator()(int a, int b) const { return descending ? a > b : a < b; }
	};
}

TEST_CASE("audit: one-argument coordinate construction accepts value-initializable comparators", "[audit][coordinate_compression]") {
	using C = atl::coordinate_compression<int, const_member_order>;
	std::array values{2, 1};
	STATIC_REQUIRE(requires { C(values); });
	C const c(values);
	REQUIRE(c[0] == 1);
}

TEST_CASE("audit: singleton size_t Fenwick input contains values", "[audit][binary_indexed_tree]") {
	std::array<std::size_t, 1> a{7};
	auto b = atl::make_binary_indexed_tree_from(a);
	REQUIRE(b.size() == 1);
	REQUIRE(b.prefix_fold(1) == 7);
	auto explicit_identity = atl::make_binary_indexed_tree_from<std::multiplies<>>(std::size_t(1), a);
	REQUIRE(explicit_identity.size() == 1);
	REQUIRE(explicit_identity.prefix_fold(1) == 7);
	auto temporary = atl::make_binary_indexed_tree_from(std::array<std::size_t, 1>{7});
	REQUIRE(temporary.size() == 1);
	REQUIRE(temporary.prefix_fold(1) == 7);
	// Direct construction still treats this type as a shape.
	atl::binary_indexed_tree<std::size_t> shaped(a);
	REQUIRE(shaped.size() == 7);
	REQUIRE(shaped.prefix_fold(7) == 0);
}

TEST_CASE("audit: lazy range tags may alias the whole fold", "[audit][lazy_segment_tree][dynamic_lazy_segment_tree]") {
	auto add = std::plus<int>{};
	atl::lazy_segment_tree a(std::array{2, 2}, 0, 0, maximum, add, add);
	atl::dynamic_lazy_segment_tree b(2, 0, 0, maximum, add, add, twos);
	a.apply(0, 2, a.fold());
	b.apply(0, 2, b.fold());
	REQUIRE(a.fold() == 4);
	REQUIRE(b.fold() == 4);
	for (std::size_t i = 0; i < 2; ++i) {
		REQUIRE(a.at(i) == 4);
		REQUIRE(b.at(i) == 4);
	}
}

TEST_CASE("audit: lazy point and partial range updates snapshot tags before propagation", "[audit][lazy_segment_tree][dynamic_lazy_segment_tree]") {
	auto add = std::plus<int>{};
	atl::lazy_segment_tree a(std::array{2, 2, 2, 2}, 0, 0, maximum, add, add);
	atl::dynamic_lazy_segment_tree b(4, 0, 0, maximum, add, add, twos);
	SECTION("partial range materializes dynamic nodes") {
		a.apply(1, 4, a.fold());
		b.apply(1, 4, b.fold());
		REQUIRE(a.at(0) == 2);
		REQUIRE(b.at(0) == 2);
		for (std::size_t i = 1; i < 4; ++i) {
			REQUIRE(a.at(i) == 4);
			REQUIRE(b.at(i) == 4);
		}
	}
	SECTION("point materializes dynamic nodes") {
		a.apply(0, a.fold());
		b.apply(0, b.fold());
		REQUIRE(a.at(0) == 4);
		REQUIRE(b.at(0) == 4);
		REQUIRE(a.at(1) == 2);
		REQUIRE(b.at(1) == 2);
	}
	SECTION("point tag aliases the accessed leaf") {
		a.apply(0, 4, 3);
		a.apply(0, a.at(0));
		REQUIRE(a.at(0) == 10);
		REQUIRE(a.at(1) == 5);
	}
}

TEST_CASE("audit: lazy sum trees accept their fold as a multiplier", "[audit][lazy_segment_tree][dynamic_lazy_segment_tree]") {
	auto sum = std::plus<int>{};
	auto multiply = std::multiplies<int>{};
	atl::lazy_segment_tree a(std::array{2, 3}, 0, 1, sum, multiply, multiply);
	auto fill = [](std::size_t lo, std::size_t hi) { return (lo == 0 ? 2 : 0) + (hi == 2 ? 3 : 0); };
	atl::dynamic_lazy_segment_tree b(2, 0, 1, sum, multiply, multiply, fill);
	a.apply(0, 2, a.fold());
	b.apply(0, 2, b.fold());
	REQUIRE(a.fold() == 25);
	REQUIRE(b.fold() == 25);
	REQUIRE(a.at(0) == 10);
	REQUIRE(b.at(0) == 10);
	REQUIRE(a.at(1) == 15);
	REQUIRE(b.at(1) == 15);
}

TEST_CASE("audit: dynamic leaves never compose pending tags", "[audit][dynamic_lazy_segment_tree]") {
	bool obsolete = false;
	auto compose = [&](int f, int g) {
		if (f == 1 && g == 100) obsolete = true;
		return f + g;
	};
	auto fill = [](std::size_t) { return 0; };
	atl::dynamic_lazy_segment_tree t(1, 0, 0, maximum, std::plus<int>{}, compose, fill);
	t.apply(0, 1, 100);
	t.set(0, 0);
	t.apply(0, 1, 1);
	REQUIRE(t.at(0) == 1);
	REQUIRE_FALSE(obsolete);
}

TEST_CASE("audit: dynamic apply and set do not overflow obsolete leaf tags", "[audit][dynamic_lazy_segment_tree]") {
	auto const n = GENERATE(std::size_t(1), std::size_t(2), std::size_t(3), std::size_t(7));
	auto fill = [](std::size_t) { return 0; };
	atl::dynamic_lazy_segment_tree t(n, 0, 0, maximum, std::plus<int>{}, std::plus<int>{}, fill);
	for (int iteration = 0; iteration < 16; ++iteration) {
		t.apply(0, n, (std::numeric_limits<int>::max)());
		for (std::size_t i = 0; i < n; ++i) {
			REQUIRE(t.at(i) == (std::numeric_limits<int>::max)());
			t.set(i, 0);
			t.apply(i, i + 1, 1);
			t.apply(i, 1);
			REQUIRE(t.at(i) == 2);
			t.set(i, 0);
		}
		REQUIRE(t.fold() == 0);
	}
}

TEST_CASE("audit: beats updates snapshot aliased tags", "[audit][segment_tree_beats]") {
	auto mapping = [](unsigned f, unsigned &s) {
		s *= f;
		return true;
	};
	atl::segment_tree_beats t(std::array{2u, 3u}, 0u, 1u, std::plus<>{}, mapping, std::multiplies<>{});
	t.apply(0, 2, t.fold());
	REQUIRE(t.fold() == 25);
	REQUIRE(t.at(0) == 10);
	REQUIRE(t.at(1) == 15);
}

TEST_CASE("audit: beats point tags survive propagation and in-place mapping", "[audit][segment_tree_beats]") {
	auto mapping = [](unsigned const &f, unsigned &s) {
		s += f;
		s += f;
		return true;
	};
	atl::segment_tree_beats t(std::array{2u, 3u}, 0u, 0u, [](unsigned a, unsigned b) { return a < b ? b : a; }, mapping, std::plus<>{});
	t.apply(0, 2, 1u);
	t.apply(0, t.at(0));
	REQUIRE(t.at(0) == 12);
	REQUIRE(t.at(1) == 5);
}

TEST_CASE("audit: heap shifts may alias the top value", "[audit][meldable_heap_forest]") {
	atl::meldable_heap_forest<int, std::less<>, int> h(1);
	h.push(0, 5);
	h.push(0, 1);
	h.add_to_all(0, h.top(0));
	REQUIRE(h.pop(0) == 10);
	REQUIRE(h.pop(0) == 6);
}

TEST_CASE("audit: related lazy tree updates preserve ordinary calls", "[audit][dual_segment_tree][persistent_lazy_segment_tree]") {
	auto add = std::plus<int>{};
	atl::dual_segment_tree dual(std::array{2, 2}, 0, add, add);
	dual.apply(0, 2, dual.at(0));
	dual.apply(1, dual.at(0));
	REQUIRE(dual.at(0) == 4);
	REQUIRE(dual.at(1) == 8);
	atl::persistent_lazy_segment_tree persistent(std::array{2, 2}, 0, 0, maximum, add, add);
	auto changed = persistent.apply(0, 2, persistent.fold());
	REQUIRE(persistent.at(0) == 2);
	REQUIRE(changed.at(0) == 4);
	auto consumed = std::move(changed).apply(0, 2, changed.fold());
	REQUIRE(consumed.at(0) == 8);
}

TEST_CASE("audit: heap shift snapshots survive moving the root value", "[audit][meldable_heap_forest]") {
	using probe = atl_test::move_probe;
	auto less = [](probe const &a, probe const &b) { return a.v < b.v; };
	auto mapping = [](probe const &f, probe x) {
		x.v += f.v;
		return x;
	};
	auto compose = [](probe const &f, probe const &g) { return probe(f.v + g.v); };
	atl::meldable_heap_forest<probe, decltype(less), probe, decltype(mapping), decltype(compose)> h(1);
	h.push(0, probe(5));
	h.push(0, probe(1));
	h.add_to_all(0, h.top(0));
	REQUIRE(h.pop(0).v == 10);
	REQUIRE(h.pop(0).v == 6);
}

TEST_CASE("audit: public tag snapshots add exactly one copy", "[audit][lazy_segment_tree][dynamic_lazy_segment_tree][segment_tree_beats][dual_segment_tree][meldable_heap_forest]") {
	using probe = atl_test::move_probe;
	auto mapping = [](probe const &f, int x) { return x + f.v; };
	auto compose = [](probe const &f, probe const &g) { return probe(f.v + g.v); };
	probe const tag(probe::sentinel);
	SECTION("lazy segment tree") {
		atl::lazy_segment_tree t(std::array{2, 2}, 0, probe(0), maximum, mapping, compose);
		probe::reset();
		t.apply(0, 2, tag);
		REQUIRE(probe::sentinel_copies == 1);
		REQUIRE(t.fold() == probe::sentinel + 2);
	}
	SECTION("dynamic lazy segment tree") {
		atl::dynamic_lazy_segment_tree t(2, 0, probe(0), maximum, mapping, compose, twos);
		std::size_t const nodes = t.node_count();
		probe::reset();
		t.apply(0, 2, tag);
		REQUIRE(probe::sentinel_copies == 1);
		REQUIRE(t.node_count() == nodes);
		REQUIRE(t.fold() == probe::sentinel + 2);
	}
	SECTION("segment tree beats") {
		auto in_place = [](probe const &f, int &x) { x += f.v; return true; };
		atl::segment_tree_beats t(std::array{2, 2}, 0, probe(0), maximum, in_place, compose);
		probe::reset();
		t.apply(0, 2, tag);
		REQUIRE(probe::sentinel_copies == 1);
		REQUIRE(t.fold() == probe::sentinel + 2);
	}
	SECTION("dual segment tree") {
		atl::dual_segment_tree t(std::array{2, 2}, probe(0), mapping, compose);
		probe::reset();
		t.apply(0, 2, tag);
		REQUIRE(probe::sentinel_copies == 1);
		REQUIRE(t.at(0) == probe::sentinel + 2);
	}
	SECTION("meldable heap") {
		atl::meldable_heap_forest<int, std::less<>, probe, decltype(mapping), decltype(compose)> h(1);
		h.push(0, 2);
		h.push(0, 1);
		probe::reset();
		h.add_to_all(0, tag);
		REQUIRE(probe::sentinel_copies == 1);
		REQUIRE(h.top(0) == probe::sentinel + 2);
	}
}
