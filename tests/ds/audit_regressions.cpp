#include <atl/ds/binary_indexed_tree.hpp>
#include <atl/ds/coordinate_compression.hpp>
#include <atl/ds/dual_segment_tree.hpp>
#include <atl/ds/dynamic_lazy_segment_tree.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/link_cut_tree.hpp>
#include <atl/ds/meldable_heap_forest.hpp>
#include <atl/ds/persistent_lazy_segment_tree.hpp>
#include <atl/ds/segment_tree_beats.hpp>
#include <atl/ds/splay_engine.hpp>
#include <atl/ds/subtree_link_cut_tree.hpp>
#include <atl/ds/top_tree.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
#include <limits>
#include <ranges>
#include <sstream>
#include <stdexcept>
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

TEST_CASE("audit: link-cut update callbacks may query the same forest", "[audit][link_cut_tree][subtree_link_cut_tree]") {
	SECTION("subtree totals follow a query that changes preferred paths") {
		atl::subtree_link_cut_tree<int, std::plus<int>, std::negate<int>> t(2, 0);
		t.link(1, 0);
		t.update(1, [&](int old) { return old + static_cast<int>(t.component_size(0)); });
		REQUIRE(t.at(1) == 2);
		REQUIRE(t.subtree_fold(0) == 2);
		REQUIRE(t.subtree_fold(1) == 2);
	}
	SECTION("path totals follow a structural query inside the callback") {
		atl::link_cut_tree<int, std::plus<int>> t(3, 0);
		t.link(1, 0);
		t.link(2, 1);
		t.update(1, [&](int old) { return old + static_cast<int>(t.depth(2)); });
		REQUIRE(t.at(1) == 2);
		REQUIRE(t.fold(0, 2) == 2);
	}
}

namespace {
	using sum_clusters = atl::top_clusters::sum<int>;
	using edge_sum_tree = atl::top_tree<int, sum_clusters::path_type, sum_clusters::point_type, sum_clusters::compress,
										sum_clusters::rake, sum_clusters::add_vertex, sum_clusters::add_edge, sum_clusters::reverse,
										sum_clusters::tag_type, sum_clusters::mapping, sum_clusters::map_path, sum_clusters::map_point,
										sum_clusters::compose, atl::edge_values_t>;
}

TEST_CASE("audit: top-tree update callbacks may query the same forest", "[audit][top_tree]") {
	SECTION("vertex updates and the update_vertex alias") {
		atl::sum_top_tree<int> t(2);
		t.set(0, 1);
		t.set(1, 1);
		t.link(1, 0);
		bool const use_vertex_alias = GENERATE(false, true);
		auto add_parent = [&](int old) { return old + t.at(0); };
		if (use_vertex_alias)
			t.update_vertex(1, add_parent);
		else
			t.update(1, add_parent);
		REQUIRE(t.subtree_sum(0) == 3);
		REQUIRE(t.at(1) == 2);
	}
	SECTION("edge updates and edge-tier vertex updates") {
		edge_sum_tree t(2);
		t.set_vertex(0, 1);
		t.set_vertex(1, 1);
		auto const e = t.link(1, 0, 3);
		bool const update_vertex = GENERATE(false, true);
		auto add_parent = [&](int old) { return old + t.at_vertex(0); };
		if (update_vertex)
			t.update_vertex(1, add_parent);
		else
			t.update(e, add_parent);
		REQUIRE(t.subtree_sum(0) == 6);
		REQUIRE(t.at_vertex(1) == (update_vertex ? 2 : 1));
		REQUIRE(t.at(e) == (update_vertex ? 3 : 4));
	}
}

TEST_CASE("audit: top-tree parent construction settles singleton updates", "[audit][top_tree]") {
	std::array<atl::uint32, 3> const parents{0, 0, 1};
	SECTION("vertex parent array") {
		atl::sum_top_tree<int> t(3);
		t.component_apply(0, atl::top_clusters::sum_tag<int>::add_of(7));
		t.component_apply(1, atl::top_clusters::sum_tag<int>::add_of(3));
		t.make_root(0);
		t.assign_parents(parents);
		REQUIRE(t.at(2) == 0);
		REQUIRE(t.at(1) == 3);
		REQUIRE(t.at(0) == 7);
		REQUIRE(t.component_sum(0) == 10);
		REQUIRE(t.subtree_sum(1) == 3);
	}
	SECTION("weighted parent array") {
		edge_sum_tree t(3);
		t.component_apply(0, atl::top_clusters::sum_tag<int>::add_of(7));
		t.component_apply(1, atl::top_clusters::sum_tag<int>::add_of(3));
		t.make_root(1);
		t.assign_parents(parents, std::array{99, 2, 4});
		REQUIRE(t.at_vertex(2) == 0);
		REQUIRE(t.at_vertex(1) == 3);
		REQUIRE(t.at_vertex(0) == 7);
		REQUIRE(t.at(0) == 2);
		REQUIRE(t.at(1) == 4);
		REQUIRE(t.component_sum(0) == 16);
	}
}

TEST_CASE("audit: weighted parent arrays consume exactly the needed stream entries", "[audit][link_cut_tree][top_tree]") {
	auto const n = GENERATE(atl::uint32(0), atl::uint32(1), atl::uint32(2));
	std::vector<atl::uint32> const parents(n, 0);
	std::istringstream input("10 20 30 40");
	SECTION("edge link-cut tree") {
		atl::edge_link_cut_tree<int, std::plus<int>> t(n, 0);
		t.assign_parents(parents, std::views::istream<int>(input));
		if (n == 2) REQUIRE(t.at(0) == 20);
	}
	SECTION("weighted top tree") {
		atl::diameter_top_tree<int> t(n);
		t.assign_parents(parents, std::views::istream<int>(input));
		if (n == 2) REQUIRE(t.path_length(0, 1) == 20);
	}
	int next = -1;
	input >> next;
	REQUIRE(next == 10 * (static_cast<int>(n) + 1));
}

namespace {
	struct audit_splay_store : atl::sized_splay_links {
		std::array<bool, 8> reversed{}; ///< Pending subtree reversals.
		std::array<int, 8> tags{};		///< Pending subtree additions.
		std::array<int, 8> values{};	///< Node values.
		std::array<int, 8> sums{};		///< Subtree sums.
		atl::uint32 throw_on = 0;		///< Node whose pull throws.

		bool is_splay_root(atl::uint32 x) const {
			atl::uint32 const p = parent(x);
			return p == 0 || (child(p, false) != x && child(p, true) != x);
		}

		void add(atl::uint32 x, int delta) {
			values[x] += delta;
			sums[x] += delta * static_cast<int>(size(x));
			tags[x] += delta;
		}

		void push(atl::uint32 x) {
			if (reversed[x]) std::swap(links[x].child[0], links[x].child[1]);
			for (atl::uint32 const c : links[x].child) {
				if (c == 0) continue;
				if (reversed[x]) reversed[c] = !reversed[c];
				if (tags[x] != 0) add(c, tags[x]);
			}
			reversed[x] = false;
			tags[x] = 0;
		}

		void recover_pull(atl::uint32 x) {
			pull_size(x);
			sums[x] = sums[child(x, false)] + values[x] + sums[child(x, true)];
		}

		void pull(atl::uint32 x) {
			if (x == throw_on) throw std::runtime_error("pull");
			recover_pull(x);
		}
	};
}

TEST_CASE("audit: splay insertion preserves the external parent and settles the singleton", "[audit][splay_engine]") {
	auto const rank = GENERATE(atl::uint32(0), atl::uint32(1), atl::uint32(2));
	audit_splay_store s;
	atl::uint32 const external = s.add_node();
	atl::uint32 const a = s.add_node();
	atl::uint32 const b = s.add_node();
	atl::uint32 const fresh = s.add_node();
	s.values[a] = 1;
	s.values[b] = 2;
	s.values[fresh] = 3;
	s.pull(a);
	s.pull(b);
	s.pull(fresh);
	atl::uint32 const root = atl::splay_engine::insert_at(s, a, 1, b);
	s.set_parent(root, external);
	s.reversed[fresh] = true;
	s.add(fresh, 7);
	SECTION("successful insertion") {
		atl::uint32 const top = atl::splay_engine::insert_at(s, root, rank, fresh);
		REQUIRE(top == fresh);
		CHECK(s.parent(top) == external);
		REQUIRE(s.sums[top] == 13);
		std::vector<atl::uint32> order;
		atl::splay_engine::for_each(s, top, [&](atl::uint32 x) { order.push_back(x); });
		std::vector<atl::uint32> expected{a, b};
		expected.insert(expected.begin() + rank, fresh);
		CHECK(order == expected);
		CHECK(s.values[a] == 1);
		CHECK(s.values[b] == 2);
		REQUIRE(s.values[fresh] == 10);
	}
	SECTION("failed insertion detaches the singleton and restores the destination") {
		s.throw_on = fresh;
		REQUIRE_THROWS_AS(atl::splay_engine::insert_at(s, root, rank, fresh), std::runtime_error);
		REQUIRE(s.parent(fresh) == 0);
		REQUIRE(s.child(fresh, false) == 0);
		REQUIRE(s.child(fresh, true) == 0);
		REQUIRE(s.parent(root) == external);
		REQUIRE(s.size(root) == 2);
		std::vector<atl::uint32> order;
		atl::splay_engine::for_each(s, root, [&](atl::uint32 x) { order.push_back(x); });
		REQUIRE(order == std::vector<atl::uint32>{a, b});
	}
}
