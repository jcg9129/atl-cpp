#include <atl/ds/aggregate_deque.hpp>
#include <atl/ds/aggregate_queue.hpp>
#include <atl/ds/binary_indexed_tree.hpp>
#include <atl/ds/coordinate_compression.hpp>
#include <atl/ds/detail/bit_vector.hpp>
#include <atl/ds/difference_fenwick.hpp>
#include <atl/ds/direct_rmq.hpp>
#include <atl/ds/dsu.hpp>
#include <atl/ds/dual_segment_tree.hpp>
#include <atl/ds/dynamic_lazy_segment_tree.hpp>
#include <atl/ds/dynamic_li_chao_tree.hpp>
#include <atl/ds/dynamic_segment_tree.hpp>
#include <atl/ds/euler_tour_tree.hpp>
#include <atl/ds/flat_hash_map.hpp>
#include <atl/ds/flat_hash_set.hpp>
#include <atl/ds/hierarchical_bitset.hpp>
#include <atl/ds/indexed_d_ary_heap.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/li_chao_tree.hpp>
#include <atl/ds/link_cut_tree.hpp>
#include <atl/ds/meldable_heap_forest.hpp>
#include <atl/ds/persistent_adapters.hpp>
#include <atl/ds/persistent_array.hpp>
#include <atl/ds/persistent_dsu.hpp>
#include <atl/ds/persistent_heap.hpp>
#include <atl/ds/persistent_lazy_segment_tree.hpp>
#include <atl/ds/persistent_list.hpp>
#include <atl/ds/persistent_segment_tree.hpp>
#include <atl/ds/persistent_treap_sequence.hpp>
#include <atl/ds/persistent_vector.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/ds/rollback_dsu.hpp>
#include <atl/ds/rollback_weighted_dsu.hpp>
#include <atl/ds/segment_tree.hpp>
#include <atl/ds/segment_tree_beats.hpp>
#include <atl/ds/sparse_table.hpp>
#include <atl/ds/splay_engine.hpp>
#include <atl/ds/splay_map.hpp>
#include <atl/ds/splay_sequence.hpp>
#include <atl/ds/static_vector.hpp>
#include <atl/ds/subtree_link_cut_tree.hpp>
#include <atl/ds/top_tree.hpp>
#include <atl/ds/treap_map.hpp>
#include <atl/ds/treap_sequence.hpp>
#include <atl/ds/wavelet_matrix.hpp>
#include <atl/ds/weighted_dsu.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <tuple>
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

namespace {
	struct move_beats_mapping {
		constexpr bool operator()(int tag, int &value) const {
			value += tag;
			return true;
		}
	};

	struct move_zero_fill {
		constexpr int operator()(std::size_t) const { return 0; }
	};

	struct move_dsu_case {
		using type = atl::dsu;

		static type make() {
			type value(2);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.elements() == 0);
			CHECK(value.count() == 0);
		}

		static void check_full(type &value) {
			CHECK(value.elements() == 2);
			CHECK(value.count() == 2);
			CHECK_FALSE(value.same(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_rollback_dsu_case {
		using type = atl::rollback_dsu;

		static type make() {
			type value(2);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.elements() == 0);
			CHECK(value.count() == 0);
			CHECK(value.time() == 0);
			value.rollback(0);
		}

		static void check_full(type &value) {
			CHECK(value.elements() == 2);
			CHECK(value.count() == 2);
			CHECK_FALSE(value.same(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_weighted_dsu_case {
		using type = atl::weighted_dsu<>;

		static type make() {
			type value(2);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.elements() == 0);
			CHECK(value.count() == 0);
		}

		static void check_full(type &value) {
			CHECK(value.elements() == 2);
			CHECK(value.count() == 2);
			CHECK_FALSE(value.same(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_rollback_weighted_dsu_case {
		using type = atl::rollback_weighted_dsu<>;

		static type make() {
			type value(2);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.elements() == 0);
			CHECK(value.count() == 0);
			CHECK(value.time() == 0);
			value.rollback(0);
		}

		static void check_full(type &value) {
			CHECK(value.elements() == 2);
			CHECK(value.count() == 2);
			CHECK_FALSE(value.same(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_persistent_dsu_case {
		using type = atl::persistent_dsu<>;

		static type make() {
			type value(2);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.elements() == 0);
			CHECK(value.count() == 0);
		}

		static void check_full(type &value) {
			CHECK(value.elements() == 2);
			CHECK(value.count() == 2);
			CHECK_FALSE(value.same(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_fenwick_case {
		using type = atl::binary_indexed_tree<int>;

		static type make() { return type(std::array{2, 3}, 0); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.prefix_fold(0) == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.prefix_fold(2) == 5);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_fenwick_box_case {
		using type = atl::binary_indexed_tree<int, 2>;

		static type make() { return type(std::array<std::size_t, 2>{2, 3}, 0); }

		static void check_empty(type &value) {
			CHECK(value.sizes() == (std::array<std::size_t, 2>{0, 0}));
			CHECK(value.prefix_fold(0, 0) == 0);
		}

		static void check_full(type &value) {
			CHECK(value.sizes() == (std::array<std::size_t, 2>{2, 3}));
			CHECK(value.prefix_fold(2, 3) == 0);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_difference_fenwick_case {
		using type = atl::difference_fenwick<int>;

		static type make() { return type(2, 3, 0); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			value.apply(0, 0, 4);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.at(1) == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_sparse_table_case {
		using type = atl::sparse_table<int, std::bit_or<int>>;

		static type make() { return type(std::array{2, 3}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold(0, 1) == 2);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_disjoint_sparse_table_case {
		using type = atl::disjoint_sparse_table<int, std::plus<int>>;

		static type make() { return type(std::array{2, 3}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold(0, 1) == 2);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_direct_rmq_case {
		using type = atl::direct_rmq<int>;

		static type make() {
			static constexpr std::array input{2, 3};
			return type(input);
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold(0, 2) == 2);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_hierarchical_bitset_case {
		using type = atl::hierarchical_bitset;

		static type make() {
			type value(8);
			value.insert(3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.universe() == 0);
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.next(0) == type::npos);
			CHECK((value.min)() == type::npos);
			CHECK((value.max)() == type::npos);
			value.clear();
		}

		static void check_full(type &value) {
			CHECK(value.universe() == 8);
			CHECK(value.size() == 1);
			CHECK(value.contains(3));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_wavelet_matrix_case {
		using type = atl::wavelet_matrix<unsigned>;

		static type make() { return type(std::array{2u, 3u}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.count_less(0, 0, 5u) == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.at(1) == 3u);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_bit_vector_case {
		using type = atl::detail::bit_vector;

		static type make() {
			type value(2);
			value.set(1);
			value.finish();
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.rank1(0) == 0);
			CHECK(value.rank0(0) == 0);
			CHECK(value.zeros() == 0);
			value.finish();
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.rank1(2) == 1);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_radix_heap_case {
		using type = atl::radix_heap<unsigned, int>;

		static type make() {
			type value;
			value.push(2u, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.top().second == 3);
		}

		static void refill(type &value) { value.push(2u, 3); }
	};

	struct move_segment_tree_case {
		using type = atl::segment_tree<int, std::plus<int>>;

		static type make() { return type(std::array{2, 3}, 0); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
			CHECK(value.max_right(0, [](int x) { return x == 0; }) == 0);
			CHECK(value.min_left(0, [](int x) { return x == 0; }) == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold() == 5);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_lazy_segment_tree_case {
		using type = atl::lazy_segment_tree<int, int, std::plus<int>, std::plus<int>, std::plus<int>>;

		static type make() { return type(std::array{2, 3}, 0, 0); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
			value.apply(0, 0, 1);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold() == 5);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_segment_tree_beats_case {
		using type = atl::segment_tree_beats<int, int, std::plus<int>, move_beats_mapping, std::plus<int>>;

		static type make() { return type(std::array{2, 3}, 0, 0); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
			value.apply(0, 0, 1);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold() == 5);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_beats_segment_tree_case {
		using type = atl::beats_segment_tree<int>;

		static type make() { return type(std::array{2, 3}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold().width == 0);
			CHECK(value.fold(0, 0).width == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold().sum == 5);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_dual_segment_tree_case {
		using type = atl::dual_segment_tree<int, int, std::plus<int>, std::plus<int>>;

		static type make() { return type(std::array{2, 3}, 0); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.values().empty());
			value.apply(0, 0, 1);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.at(1) == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_dynamic_segment_tree_case {
		using type = atl::dynamic_segment_tree<int, std::plus<int>>;

		static type make() {
			type value(2, 0);
			value.set(1, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold() == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_dynamic_lazy_segment_tree_case {
		using type = atl::dynamic_lazy_segment_tree<int, int, std::plus<int>, std::plus<int>, std::plus<int>, move_zero_fill>;

		static type make() {
			type value(2, 0, 0);
			value.set(1, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
			value.apply(0, 0, 1);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold() == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_li_chao_tree_case {
		using type = atl::li_chao_tree<int>;

		static type make() {
			type value(0, 2);
			value.insert(0, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.empty());
			value.insert(0, 5);
			CHECK(value.size() == 0);
		}

		static void check_full(type &value) {
			CHECK_FALSE(value.empty());
			CHECK(value.query(1) == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_dynamic_li_chao_tree_case {
		using type = atl::dynamic_li_chao_tree<int>;

		static type make() {
			type value(0, 2);
			value.insert(0, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.empty());
			value.insert(0, 5);
			CHECK(value.node_count() == 0);
		}

		static void check_full(type &value) {
			CHECK_FALSE(value.empty());
			CHECK(value.query(1) == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_flat_hash_set_case {
		using type = atl::flat_hash_set<int>;

		static type make() {
			type value;
			value.insert(3);
			value.insert(4);
			value.erase(4);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.begin() == value.end());
			CHECK_FALSE(value.contains(3));
			value.clear();
			CHECK(value.size() == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.contains(3));
		}

		static void refill(type &value) { value.insert(3); }
	};

	struct move_flat_hash_map_case {
		using type = atl::flat_hash_map<int, int>;

		static type make() {
			type value;
			value.insert(2, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.begin() == value.end());
			CHECK_FALSE(value.contains(2));
			value.clear();
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.at(2) == 3);
		}

		static void refill(type &value) { value.insert(2, 3); }
	};

	struct move_splay_links_case {
		using type = atl::splay_links;

		static type make() {
			type value;
			value.add_node();
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.node_count() == 0);
		}

		static void check_full(type &value) { CHECK(value.node_count() == 1); }

		static void refill(type &value) { CHECK(value.add_node() != 0); }
	};

	struct move_sized_splay_links_case {
		using type = atl::sized_splay_links;

		static type make() {
			type value;
			value.add_node();
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.node_count() == 0);
			CHECK(value.size(0) == 0);
		}

		static void check_full(type &value) { CHECK(value.node_count() == 1); }

		static void refill(type &value) { CHECK(value.add_node() != 0); }
	};

	struct move_meldable_heap_forest_case {
		using type = atl::meldable_heap_forest<int>;

		static type make() {
			type value(1);
			value.push(0, 4);
			value.push(0, 3);
			value.pop(0);
			return value;
		}

		static void check_empty(type &value) { CHECK(value.heap_count() == 0); }

		static void check_full(type &value) {
			CHECK(value.heap_count() == 1);
			CHECK(value.size(0) == 1);
			CHECK(value.top(0) == 3);
		}

		static void refill(type &value) {
			auto id = value.add_heap();
			value.push(id, 3);
		}
	};

	struct move_shift_heap_forest_case {
		using type = atl::meldable_heap_forest<int, std::less<>, int>;

		static type make() {
			type value(1);
			value.push(0, 4);
			value.push(0, 3);
			value.pop(0);
			return value;
		}

		static void check_empty(type &value) { CHECK(value.heap_count() == 0); }

		static void check_full(type &value) {
			CHECK(value.heap_count() == 1);
			CHECK(value.size(0) == 1);
			CHECK(value.top(0) == 3);
		}

		static void refill(type &value) {
			auto id = value.add_heap();
			value.push(id, 3);
		}
	};

	struct move_link_cut_tree_case {
		using type = atl::link_cut_tree<int, std::plus<int>>;

		static type make() {
			type value(2, 0);
			value.link(1, 0);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.connected(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_subtree_link_cut_tree_case {
		using type = atl::subtree_link_cut_tree<int, std::plus<int>, std::negate<int>>;

		static type make() {
			type value(2, 0);
			value.link(1, 0);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.connected(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_euler_tour_tree_case {
		using type = atl::euler_tour_tree<int, std::plus<int>>;

		static type make() {
			type value(2, 0);
			value.link(1, 0);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.connected(0, 1));
			CHECK(value.component_size(0) == 2);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_sum_top_tree_case {
		using type = atl::sum_top_tree<int>;

		static type make() {
			type value(2);
			value.link(1, 0);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.connected(0, 1));
			CHECK(value.component_size(0) == 2);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_edge_link_cut_tree_case {
		using type = atl::edge_link_cut_tree<int, std::plus<int>>;

		static type make() {
			type value(2, 0);
			value.link(0, 1, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.edge_count() == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.edge_count() == 1);
			CHECK(value.at(0) == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_aggregate_queue_case {
		using type = atl::aggregate_queue<int, std::plus<int>>;

		static type make() {
			type value(0);
			value.push_back(3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			value.clear();
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.front() == 3);
			CHECK(value.fold() == 3);
		}

		static void refill(type &value) { value.push_back(3); }
	};

	struct move_aggregate_deque_case {
		using type = atl::aggregate_deque<int, std::plus<int>>;

		static type make() {
			type value(0);
			value.push_back(3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			value.clear();
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.front() == 3);
			CHECK(value.fold() == 3);
		}

		static void refill(type &value) { value.push_back(3); }
	};

	struct move_treap_sequence_case {
		using type = atl::treap_sequence<int, std::plus<int>>;

		static type make() {
			type value(std::size_t(0), 0, std::plus<int>{});
			value.push_back(3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
			value.clear();
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.at(0) == 3);
			CHECK(value.fold() == 3);
		}

		static void refill(type &value) { value.push_back(3); }
	};

	struct move_splay_sequence_case {
		using type = atl::splay_sequence<int, std::plus<int>>;

		static type make() {
			type value(std::size_t(0), 0, std::plus<int>{});
			value.push_back(3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
			value.clear();
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.at(0) == 3);
			CHECK(value.fold() == 3);
		}

		static void refill(type &value) { value.push_back(3); }
	};

	struct move_treap_map_case {
		using type = atl::treap_map<int, int, std::less<>, std::plus<int>>;

		static type make() {
			type value(0, std::plus<int>{});
			value.insert(2, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK_FALSE(value.contains(2));
			CHECK(value.fold() == 0);
			value.clear();
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.at(2) == 3);
			CHECK(value.fold() == 3);
		}

		static void refill(type &value) { value.insert(2, 3); }
	};

	struct move_splay_map_case {
		using type = atl::splay_map<int, int, std::less<>, std::plus<int>>;

		static type make() {
			type value(0, std::plus<int>{});
			value.insert(2, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK_FALSE(value.contains(2));
			CHECK(value.fold() == 0);
			value.clear();
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.at(2) == 3);
			CHECK(value.fold() == 3);
		}

		static void refill(type &value) { value.insert(2, 3); }
	};

	struct move_coordinate_compression_case {
		using type = atl::coordinate_compression<int>;

		static type make() { return type(std::array{2, 3}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.rank(3) == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.rank(3) == 1);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_indexed_heap_case {
		using type = atl::indexed_d_ary_heap<int>;

		static type make() {
			type value(2);
			value.push(3, 0);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.top().first == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_persistent_array_case {
		using type = atl::persistent_array<int>;

		static type make() { return type(std::array{2, 3}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.begin() == value.end());
			value.reserve(1);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value[1] == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_semi_persistent_array_case {
		using type = atl::semi_persistent_array<int>;

		static type make() { return type(std::array{2, 3}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value[1] == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_persistent_vector_case {
		using type = atl::persistent_vector<int>;

		static type make() { return type(std::array{2, 3}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value[1] == 3);
		}

		static void refill(type &value) { value = value.push_back(2).push_back(3); }
	};

	struct move_semi_persistent_vector_case {
		using type = atl::semi_persistent_vector<int>;

		static type make() { return type(std::array{2, 3}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value[1] == 3);
		}

		static void refill(type &value) { value = value.push_back(2).push_back(3); }
	};

	struct move_persistent_segment_tree_case {
		using type = atl::persistent_segment_tree<int, std::plus<int>>;

		static type make() { return type(std::array{2, 3}, 0); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold() == 5);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_persistent_treap_sequence_case {
		using type = atl::persistent_treap_sequence<int, std::plus<int>>;

		static type make() { return type(std::array{2, 3}, 0, std::plus<int>{}); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold() == 5);
		}

		static void refill(type &value) { value = value.push_back(2).push_back(3); }
	};

	struct move_persistent_lazy_segment_tree_case {
		using type = atl::persistent_lazy_segment_tree<int, int, std::plus<int>, std::plus<int>, std::plus<int>>;

		static type make() { return type(std::array{2, 3}, 0, 0); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.fold() == 5);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_persistent_list_case {
		using type = atl::persistent_list<int>;

		static type make() { return type{}.push_front(3); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.front() == 3);
		}

		static void refill(type &value) { value = value.push_front(3); }
	};

	struct move_persistent_heap_case {
		using type = atl::persistent_heap<int>;

		static type make() { return type{}.push(3); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.top() == 3);
		}

		static void refill(type &value) { value = value.push(3); }
	};

	struct move_persistent_queue_case {
		using type = atl::persistent_queue<int>;

		static type make() { return type{}.push(3); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.front() == 3);
		}

		static void refill(type &value) { value = value.push(3); }
	};

	struct move_persistent_deque_case {
		using type = atl::persistent_deque<int>;

		static type make() { return type(2).push_back(3); }

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.capacity() == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 1);
			CHECK(value.front() == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_persistent_heap_forest_case {
		using type = atl::persistent_heap_forest<int>;

		static type make() {
			type value;
			CHECK(value.push(0, 3) == 1);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.empty(0));
			CHECK(value.arena_size() == 0);
		}

		static void check_full(type &value) { CHECK(value.top(1) == 3); }

		static void refill(type &value) { CHECK(value.push(0, 3) == 1); }
	};

	struct move_integer_table_case {
		using type = atl::detail::integer_key_table<int>;

		static type make() {
			type value;
			value.insert_entry(2, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.entry_count() == 0);
			CHECK(value.lookup_id(2, -1) == -1);
			value.reset_entries();
		}

		static void check_full(type &value) {
			CHECK(value.entry_count() == 1);
			CHECK(value.lookup_id(2, -1) == 3);
		}

		static void refill(type &value) { value.insert_entry(2, 3); }
	};

	struct move_edge_top_tree_case {
		using type = atl::detail::top_tree_of_set<atl::top_clusters::sum<int>, atl::edge_values_t>;

		static type make() {
			type value(2);
			value.link(0, 1, 3);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.size() == 0);
			CHECK(value.empty());
			CHECK(value.edge_count() == 0);
		}

		static void check_full(type &value) {
			CHECK(value.size() == 2);
			CHECK(value.edge_count() == 1);
			CHECK(value.at(0) == 3);
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_weighted_dsu_int_case {
		using type = atl::weighted_dsu<int>;

		static type make() {
			type value(2);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.elements() == 0);
			CHECK(value.count() == 0);
		}

		static void check_full(type &value) {
			CHECK(value.elements() == 2);
			CHECK(value.count() == 2);
			CHECK_FALSE(value.same(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_rollback_weighted_dsu_int_case {
		using type = atl::rollback_weighted_dsu<int>;

		static type make() {
			type value(2);
			return value;
		}

		static void check_empty(type &value) {
			CHECK(value.elements() == 0);
			CHECK(value.count() == 0);
			CHECK(value.time() == 0);
			value.rollback(0);
		}

		static void check_full(type &value) {
			CHECK(value.elements() == 2);
			CHECK(value.count() == 2);
			CHECK_FALSE(value.same(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	using moved_container_cases = std::tuple<move_weighted_dsu_int_case, move_rollback_weighted_dsu_int_case, move_edge_top_tree_case, move_persistent_heap_forest_case, move_integer_table_case, move_dsu_case, move_rollback_dsu_case, move_weighted_dsu_case, move_rollback_weighted_dsu_case, move_persistent_dsu_case, move_fenwick_case, move_fenwick_box_case, move_difference_fenwick_case, move_sparse_table_case, move_disjoint_sparse_table_case, move_direct_rmq_case, move_hierarchical_bitset_case, move_wavelet_matrix_case, move_bit_vector_case, move_radix_heap_case, move_segment_tree_case, move_lazy_segment_tree_case, move_segment_tree_beats_case, move_beats_segment_tree_case, move_dual_segment_tree_case, move_dynamic_segment_tree_case, move_dynamic_lazy_segment_tree_case, move_li_chao_tree_case, move_dynamic_li_chao_tree_case, move_flat_hash_set_case, move_flat_hash_map_case, move_splay_links_case, move_sized_splay_links_case, move_meldable_heap_forest_case, move_shift_heap_forest_case, move_link_cut_tree_case, move_subtree_link_cut_tree_case, move_euler_tour_tree_case, move_sum_top_tree_case, move_edge_link_cut_tree_case, move_aggregate_queue_case, move_aggregate_deque_case, move_treap_sequence_case, move_splay_sequence_case, move_treap_map_case, move_splay_map_case, move_coordinate_compression_case, move_indexed_heap_case, move_persistent_array_case, move_semi_persistent_array_case, move_persistent_vector_case, move_semi_persistent_vector_case, move_persistent_segment_tree_case, move_persistent_treap_sequence_case, move_persistent_lazy_segment_tree_case, move_persistent_list_case, move_persistent_heap_case, move_persistent_queue_case, move_persistent_deque_case>;
}

TEMPLATE_LIST_TEST_CASE("audit: moved containers are empty and reusable, including self-move", "[audit][move]", moved_container_cases) {
	using container = typename TestType::type;
	STATIC_REQUIRE(std::is_nothrow_move_constructible_v<container>);
	STATIC_REQUIRE(std::is_nothrow_move_assignable_v<container>);
	auto source = TestType::make();
	TestType::check_full(source);
	auto copied = source;
	TestType::check_full(copied);
	container destination(std::move(source));
	TestType::check_full(destination);
	TestType::check_empty(source);
	TestType::refill(source);
	TestType::check_full(source);
	destination = std::move(source);
	TestType::check_full(destination);
	TestType::check_empty(source);
	TestType::refill(source);
	TestType::check_full(source);
	auto *alias = &source;
	source = std::move(*alias);
	TestType::check_empty(source);
	TestType::refill(source);
	TestType::check_full(source);
	source = copied;
	TestType::check_full(source);
	source = std::move(destination);
	TestType::check_full(source);
	TestType::check_empty(destination);
	container empty_again(std::move(destination));
	TestType::check_empty(destination);
	TestType::check_empty(empty_again);
	destination = copied;
	TestType::check_full(destination);
}

TEST_CASE("audit: scalar and sentinel moves remain constexpr", "[audit][move]") {
	STATIC_REQUIRE([] {
		atl::segment_tree<int, std::plus<int>> source(2, 0);
		source.set(1, 3);
		auto destination = std::move(source);
		if (source.size() != 0 || source.fold() != 0 || destination.fold() != 3) return false;
		auto *alias = &destination;
		destination = std::move(*alias);
		if (!destination.empty() || destination.fold() != 0) return false;
		atl::sized_splay_links links;
		links.add_node();
		auto transferred = std::move(links);
		return links.node_count() == 0 && links.add_node() == 1 && links.size(0) == 0 && transferred.node_count() == 1;
	}());
}

namespace audit_move_probes {
	struct identity_value {
		unsigned x = 0; ///< Zero is the identity; moving poisons the source with one.

		constexpr identity_value() = default;

		constexpr explicit identity_value(unsigned value) : x(value) {}

		constexpr identity_value(identity_value const &) noexcept = default;
		constexpr identity_value &operator=(identity_value const &) noexcept = default;

		constexpr identity_value(identity_value &&other) noexcept : x(std::exchange(other.x, 1u)) {}

		constexpr identity_value &operator=(identity_value &&other) noexcept {
			x = std::exchange(other.x, 1u);
			return *this;
		}

		constexpr bool operator==(identity_value const &) const = default;
	};

	struct bit_or {
		constexpr identity_value operator()(identity_value const &a, identity_value const &b) const { return identity_value(a.x | b.x); }
	};

	struct map_or {
		constexpr identity_value operator()(identity_value const &tag, identity_value const &value) const { return bit_or{}(tag, value); }
	};

	struct try_map_or {
		constexpr bool operator()(identity_value const &tag, identity_value &value) const {
			value.x |= tag.x;
			return true;
		}
	};

	struct zero_fill {
		constexpr identity_value operator()(std::size_t) const { return identity_value{}; }
	};

	struct modular_sum {
		std::shared_ptr<unsigned> modulus; ///< Shared state must remain usable in the moved-from operation.

		unsigned operator()(unsigned a, unsigned b) const { return (a + b) % *modulus; }
	};

	using address_tree = atl::dynamic_segment_tree<identity_value, bit_or>;

	inline address_tree *operator&(address_tree &) { throw std::runtime_error("overloaded address-of called"); }

	struct copy_only_op {
		copy_only_op() = default;
		copy_only_op(copy_only_op const &) noexcept = default;
		copy_only_op &operator=(copy_only_op const &) noexcept = default;
		copy_only_op(copy_only_op &&) = delete;
		copy_only_op &operator=(copy_only_op &&) = delete;

		int operator()(int a, int b) const { return a | b; }
	};

	struct unavailable_move_op {
		unavailable_move_op() = default;
		unavailable_move_op(unavailable_move_op const &) = delete;
		unavailable_move_op &operator=(unavailable_move_op const &) = delete;
		unavailable_move_op(unavailable_move_op &&) = delete;
		unavailable_move_op &operator=(unavailable_move_op &&) = delete;

		int operator()(int a, int b) const { return a | b; }
	};

	struct throwing_copy_op {
		throwing_copy_op() = default;

		throwing_copy_op(throwing_copy_op const &) noexcept(false) {}

		throwing_copy_op &operator=(throwing_copy_op const &) noexcept(false) { return *this; }

		throwing_copy_op(throwing_copy_op &&) noexcept = default;
		throwing_copy_op &operator=(throwing_copy_op &&) noexcept = default;

		int operator()(int a, int b) const { return a | b; }
	};

	template<typename Make>
	void check_identity_moves(Make make) {
		auto source = make();
		auto destination = std::move(source);
		CHECK(source.empty());
		CHECK(source.fold().x == 0);
		CHECK(source.fold(0, 0).x == 0);
		CHECK(destination.fold().x == 6);
		source = make();
		destination = std::move(source);
		CHECK(source.empty());
		CHECK(source.fold().x == 0);
		CHECK(source.fold(0, 0).x == 0);
		CHECK(destination.fold().x == 6);
		auto *alias = std::addressof(destination);
		destination = std::move(*alias);
		CHECK(destination.empty());
		CHECK(destination.fold().x == 0);
		CHECK(destination.fold(0, 0).x == 0);
	}
}

TEST_CASE("audit: moves preserve nontrivial segment identities", "[audit][move]") {
	using namespace audit_move_probes;
	std::array values{identity_value(2), identity_value(4)};
	check_identity_moves([&] { return atl::segment_tree<identity_value, bit_or>(values, identity_value{}); });
	check_identity_moves([] { address_tree value(2, identity_value{}); value.set(0, identity_value(2)); value.set(1, identity_value(4)); return value; });
	check_identity_moves([&] { return atl::lazy_segment_tree<identity_value, identity_value, bit_or, map_or, bit_or>(values, identity_value{}, identity_value{}); });
	check_identity_moves([] { atl::dynamic_lazy_segment_tree<identity_value, identity_value, bit_or, map_or, bit_or, zero_fill> value(2, identity_value{}, identity_value{}); value.set(0, identity_value(2)); value.set(1, identity_value(4)); return value; });
	check_identity_moves([&] { return atl::segment_tree_beats<identity_value, identity_value, bit_or, try_map_or, bit_or>(values, identity_value{}, identity_value{}); });
	check_identity_moves([&] { return atl::persistent_segment_tree<identity_value, bit_or>(values, identity_value{}); });
	check_identity_moves([&] { return atl::persistent_lazy_segment_tree<identity_value, identity_value, bit_or, map_or, bit_or>(values, identity_value{}, identity_value{}); });
}

TEMPLATE_TEST_CASE("audit: aggregate moves preserve identities and callable state", "[audit][move]", (atl::aggregate_queue<audit_move_probes::identity_value, audit_move_probes::bit_or>), (atl::aggregate_deque<audit_move_probes::identity_value, audit_move_probes::bit_or>)) {
	using audit_move_probes::identity_value;
	TestType source(identity_value{});
	source.push_back(identity_value(2));
	source.push_back(identity_value(4));
	TestType destination(std::move(source));
	CHECK(source.empty());
	CHECK(source.fold().x == 0);
	CHECK(destination.fold().x == 6);
	source.push_back(identity_value(8));
	destination = std::move(source);
	CHECK(source.empty());
	CHECK(source.fold().x == 0);
	CHECK(destination.fold().x == 8);
	auto *alias = std::addressof(destination);
	destination = std::move(*alias);
	CHECK(destination.empty());
	CHECK(destination.fold().x == 0);
}

TEMPLATE_TEST_CASE("audit: aggregate moved-from operations can be called after refill", "[audit][move]", (atl::aggregate_queue<unsigned, audit_move_probes::modular_sum>), (atl::aggregate_deque<unsigned, audit_move_probes::modular_sum>)) {
	auto fill = [](TestType &value) {
		value.push_back(5);
		value.push_back(6);
		CHECK(value.fold() == 4);
	};
	TestType source(0, {std::make_shared<unsigned>(7)});
	fill(source);
	TestType destination(std::move(source));
	fill(source);
	destination = std::move(source);
	fill(source);
	auto *alias = std::addressof(source);
	source = std::move(*alias);
	fill(source);
	CHECK(destination.fold() == 4);
}

TEST_CASE("audit: move constraints reflect configuration capabilities", "[audit][move]") {
	auto operation = [mask = 15](int a, int b) { return (a | b) & mask; };
	using op = decltype(operation);
	STATIC_REQUIRE(std::is_move_constructible_v<atl::sparse_table<int, op>>);
	STATIC_REQUIRE_FALSE(std::is_move_assignable_v<atl::sparse_table<int, op>>);
	STATIC_REQUIRE_FALSE(std::is_move_assignable_v<atl::disjoint_sparse_table<int, op>>);
	STATIC_REQUIRE_FALSE(std::is_move_assignable_v<atl::segment_tree<int, op>>);
	STATIC_REQUIRE_FALSE(std::is_move_assignable_v<atl::dynamic_segment_tree<int, op>>);
	STATIC_REQUIRE_FALSE(std::is_move_assignable_v<atl::aggregate_queue<int, op>>);
	STATIC_REQUIRE_FALSE(std::is_copy_assignable_v<atl::aggregate_deque<int, op>>);
	using copy_only = atl::sparse_table<int, audit_move_probes::copy_only_op>;
	STATIC_REQUIRE(std::is_nothrow_move_constructible_v<copy_only>);
	STATIC_REQUIRE(std::is_nothrow_move_assignable_v<copy_only>);
	copy_only source;
	copy_only destination(std::move(source));
	destination = std::move(source);
	CHECK(source.empty());
	using unavailable = atl::sparse_table<int, audit_move_probes::unavailable_move_op>;
	STATIC_REQUIRE_FALSE(std::is_move_constructible_v<unavailable>);
	STATIC_REQUIRE_FALSE(std::is_move_assignable_v<unavailable>);
	using fallback = atl::sparse_table<int, audit_move_probes::throwing_copy_op>;
	STATIC_REQUIRE(std::is_nothrow_move_constructible_v<fallback>);
	STATIC_REQUIRE(std::is_nothrow_move_assignable_v<fallback>);
}

TEST_CASE("audit: move assignment bypasses overloaded address-of", "[audit][move]") {
	using namespace audit_move_probes;
	address_tree source(2, identity_value{});
	source.set(1, identity_value(4));
	address_tree destination(2, identity_value{});
	CHECK_THROWS_AS(&source, std::runtime_error);
	REQUIRE_NOTHROW(destination = std::move(source));
	CHECK(destination.fold().x == 4);
	auto *alias = std::addressof(destination);
	REQUIRE_NOTHROW(destination = std::move(*alias));
	CHECK(destination.empty());
	CHECK(destination.fold().x == 0);
}

TEST_CASE("audit: dsu assignment and self-move are constexpr", "[audit][move]") {
	STATIC_REQUIRE([] {
		atl::dsu source(3);
		source.unite(0, 1);
		atl::dsu destination(1);
		destination = std::move(source);
		if (source.elements() != 0 || source.count() != 0 || !destination.same(0, 1)) return false;
		auto *alias = std::addressof(destination);
		destination = std::move(*alias);
		if (destination.elements() != 0 || destination.count() != 0) return false;
		destination = atl::dsu(2);
		return destination.elements() == 2 && destination.count() == 2;
	}());
}

TEST_CASE("audit: empty splay entry points need no sentinel", "[audit][move][splay]") {
	atl::sized_splay_links source;
	source.add_node();
	auto destination = std::move(source);
	CHECK(source.links.empty());
	CHECK(source.node_count() == 0);
	CHECK(source.size(0) == 0);
	CHECK(atl::splay_engine::join(source, 0, 0) == 0);
	CHECK(atl::splay_engine::split_at(source, 0, 0) == std::pair<atl::uint32, atl::uint32>{0, 0});
	CHECK(atl::splay_engine::descend(source, 0, [](atl::uint32) { FAIL("empty descent called the probe"); return atl::splay_step::stop; }) == 0);
	CHECK(source.links.empty());
	auto const node = source.add_node();
	CHECK(node == 1);
	CHECK(source.child(0, false) == 0);
	CHECK(source.parent(0) == 0);
	CHECK(atl::splay_engine::insert_at(source, 0, 0, node) == node);
	CHECK(atl::splay_engine::erase(source, node) == 0);
	CHECK(destination.node_count() == 1);
}

TEST_CASE("audit: moved-from splay handles support empty queries and insertion", "[audit][move][splay]") {
	atl::splay_map<int, int, std::less<>, std::plus<int>> map(0, std::plus<int>{});
	map.insert(1, 3);
	auto full_map = std::move(map);
	CHECK(map.empty());
	CHECK_FALSE(map.contains(1));
	CHECK(map.rank(1) == 0);
	CHECK(map.fold() == 0);
	map.insert(2, 5);
	CHECK(map.at(2) == 5);
	CHECK(map.fold() == 5);
	CHECK(full_map.at(1) == 3);
	atl::splay_sequence<int, std::plus<int>> sequence(std::size_t(0), 0, std::plus<int>{});
	sequence.push_back(3);
	auto full_sequence = std::move(sequence);
	CHECK(sequence.empty());
	CHECK(sequence.fold(0, 0) == 0);
	sequence.push_back(5);
	CHECK(sequence.at(0) == 5);
	CHECK(sequence.fold() == 5);
	CHECK(full_sequence.at(0) == 3);
}

TEMPLATE_TEST_CASE("audit: empty moved-from forests can be queried and rebuilt", "[audit][move][splay]", (atl::link_cut_tree<int, std::plus<int>>), (atl::sum_top_tree<int>)) {
	auto make = [] {
		if constexpr (std::is_constructible_v<TestType, std::size_t, int>)
			return TestType(std::size_t(2), 0);
		else
			return TestType(std::size_t(2));
	};
	auto source = make();
	source.link(1, 0);
	TestType destination(std::move(source));
	CHECK(source.size() == 0);
	CHECK(source.empty());
	source.assign_parents(std::array<atl::uint32, 0>{});
	// These forests have a fixed vertex set; rebuilding installs their sentinels before linking.
	source = make();
	source.link(1, 0);
	CHECK(source.connected(0, 1));
	destination = std::move(source);
	CHECK(source.empty());
	source.assign_parents(std::array<atl::uint32, 0>{});
	auto *alias = std::addressof(destination);
	destination = std::move(*alias);
	CHECK(destination.empty());
	destination.assign_parents(std::array<atl::uint32, 0>{});
}

namespace {
	struct deleted_move_less {
		deleted_move_less() = default;
		deleted_move_less(deleted_move_less const &) = default;
		deleted_move_less(deleted_move_less &&) = default;

		deleted_move_less &operator=(deleted_move_less const &) { return *this; }

		deleted_move_less &operator=(deleted_move_less &&) = delete;

		bool operator()(int a, int b) const { return a < b; }
	};
}

TEST_CASE("audit: moves copy configuration whose move is deleted and still empty the source", "[audit][move]") {
	using C = atl::coordinate_compression<int, deleted_move_less>;
	std::array values{3, 1, 2};
	C a(values, std::identity{}, deleted_move_less{});
	C b(values, std::identity{}, deleted_move_less{});
	b = std::move(a);
	REQUIRE(a.size() == 0);
	REQUIRE(b.size() == 3);
	auto *same = &b;
	b = std::move(*same);
	REQUIRE(b.size() == 0);
}

namespace {
	// Run these before reserve or refill: the source must still have no pool.
	template<typename Container>
	void check_null_persistent_queries(Container const &value) {
		if constexpr (requires { value.empty(); }) CHECK(value.empty());
		if constexpr (requires { value.size(); }) CHECK(value.size() == 0);
		if constexpr (requires { value.elements(); }) {
			CHECK(value.elements() == 0);
			CHECK(value.count() == 0);
		}
		if constexpr (std::ranges::range<Container const>) {
			CHECK(value.begin() == value.end());
			CHECK(std::ranges::distance(value) == 0);
		}
		if constexpr (requires { value.fold(); }) {
			CHECK(value.fold() == 0);
			CHECK(value.fold(0, 0) == 0);
		}
		if constexpr (requires { value.capacity(); }) CHECK(value.capacity() == 0);
		if constexpr (requires { value.root(); }) CHECK(value.root().empty());
		if constexpr (requires { value == value; }) CHECK(value == value);
		if constexpr (requires { value.for_each([](int) {}); }) {
			std::size_t visits = 0;
			value.for_each([&](int) { ++visits; });
			CHECK(visits == 0);
		}
		if constexpr (requires { value.arena_size(); }) CHECK(value.arena_size() == 0);
	}

	struct move_plain_persistent_treap_case {
		using type = atl::persistent_treap_sequence<int>;

		static type make() { return type(std::array{2, 3}); }

		static void check_full(type const &value) {
			CHECK(value.size() == 2);
			CHECK(value.at(0) == 2);
			CHECK(value.at(1) == 3);
		}

		static void refill(type &value) { value = value.push_back(2).push_back(3); }
	};

	struct move_tagged_persistent_treap_case {
		using type = atl::persistent_treap_sequence<int, std::bit_or<int>, int, std::bit_or<int>, std::bit_or<int>>;

		static type make() { return type(std::array{2, 3}, 0, 0, {}, {}, {}); }

		static void check_full(type const &value) {
			CHECK(value.size() == 2);
			CHECK(value.at(0) == 2);
			CHECK(value.at(1) == 3);
			CHECK(value.fold() == 3);
		}

		static void refill(type &value) { value = value.push_back(2).push_back(3); }
	};

	struct move_semi_persistent_dsu_case {
		using type = atl::persistent_dsu<atl::semi_persistent_array<atl::int32>>;

		static type make() { return type(3).unite(0, 1); }

		static void check_full(type const &value) {
			CHECK(value.elements() == 3);
			CHECK(value.count() == 2);
			CHECK(value.same(0, 1));
		}

		static void refill(type &value) { value = make(); }
	};

	struct move_deep_persistent_list_case {
		using type = atl::persistent_list<int>;

		static type make() {
			type value;
			refill(value);
			return value;
		}

		static void check_full(type const &value) {
			CHECK(value.size() == 33);
			CHECK(value.front() == 0);
			CHECK(value[32] == 32);
		}

		static void refill(type &value) {
			for (int i = 32; i >= 0; --i) value = value.push_front(i);
		}
	};

	using persistent_null_cases = std::tuple<move_persistent_array_case, move_semi_persistent_array_case,
											 move_persistent_vector_case, move_semi_persistent_vector_case, move_persistent_list_case,
											 move_deep_persistent_list_case, move_persistent_dsu_case, move_semi_persistent_dsu_case, move_persistent_queue_case, move_persistent_deque_case>;

	template<typename Case>
	void check_null_persistent_reuse(typename Case::type &source) {
		using container = typename Case::type;
		check_null_persistent_queries(source);
		container copied(source);
		check_null_persistent_queries(copied);
		auto assigned = Case::make();
		assigned = source;
		check_null_persistent_queries(assigned);

		auto full = Case::make();
		if constexpr (requires { source.concat(full); }) {
			auto left = source.concat(full);
			auto right = full.concat(source);
			Case::check_full(left);
			Case::check_full(right);
			check_null_persistent_queries(source.concat(copied));
			auto consumed_left = std::move(copied).concat(full);
			Case::check_full(consumed_left);
			check_null_persistent_queries(copied);
			auto consumed_right = std::move(full).concat(source);
			Case::check_full(consumed_right);
			check_null_persistent_queries(full);
			check_null_persistent_queries(std::move(copied).concat(source));
		}
		if constexpr (requires { source.meld(full); }) {
			auto left = source.meld(full);
			auto right = full.meld(source);
			Case::check_full(left);
			Case::check_full(right);
			check_null_persistent_queries(source.meld(copied));
			auto consumed_left = std::move(copied).meld(full);
			Case::check_full(consumed_left);
			check_null_persistent_queries(copied);
			auto consumed_right = std::move(full).meld(source);
			Case::check_full(consumed_right);
			check_null_persistent_queries(full);
			check_null_persistent_queries(std::move(copied).meld(source));
		}
		if constexpr (requires { source.copy_range(full, 0, 0); }) {
			check_null_persistent_queries(source.copy_range(full, 0, 0));
			auto right = full.copy_range(source, 0, 0);
			Case::check_full(right);
			check_null_persistent_queries(source.copy_range(copied, 0, 0));
			check_null_persistent_queries(std::move(copied).copy_range(source, 0, 0));
			check_null_persistent_queries(copied);
			check_null_persistent_queries(std::move(copied).copy_range(copied, 0, 0));
		}
		if constexpr (requires { source.slice(0, 0); }) {
			check_null_persistent_queries(source.slice(0, 0));
			check_null_persistent_queries(std::move(copied).slice(0, 0));
			check_null_persistent_queries(copied);
		}
		if constexpr (requires { source.insert(0, 7); }) {
			auto inserted = source.insert(0, 7);
			CHECK(inserted.size() == 1);
			if constexpr (requires { inserted.at(0); })
				CHECK(inserted.at(0) == 7);
			else
				CHECK(inserted[0] == 7);
			inserted = std::move(copied).insert(0, 8);
			CHECK(inserted.size() == 1);
			if constexpr (requires { inserted.at(0); })
				CHECK(inserted.at(0) == 8);
			else
				CHECK(inserted[0] == 8);
			check_null_persistent_queries(copied);
		}
		if constexpr (requires { source.push_range(std::array{7}); }) {
			auto pushed = source.push_range(std::array{7});
			CHECK(pushed.top() == 7);
			pushed = std::move(copied).push_range(std::array{8});
			CHECK(pushed.top() == 8);
			check_null_persistent_queries(copied);
		}
		if constexpr (requires { source.split(0); }) {
			auto parts = source.split(0);
			check_null_persistent_queries(parts.first);
			check_null_persistent_queries(parts.second);
			check_null_persistent_queries(source.erase(0, 0));
			check_null_persistent_queries(std::move(copied).erase(0, 0));
			check_null_persistent_queries(copied);
			parts = std::move(copied).split(0);
			check_null_persistent_queries(parts.first);
			check_null_persistent_queries(parts.second);
			check_null_persistent_queries(copied);
			check_null_persistent_queries(source.compacted());
		}
		if constexpr (requires { source.apply(0, 0, 1); }) {
			check_null_persistent_queries(source.apply(0, 0, 1));
			check_null_persistent_queries(std::move(copied).apply(0, 0, 1));
			check_null_persistent_queries(copied);
		}
		if constexpr (requires { source == copied; }) CHECK(source == copied);
		// Swapping through a non-empty handle must preserve its ownership and the empty state.
		full = Case::make();
		std::swap(source, full);
		Case::check_full(source);
		check_null_persistent_queries(full);
		std::swap(source, full);
		check_null_persistent_queries(source);
		Case::check_full(full);
		Case::refill(source);
		Case::check_full(source);
		Case::refill(copied);
		Case::check_full(copied);
		if constexpr (requires { assigned.reserve(1); }) assigned.reserve(1);
		Case::refill(assigned);
		Case::check_full(assigned);
	}
}

TEMPLATE_LIST_TEST_CASE("audit: persistent moves leave null pools readable, copyable and reusable", "[audit][move][persistent_null]", persistent_null_cases) {
	using container = typename TestType::type;
	SECTION("move construction") {
		auto source = TestType::make();
		container destination(std::move(source));
		TestType::check_full(destination);
		check_null_persistent_reuse<TestType>(source);
	}
	SECTION("move assignment into an empty destination") {
		auto destination = TestType::make();
		auto held = std::move(destination);
		auto source = TestType::make();
		destination = std::move(source);
		TestType::check_full(destination);
		TestType::check_full(held);
		check_null_persistent_reuse<TestType>(source);
	}
	SECTION("move assignment into a non-empty destination") {
		auto destination = TestType::make();
		auto source = TestType::make();
		destination = std::move(source);
		TestType::check_full(destination);
		check_null_persistent_reuse<TestType>(source);
	}
	SECTION("self-move") {
		auto source = TestType::make();
		auto *alias = std::addressof(source);
		source = std::move(*alias);
		check_null_persistent_reuse<TestType>(source);
	}
}

namespace {
	template<typename Case, typename Edit, typename Check>
	void check_consuming_persistent_edit(Edit edit, Check check) {
		auto source = Case::make();
		auto result = edit(source);
		check(result);
		if constexpr (requires { source.at(0); } || requires { source.top(); }) {
			source = Case::make();
			Case::check_full(source);
		} else {
			check_null_persistent_reuse<Case>(source);
		}
	}
}

TEMPLATE_TEST_CASE("audit: consuming vector edits empty their sources", "[audit][persistent_null]", move_persistent_vector_case, move_semi_persistent_vector_case) {
	auto check_three = [](auto const &result) { CHECK(result.size() == 3); CHECK(result.back() == 7); };
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).push_back(7); }, check_three);
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).emplace_back(7); }, check_three);
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).pop_back(); }, [](auto const &v) { CHECK(v.size() == 1); CHECK(v[0] == 2); });
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).set(0, 7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v[0] == 7); });
}

namespace {
	template<typename Vector>
	Vector progressed_vector() {
		Vector result;
		for (int i = 0; i < 513; ++i) result = result.push_back(i);
		return result;
	}

	template<typename Vector>
	void check_dormant_vector_reuse(Vector &source) {
		check_null_persistent_queries(source);
		Vector copied(source);
		Vector assigned(std::array{-1});
		assigned = source;
		Vector moved_again(std::move(copied));
		check_null_persistent_queries(copied);
		check_null_persistent_queries(assigned);
		check_null_persistent_queries(moved_again);
		if constexpr (requires { source == Vector{}; }) {
			Vector fresh;
			CHECK(source == fresh);
			CHECK(fresh == source);
			CHECK(source == moved_again);
		}
		auto appended = source.push_back(7);
		REQUIRE(appended.size() == 1);
		CHECK(appended.front() == 7);
		check_null_persistent_queries(source);
		copied = std::move(moved_again).emplace_back(8);
		REQUIRE(copied.size() == 1);
		CHECK(copied.front() == 8);
		check_null_persistent_queries(moved_again);
		if constexpr (requires { assigned.reserve(3); }) assigned.reserve(3);
		assigned = assigned.push_back(9);
		REQUIRE(assigned.size() == 1);
		CHECK(assigned.front() == 9);
		source = std::move(source).push_back(10);
		REQUIRE(source.size() == 1);
		CHECK(source.front() == 10);
	}
}

TEMPLATE_TEST_CASE("audit: vector moves ignore dormant nonzero handles", "[audit][move][persistent_null]",
				   atl::persistent_vector<int>, atl::semi_persistent_vector<int>, (atl::semi_persistent_vector<int, 2>)) {
	STATIC_REQUIRE(std::is_nothrow_move_constructible_v<TestType>);
	STATIC_REQUIRE(std::is_nothrow_move_assignable_v<TestType>);
	auto source = progressed_vector<TestType>();
	SECTION("move construction and destruction of the destination") {
		{
			TestType destination(std::move(source));
			CHECK(destination.size() == 513);
			CHECK(destination[256] == 256);
			CHECK(destination.back() == 512);
		}
		check_dormant_vector_reuse(source);
	}
	SECTION("move assignment and destruction of the destination") {
		{
			TestType destination(std::array{-1});
			destination = std::move(source);
			CHECK(destination.size() == 513);
			CHECK(destination[256] == 256);
			CHECK(destination.back() == 512);
		}
		check_dormant_vector_reuse(source);
	}
	SECTION("self-move of a historical version") {
		auto latest = source.push_back(513);
		auto *alias = std::addressof(source);
		source = std::move(*alias);
		check_dormant_vector_reuse(source);
		CHECK(latest.size() == 514);
		CHECK(latest.back() == 513);
	}
}

TEMPLATE_TEST_CASE("audit: consuming vector edits leave dormant handles reusable", "[audit][persistent_null]",
				   atl::persistent_vector<int>, atl::semi_persistent_vector<int>, (atl::semi_persistent_vector<int, 2>)) {
	auto check_edit = [](auto edit, auto check) {
		auto source = progressed_vector<TestType>();
		{
			auto result = edit(source);
			check(result);
		}
		check_dormant_vector_reuse(source);
	};
	check_edit([](auto &v) { return std::move(v).push_back(7); }, [](auto const &v) { CHECK(v.size() == 514); CHECK(v.back() == 7); });
	check_edit([](auto &v) { return std::move(v).emplace_back(8); }, [](auto const &v) { CHECK(v.size() == 514); CHECK(v.back() == 8); });
	check_edit([](auto &v) { return std::move(v).pop_back(); }, [](auto const &v) { CHECK(v.size() == 512); CHECK(v.back() == 511); });
	check_edit([](auto &v) { return std::move(v).set(0, -1); }, [](auto const &v) { CHECK(v.size() == 513); CHECK(v.front() == -1); });
	if constexpr (requires(TestType v) { v.slice(0, 0); }) {
		check_edit([](auto &v) { return std::move(v).slice(1, 512); }, [](auto const &v) { CHECK(v.size() == 511); CHECK(v.front() == 1); CHECK(v.back() == 511); });
		check_edit([](auto &v) { return std::move(v).insert(1, -1); }, [](auto const &v) { CHECK(v.size() == 514); CHECK(v[1] == -1); });
		check_edit([](auto &v) { return std::move(v).emplace(1, -1); }, [](auto const &v) { CHECK(v.size() == 514); CHECK(v[1] == -1); });
		check_edit([](auto &v) { auto other = v; return std::move(v).concat(other); }, [](auto const &v) { CHECK(v.size() == 1026); CHECK(v[513] == 0); });
		check_edit([](auto &v) { return std::move(v).concat(v); }, [](auto const &v) { CHECK(v.size() == 1026); CHECK(v[513] == 0); });
	}
}

TEST_CASE("audit: consuming vector surgery empties its source including self-concat", "[audit][persistent_null]") {
	using C = move_persistent_vector_case;
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).slice(1, 2); }, [](auto const &v) { CHECK(v.size() == 1); CHECK(v[0] == 3); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).insert(1, 7); }, [](auto const &v) { CHECK(v.size() == 3); CHECK(v[1] == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).emplace(1, 7); }, [](auto const &v) { CHECK(v.size() == 3); CHECK(v[1] == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { auto other = v; return std::move(v).concat(other); }, [](auto const &v) { CHECK(v.size() == 4); CHECK(v[2] == 2); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).concat(v); }, [](auto const &v) { CHECK(v.size() == 4); CHECK(v[2] == 2); });
}

TEMPLATE_TEST_CASE("audit: consuming list edits empty their sources", "[audit][persistent_null]", move_persistent_list_case, move_deep_persistent_list_case) {
	using C = TestType;
	auto const initial_size = C::make().size();
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).push_front(7); }, [=](auto const &v) { CHECK(v.size() == initial_size + 1); CHECK(v.front() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).emplace_front(7); }, [=](auto const &v) { CHECK(v.size() == initial_size + 1); CHECK(v.front() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).pop_front(); }, [=](auto const &v) { CHECK(v.size() == initial_size - 1); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).set(0, 7); }, [](auto const &v) { CHECK(v.front() == 7); });
}

TEST_CASE("audit: consuming heap edits allow source reassignment", "[audit][persistent_null]") {
	using C = move_persistent_heap_case;
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).push(7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.top() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).emplace(7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.top() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).pop(); }, [](auto const &v) { CHECK(v.empty()); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).push_range(std::array{7, 4}); }, [](auto const &v) { CHECK(v.size() == 3); CHECK(v.top() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { auto other = v; return std::move(v).meld(other); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.top() == 3); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).meld(v); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.top() == 3); });
}

TEMPLATE_TEST_CASE("audit: consuming array edits empty their sources", "[audit][persistent_null]", move_persistent_array_case, move_semi_persistent_array_case) {
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).set(1, 7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v[1] == 7); });
}

TEMPLATE_TEST_CASE("audit: consuming segment tree edits allow source reassignment", "[audit][persistent_null]", move_persistent_segment_tree_case, move_persistent_lazy_segment_tree_case) {
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).set(1, 7); }, [](auto const &v) { CHECK(v.at(1) == 7); });
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).update(1, [](int x) { return x + 4; }); }, [](auto const &v) { CHECK(v.at(1) == 7); });
	check_consuming_persistent_edit<TestType>([](auto &v) { auto other = v.set(1, 7); return std::move(v).copy_range(other, 1, 2); }, [](auto const &v) { CHECK(v.at(1) == 7); });
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).copy_range(v, 0, 2); }, [](auto const &v) { CHECK(v.fold() == 5); });
}

TEST_CASE("audit: consuming lazy segment tree apply allows source reassignment", "[audit][persistent_null]") {
	check_consuming_persistent_edit<move_persistent_lazy_segment_tree_case>([](auto &v) { return std::move(v).apply(1, 2, 4); }, [](auto const &v) { CHECK(v.at(1) == 7); });
}

TEMPLATE_TEST_CASE("audit: consuming treap edits allow source reassignment", "[audit][persistent_null]", move_plain_persistent_treap_case, move_persistent_treap_sequence_case, move_tagged_persistent_treap_case) {
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).push_back(7); }, [](auto const &v) { CHECK(v.size() == 3); CHECK(v.at(2) == 7); });
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).push_front(7); }, [](auto const &v) { CHECK(v.size() == 3); CHECK(v.at(0) == 7); });
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).insert(1, 7); }, [](auto const &v) { CHECK(v.size() == 3); CHECK(v.at(1) == 7); });
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).set(1, 7); }, [](auto const &v) { CHECK(v.at(1) == 7); });
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).erase(0, 1); }, [](auto const &v) { CHECK(v.size() == 1); CHECK(v.at(0) == 3); });
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).erase(0); }, [](auto const &v) { CHECK(v.size() == 1); CHECK(v.at(0) == 3); });
	auto check_split = [](auto const &parts) { CHECK(parts.first.size() == 1); CHECK(parts.second.size() == 1); CHECK(parts.first.at(0) == 2); CHECK(parts.second.at(0) == 3); };
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).split(1); }, check_split);
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).split_first(); }, check_split);
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).split_last(); }, check_split);
	check_consuming_persistent_edit<TestType>([](auto &v) { auto other = v; return std::move(v).concat(other); }, [](auto const &v) { CHECK(v.size() == 4); CHECK(v.at(2) == 2); });
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).concat(v); }, [](auto const &v) { CHECK(v.size() == 4); CHECK(v.at(2) == 2); });
}

TEST_CASE("audit: consuming tagged treap apply allows source reassignment", "[audit][persistent_null]") {
	check_consuming_persistent_edit<move_tagged_persistent_treap_case>([](auto &v) { return std::move(v).apply(0, 2, 4); }, [](auto const &v) { CHECK(v.at(1) == 7); CHECK(v.fold() == 7); });
}

TEMPLATE_TEST_CASE("audit: consuming DSU union empties its source", "[audit][persistent_null]", move_persistent_dsu_case, move_semi_persistent_dsu_case) {
	check_consuming_persistent_edit<TestType>([](auto &v) { return std::move(v).unite(0, 1); }, [](auto const &v) { CHECK(v.same(0, 1)); });
}

TEST_CASE("audit: consuming queue edits reset the popped count", "[audit][persistent_null]") {
	using C = move_persistent_queue_case;
	check_consuming_persistent_edit<C>([](auto &v) { v = v.push(4).pop(); return std::move(v).push(7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.front() == 4); CHECK(v.back() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { v = v.push(4).pop(); return std::move(v).emplace(7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.back() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { v = v.push(4).pop(); return std::move(v).pop(); }, [](auto const &v) { CHECK(v.empty()); });
}

TEST_CASE("audit: consuming deque edits reset the ring metadata", "[audit][persistent_null]") {
	using C = move_persistent_deque_case;
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).push_back(7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.back() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).push_front(7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.front() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).emplace_back(7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.back() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { return std::move(v).emplace_front(7); }, [](auto const &v) { CHECK(v.size() == 2); CHECK(v.front() == 7); });
	check_consuming_persistent_edit<C>([](auto &v) { v = v.push_front(4); return std::move(v).pop_front(); }, [](auto const &v) { CHECK(v.size() == 1); CHECK(v.front() == 3); });
	check_consuming_persistent_edit<C>([](auto &v) { v = v.push_front(4); return std::move(v).pop_back(); }, [](auto const &v) { CHECK(v.size() == 1); CHECK(v.front() == 4); });
}

TEST_CASE("audit: persistent moves keep non-default-constructible configuration", "[audit][move][persistent_configuration]") {
	// A captured callable has no default constructor; non-empty updates must still instantiate.
	int offset = 0; // Not a constant, so the lambdas below must capture it.
	auto operation = [offset](int a, int b) { return a + b + offset; };
	atl::persistent_treap_sequence<int, decltype(operation)> source(std::array{2, 3}, 0, operation);
	auto destination = std::move(source);
	CHECK(source.empty());
	CHECK(source.fold() == 0);
	CHECK(destination.push_back(4).fold() == 9);
	CHECK(source.push_back(4).push_back(5).fold() == 9);
	CHECK(source.concat(destination).fold() == 5);
	source = decltype(source)(std::array{7}, 0, operation);
	CHECK(source.at(0) == 7);

	auto order = [offset](int a, int b) { return a + offset > b; };
	atl::persistent_heap<int, decltype(order)> heap(std::array{2, 3}, order);
	auto transferred = std::move(heap);
	CHECK(heap.empty());
	CHECK(heap.root().empty());
	CHECK(transferred.push(1).top() == 1);
	CHECK(heap.meld(transferred).top() == 2);
	CHECK(heap.push(4).push(1).top() == 1);

	auto min_op = [offset](int a, int b) { return (std::min)(a, b) + offset; };
	atl::persistent_segment_tree<int, decltype(min_op)> segment(std::array{8, 3}, (std::numeric_limits<int>::max)(), min_op);
	auto moved_segment = std::move(segment);
	CHECK(segment.empty());
	CHECK(segment.fold() == (std::numeric_limits<int>::max)());
	segment.reserve(1);
	CHECK(moved_segment.set(1, 9).fold() == 8);

	auto mapping = [offset](int tag, int value) { return value == (std::numeric_limits<int>::max)() ? value : value + tag + offset; };
	atl::persistent_lazy_segment_tree<int, int, decltype(min_op), decltype(mapping), decltype(operation)> lazy(
		std::array{8, 3}, (std::numeric_limits<int>::max)(), 0, min_op, mapping, operation);
	auto moved_lazy = std::move(lazy);
	CHECK(lazy.empty());
	CHECK(lazy.fold() == (std::numeric_limits<int>::max)());
	lazy.reserve(1);
	CHECK(moved_lazy.apply(0, 2, 4).fold() == 7);
}

namespace {
	struct persistent_direction {
		bool is_min = false; ///< Select minimum rather than maximum ordering.

		int operator()(int a, int b) const { return is_min ? (std::min)(a, b) : (std::max)(a, b); }
	};

	struct persistent_affine_tag {
		int scale = 0;	///< Multiplicative coefficient; default construction is not the identity.
		int offset = 0; ///< Additive coefficient.
	};

	struct persistent_affine_mapping {
		int operator()(persistent_affine_tag tag, int value) const {
			if (value == (std::numeric_limits<int>::max)() || value == (std::numeric_limits<int>::lowest)()) return value;
			return tag.scale * value + tag.offset;
		}
	};

	struct persistent_affine_compose {
		persistent_affine_tag operator()(persistent_affine_tag f, persistent_affine_tag g) const {
			return {f.scale * g.scale, f.scale * g.offset + f.offset};
		}
	};

	struct configured_persistent_segment_case {
		using type = atl::persistent_segment_tree<int, persistent_direction>;

		static type make() { return type(std::array{8, 3, 6}, (std::numeric_limits<int>::max)(), {true}); }

		static type make_destination(bool is_empty) {
			return is_empty ? type(0, (std::numeric_limits<int>::lowest)(), {false})
							: type(std::array{12, 14}, (std::numeric_limits<int>::lowest)(), {false});
		}

		static void check_empty(type const &value) {
			CHECK(value.empty());
			CHECK(value.size() == 0);
			CHECK(value.fold() == (std::numeric_limits<int>::max)());
			CHECK(value.fold(0, 0) == (std::numeric_limits<int>::max)());
		}

		static void check_full(type const &value) {
			CHECK(value.size() == 3);
			CHECK(value.fold() == 3);
			CHECK(value.fold(0, 1) == 8);
			CHECK(value.set(1, 10).fold() == 6);
		}

		static void reuse(type &value) {
			// Fixed-size trees are rebuilt by assignment; reserve still uses the retained pool.
			value.reserve(2);
			check_empty(value.copy_range(value, 0, 0));
			value = make();
			check_full(value);
		}
	};

	struct configured_persistent_lazy_case {
		using type = atl::persistent_lazy_segment_tree<int, persistent_affine_tag, persistent_direction,
													   persistent_affine_mapping, persistent_affine_compose>;

		static type make() { return type(std::array{8, 3, 6}, (std::numeric_limits<int>::max)(), {1, 0}, {true}); }

		static type make_destination(bool is_empty) {
			return is_empty ? type(0, (std::numeric_limits<int>::lowest)(), {1, 0}, {false})
							: type(std::array{12, 14}, (std::numeric_limits<int>::lowest)(), {1, 0}, {false});
		}

		static void check_empty(type const &value) {
			CHECK(value.empty());
			CHECK(value.size() == 0);
			CHECK(value.fold() == (std::numeric_limits<int>::max)());
			CHECK(value.fold(0, 0) == (std::numeric_limits<int>::max)());
		}

		static void check_full(type const &value) {
			CHECK(value.size() == 3);
			CHECK(value.fold() == 3);
			CHECK(value.fold(0, 1) == 8);
			auto updated = value.apply(0, 3, {2, 1}).apply(1, 3, {3, 4});
			CHECK(updated.fold() == 17);
			CHECK(updated.at(1) == 25);
			CHECK(updated.at(2) == 43);
			CHECK(updated.fold(1, 3) == 25);
		}

		static void reuse(type &value) {
			value.reserve(2);
			check_empty(value.apply(0, 0, {2, 1}));
			check_empty(value.copy_range(value, 0, 0));
			value = make();
			check_full(value);
		}
	};

	struct configured_persistent_treap_case {
		using type = atl::persistent_treap_sequence<int, persistent_direction, persistent_affine_tag,
													persistent_affine_mapping, persistent_affine_compose>;

		static type make() { return type(std::array{8, 3, 6}, (std::numeric_limits<int>::max)(), {1, 0}, {true}, {}, {}); }

		static type make_destination(bool is_empty) {
			return is_empty ? type(std::array<int, 0>{}, (std::numeric_limits<int>::lowest)(), {1, 0}, {false}, {}, {})
							: type(std::array{12, 14}, (std::numeric_limits<int>::lowest)(), {1, 0}, {false}, {}, {});
		}

		static void check_empty(type const &value) {
			CHECK(value.empty());
			CHECK(value.size() == 0);
			CHECK(value.fold() == (std::numeric_limits<int>::max)());
			CHECK(value.fold(0, 0) == (std::numeric_limits<int>::max)());
		}

		static void check_full(type const &value) {
			CHECK(value.size() == 3);
			CHECK(value.fold() == 3);
			CHECK(value.fold(0, 1) == 8);
			auto updated = value.apply(0, 3, {2, 1}).apply(1, 3, {3, 4});
			CHECK(updated.fold() == 17);
			CHECK(updated.at(1) == 25);
			CHECK(updated.at(2) == 43);
			CHECK(updated.fold(1, 3) == 25);
		}

		static void reuse(type &value) {
			value.reserve(2);
			value = value.push_back(8);
			value = std::move(value).push_back(3).push_back(6);
			check_full(value);
			// The empty self-concat path must transfer its configured pool to the result.
			auto empty = value.erase(0, value.size());
			auto result = std::move(empty).concat(empty);
			check_empty(result);
			CHECK(result.push_back(8).push_back(3).fold() == 3);
		}
	};

	struct persistent_heap_direction {
		bool is_min = false; ///< Reverse the usual max-heap order.

		bool operator()(int a, int b) const { return is_min ? a > b : a < b; }
	};

	struct configured_persistent_heap_case {
		using type = atl::persistent_heap<int, persistent_heap_direction>;

		static type make() { return type(std::array{8, 3, 6}, persistent_heap_direction{true}); }

		static type make_destination(bool is_empty) {
			return is_empty ? type(persistent_heap_direction{false}) : type(std::array{12, 14}, persistent_heap_direction{false});
		}

		static void check_empty(type const &value) {
			CHECK(value.empty());
			CHECK(value.size() == 0);
			CHECK(value.root().empty());
		}

		static void check_full(type const &value) {
			CHECK(value.size() == 3);
			CHECK(value.top() == 3);
			CHECK(value.pop().top() == 6);
			CHECK(value.push(1).top() == 1);
		}

		static void reuse(type &value) {
			value.reserve(2);
			value = value.push(8);
			value = std::move(value).push(3).push(6);
			check_full(value);
			auto empty = value.pop().pop().pop();
			auto result = std::move(empty).meld(empty);
			check_empty(result);
			CHECK(result.push(8).push(3).top() == 3);
		}
	};

	template<typename Case>
	void check_configured_persistent_reuse(typename Case::type &source) {
		Case::check_empty(source);
		REQUIRE(source.arena_size() > 0);
		auto copied = source;
		Case::check_empty(copied);
		auto assigned = Case::make_destination(false);
		assigned = source;
		Case::check_empty(assigned);
		Case::reuse(source);
		Case::reuse(copied);
		Case::reuse(assigned);
	}
}

TEMPLATE_TEST_CASE("audit: configured persistent moves keep source configuration", "[audit][move][persistent_configuration]",
				   configured_persistent_segment_case, configured_persistent_lazy_case, configured_persistent_treap_case, configured_persistent_heap_case) {
	using container = typename TestType::type;
	STATIC_REQUIRE(std::is_nothrow_move_constructible_v<container>);
	STATIC_REQUIRE(std::is_nothrow_move_assignable_v<container>);
	auto source = TestType::make();
	SECTION("move construction") {
		container destination(std::move(source));
		TestType::check_full(destination);
		CHECK(source.arena_size() == destination.arena_size());
		check_configured_persistent_reuse<TestType>(source);
	}
	SECTION("move assignment into an empty destination") {
		auto destination = TestType::make_destination(true);
		destination = std::move(source);
		TestType::check_full(destination);
		CHECK(source.arena_size() == destination.arena_size());
		check_configured_persistent_reuse<TestType>(source);
	}
	SECTION("move assignment into a non-empty destination") {
		auto destination = TestType::make_destination(false);
		destination = std::move(source);
		TestType::check_full(destination);
		CHECK(source.arena_size() == destination.arena_size());
		check_configured_persistent_reuse<TestType>(source);
	}
	SECTION("self-move") {
		auto *alias = std::addressof(source);
		source = std::move(*alias);
		check_configured_persistent_reuse<TestType>(source);
	}
}

TEST_CASE("audit: empty meld and concat keep the receiver's pool in both overloads", "[audit][move][persistent_configuration]") {
	struct directed_less {
		bool reverse = false; ///< Compare descending instead of ascending.

		bool operator()(int a, int b) const { return reverse ? a > b : a < b; }
	};

	using heap = atl::persistent_heap<int, directed_less>;
	heap const a(std::vector<int>{}, directed_less{false});
	heap const b(std::vector<int>{}, directed_less{true});
	auto by_copy = a.meld(b).push(1).push(2);
	auto by_move = heap(a).meld(b).push(1).push(2);
	int const receiver_top = heap(std::vector<int>{}, directed_less{false}).push(1).push(2).top();
	CHECK(by_copy.top() == receiver_top);
	CHECK(by_move.top() == receiver_top);

	using sequence = atl::persistent_treap_sequence<int>;
	sequence s, t;
	auto const sibling = s.push_back(42);
	auto joined_copy = s.concat(t).push_back(7);
	auto joined_move = sequence(s).concat(t).push_back(7);
	CHECK(sibling.size() == 1);
	CHECK(joined_copy.arena_size() == joined_move.arena_size());
}

TEMPLATE_TEST_CASE("audit: copying a mutable persistent lvalue uses the copy constructor", "[audit][persistent_null]", atl::persistent_list<int>, atl::persistent_array<int>, atl::persistent_vector<int>, atl::semi_persistent_vector<int>,
				   atl::semi_persistent_array<int>) {
	TestType source(std::vector<int>{1, 2, 3});
	TestType copy(source);
	CHECK(copy.size() == 3);
	CHECK(copy[1] == 2);

	TestType moved_from(std::vector<int>{4});
	TestType sink(std::move(moved_from));
	TestType empty_copy(moved_from);
	CHECK(empty_copy.empty());
	CHECK(sink.size() == 1);
}

// static_vector keeps its implicit special members: its moved-from state is already consistent, and
// trivial copies keep it usable inside constant-evaluated arrays of optional rows (MSVC).
static_assert(std::is_trivially_copyable_v<atl::static_vector<int, 4>>);
