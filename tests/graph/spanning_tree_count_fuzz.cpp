#include <atl/graph/spanning_tree_count.hpp>
#include <atl/nt/dynamic_mod_int.hpp>
#include <atl/nt/mod_int.hpp>
#include <array>
#include <forward_list>
#include "../expect_abort.hpp"
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace gf = atl_test::graph_fuzz;
	namespace fuzz = atl_test::fuzz;
	using gf::V;
	using count_prime_two = atl::mod_int32<2>;
	using count_prime_three = atl::mod_int32<3>;
	using count_prime_large = atl::mod_int32<998244353>;
	using count_mod_one = atl::mod_int32<1>;
	using count_mod_four = atl::mod_int32<4>;
	using count_mod_twelve = atl::mod_int32<12>;
	using count_wide_prime = atl::mod_int64<18446744073709551557ULL>;
	using count_wide_composite = atl::mod_int64<18446744073709551615ULL>;
	using count_dynamic = atl::dynamic_mod_int64<73>;

	struct tree_counts {
		std::uint64_t undirected = 0;
		std::vector<std::uint64_t> out, in;
	};

	/** @brief Enumerate (n-1)-edge subsets by distinct input IDs, including parallel copies. */
	tree_counts enumerate_trees(V n, std::vector<g::arc<>> const &edges) {
		REQUIRE(n >= 1);
		REQUIRE(edges.size() <= 10);
		tree_counts result{0, std::vector<std::uint64_t>(n), std::vector<std::uint64_t>(n)};
		for (std::uint64_t mask = 0; mask < (std::uint64_t(1) << edges.size()); ++mask) {
			if (std::uint32_t(std::popcount(mask)) != n - 1) continue;
			gf::forest_labels labels(n);
			bool tree = true;
			for (std::size_t i = 0; i < edges.size(); ++i)
				if ((mask >> i) & 1u) tree &= labels.join(edges[i].from, edges[i].to);
			if (!tree || labels.count != 1) continue;
			++result.undirected;
			for (V root = 0; root < n; ++root)
				for (bool reverse : {false, true}) {
					std::vector<bool> reached(n);
					std::vector<V> queue{root};
					reached[root] = true;
					for (std::size_t head = 0; head < queue.size(); ++head)
						for (std::size_t i = 0; i < edges.size(); ++i) {
							if (!((mask >> i) & 1u)) continue;
							V const from = reverse ? edges[i].to : edges[i].from;
							V const to = reverse ? edges[i].from : edges[i].to;
							if (from == queue[head] && !reached[to]) {
								reached[to] = true;
								queue.push_back(to);
							}
						}
					if (queue.size() == n) ++(reverse ? result.in[root] : result.out[root]);
				}
		}
		return result;
	}

	template<typename Z, typename R>
	void compare_counts(V n, R const &edges, tree_counts const &expected) {
		REQUIRE(g::count_spanning_trees<Z>(n, edges) == Z(expected.undirected));
		for (V root = 0; root < n; ++root) {
			REQUIRE(g::count_out_arborescences<Z>(n, edges, root) == Z(expected.out[root]));
			REQUIRE(g::count_in_arborescences<Z>(n, edges, root) == Z(expected.in[root]));
		}
	}

	template<typename R>
	concept counting_range = requires(R const &range) { g::count_spanning_trees<count_prime_two>(2, range); };
	static_assert(!counting_range<gf::InputOnly<g::arc<>>>);
}

TEMPLATE_TEST_CASE("tree count fuzz: subsets multigraphs all roots and modulus domains", "[graph][fuzz]", count_prime_two, count_prime_three, count_prime_large, count_mod_one, count_mod_four, count_mod_twelve) {
	fuzz::sequence([](auto &random, auto step) {
		auto const sample = gf::shaped_weighted<int>(random, step, 5, 10);
		V const n = (std::max)(sample.n, V(1)); // n=0 is outside the counting contract.
		std::vector<g::arc<>> edges;
		for (auto const &e : sample.edges) edges.push_back({e.from, e.to});
		auto const expected = enumerate_trees(n, edges);
		compare_counts<TestType>(n, edges, expected);
		// Input copies give each undirected edge its own ID, regardless of orientation.
		std::ranges::reverse(edges);
		for (auto &e : edges) std::swap(e.from, e.to);
		auto const reversed = enumerate_trees(n, edges);
		REQUIRE(reversed.undirected == expected.undirected);
		REQUIRE(reversed.out == expected.in);
		REQUIRE(reversed.in == expected.out);
		compare_counts<TestType>(n, std::span(edges), reversed);
		// Repeated large-to-singleton calls cannot retain matrix entries or roots.
		std::vector<g::arc<>> const loops{{0, 0}, {0, 0}};
		REQUIRE(g::count_spanning_trees<TestType>(1, loops) == TestType(1));
		REQUIRE(g::count_spanning_trees<TestType>(n, edges) == TestType(expected.undirected));
	},
				   1000);
}

TEST_CASE("tree count fuzz: forward ranges proxies callbacks and changing runtime moduli", "[graph][fuzz]") {
	std::array<std::uint64_t, 7> const moduli{1, 2, 4, 12, 101, 1'000'000'000, 1'000'000'007};
	fuzz::sequence([&](auto &random, auto step) {
		count_dynamic::set_mod(moduli[step % moduli.size()]);
		auto const sample = gf::shaped_weighted<int>(random, step, 5, 10);
		V const n = (std::max)(sample.n, V(1));
		std::vector<g::arc<>> edges;
		for (auto const &e : sample.edges) edges.push_back({e.from, e.to});
		auto const expected = enumerate_trees(n, edges);
		std::forward_list<g::arc<>> const forward(edges.begin(), edges.end());
		compare_counts<count_dynamic>(n, forward, expected);
		auto read = fuzz::reentrant_callback([&] { return edges.size(); }, [&](std::size_t i) { return edges[i]; });
		auto const proxy = std::views::iota(std::size_t(0), edges.size()) | std::views::transform(std::ref(read));
		compare_counts<count_dynamic>(n, proxy, expected);
		REQUIRE(g::count_spanning_trees<count_dynamic>(n, edges) == count_dynamic(expected.undirected));
	},
				   1000);
}

TEST_CASE("tree count fuzz: disconnected loops parallel multiplicities and 64-bit residues", "[graph][fuzz]") {
	// Three distinct copies of each path edge: every tree chooses one of each copy.
	std::vector<g::arc<>> edges;
	for (V v = 1; v < 5; ++v)
		for (int copy = 0; copy < 3; ++copy) edges.push_back({v - 1, v});
	for (V v = 0; v < 5; ++v) edges.push_back({v, v});
	auto exercise = [&]<typename Z>() {
		REQUIRE(g::count_spanning_trees<Z>(5, edges) == Z(81));
		REQUIRE(g::count_out_arborescences<Z>(5, edges, 0) == Z(81));
		REQUIRE(g::count_in_arborescences<Z>(5, edges, 4) == Z(81));
		REQUIRE(g::count_out_arborescences<Z>(5, edges, 4) == Z(0));
		REQUIRE(g::count_in_arborescences<Z>(5, edges, 0) == Z(0));
		REQUIRE(g::count_spanning_trees<Z>(6, edges) == Z(0));
		for (V root = 0; root < 6; ++root) {
			REQUIRE(g::count_out_arborescences<Z>(6, edges, root) == Z(0));
			REQUIRE(g::count_in_arborescences<Z>(6, edges, root) == Z(0));
		}
	};
	exercise.operator()<count_wide_prime>();
	exercise.operator()<count_wide_composite>();
	count_dynamic::set_mod((std::numeric_limits<std::uint64_t>::max)());
	exercise.operator()<count_dynamic>();
}

TEST_CASE("tree count fuzz: all allocating entry points retry after bad_alloc", "[graph][fuzz][allocations]") {
	std::vector<g::arc<>> const edges{{0, 1}, {1, 2}, {2, 0}, {2, 3}, {1, 3}, {0, 1}, {1, 1}};
	auto const expected = enumerate_trees(4, edges);
	auto exercise = [&]<typename Z>(auto const &range) {
		gf::allocation_retry([&] { return g::count_spanning_trees<Z>(4, range); }, [&](auto const &r) { REQUIRE(r == Z(expected.undirected)); });
		for (V root = 0; root < 4; ++root) {
			gf::allocation_retry([&] { return g::count_out_arborescences<Z>(4, range, root); }, [&](auto const &r) { REQUIRE(r == Z(expected.out[root])); });
			gf::allocation_retry([&] { return g::count_in_arborescences<Z>(4, range, root); }, [&](auto const &r) { REQUIRE(r == Z(expected.in[root])); });
		}
		compare_counts<Z>(4, range, expected);
	};
	exercise.operator()<count_prime_large>(edges);
	exercise.operator()<count_mod_twelve>(edges);
	std::forward_list<g::arc<>> const forward(edges.begin(), edges.end());
	count_dynamic::set_mod(12);
	exercise.operator()<count_dynamic>(forward);
}

TEST_CASE("tree count fuzz: zero is rejected singleton is one and wide sizes are checked", "[graph][fuzz]") {
	std::vector<g::arc<>> const empty;
	REQUIRE(g::count_spanning_trees<count_prime_three>(1, empty) == count_prime_three(1));
	REQUIRE(g::count_out_arborescences<count_prime_three>(1, empty, 0) == count_prime_three(1));
	REQUIRE(g::count_in_arborescences<count_prime_three>(1, empty, 0) == count_prime_three(1));
	REQUIRE(atl_test::aborts([&] { (void)g::count_spanning_trees<count_prime_three>(0, empty); }));
	REQUIRE(atl_test::aborts([&] { (void)g::count_out_arborescences<count_prime_three>(0, empty, 0); }));
	REQUIRE(atl_test::aborts([&] { (void)g::count_in_arborescences<count_prime_three>(0, empty, 0); }));
	if constexpr (sizeof(std::size_t) == sizeof(std::uint32_t)) {
		// The reduced square has 2^32 entries, so reject before multiplying in size_t or allocating.
		REQUIRE(atl_test::aborts([&] { (void)g::count_spanning_trees<count_prime_three>(65537, empty); }));
	}
	if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
		auto const oversized = std::size_t(1) << (sizeof(std::size_t) * 4); // 2^32 here, without a constant that truncates on 32-bit
		REQUIRE(atl_test::aborts([&] { (void)g::count_spanning_trees<count_prime_three>(oversized, empty); }));
	}
}
