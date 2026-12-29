#include <atl/graph/bipartite_matching.hpp>
#include <bit>
#include <forward_list>
#include <ranges>
#include <span>
#include <vector>
#include "../expect_abort.hpp"
#include "../graph_fuzz_support.hpp"
#include "matching_review_families.hpp"

namespace gf = atl_test::graph_fuzz;
namespace fuzz = atl_test::fuzz;
namespace g = atl::graph;
using gf::V;
using Edges = std::vector<g::arc<>>;

namespace {
	bool contains(Edges const &edges, V from, V to) {
		return std::ranges::any_of(edges, [&](auto const &edge) { return edge.from == from && edge.to == to; });
	}

	void certify(std::size_t left, std::size_t right, Edges const &edges, g::bipartite_matching_result const &result) {
		REQUIRE(result.left_pair.size() == left);
		REQUIRE(result.right_pair.size() == right);
		REQUIRE(result.size == gf::dfs_matching(left, right, edges));
		std::size_t count = 0;
		for (V u = 0; u < left; ++u)
			if (result.left_pair[u] != g::none) {
				V const v = result.left_pair[u];
				REQUIRE(v < right);
				REQUIRE(result.right_pair[v] == u);
				REQUIRE(contains(edges, u, v));
				++count;
			}
		REQUIRE(count == result.size);
		for (V v = 0; v < right; ++v)
			if (result.right_pair[v] != g::none) {
				REQUIRE(result.right_pair[v] < left);
				REQUIRE(result.left_pair[result.right_pair[v]] == v);
			}
	}

	void certify_set(std::size_t left, std::size_t right, Edges const &edges, g::bipartite_vertex_set const &set, std::size_t expected, bool cover) {
		REQUIRE(set.left.size() == left);
		REQUIRE(set.right.size() == right);
		REQUIRE(set.size == expected);
		std::size_t count = 0;
		for (auto bit : set.left) {
			REQUIRE(bit <= 1);
			count += bit;
		}
		for (auto bit : set.right) {
			REQUIRE(bit <= 1);
			count += bit;
		}
		REQUIRE(count == set.size);
		for (auto const &edge : edges) {
			if (cover)
				REQUIRE((set.left[edge.from] || set.right[edge.to]));
			else
				REQUIRE_FALSE((set.left[edge.from] && set.right[edge.to]));
		}
	}

	void certificates(std::size_t left, std::size_t right, Edges const &edges, g::bipartite_matching_result const &result) {
		certify(left, right, edges, result);
		auto const cover = g::minimum_vertex_cover(left, right, edges, result);
		auto const independent = g::maximum_independent_set(left, right, edges, result);
		certify_set(left, right, edges, cover, result.size, true);
		certify_set(left, right, edges, independent, left + right - result.size, false);
		for (std::size_t u = 0; u < left; ++u) REQUIRE(independent.left[u] == !cover.left[u]);
		for (std::size_t v = 0; v < right; ++v) REQUIRE(independent.right[v] == !cover.right[v]);
	}

	/** @brief Deleting an edge tests necessity; forcing it tests membership in an optimum. */
	std::vector<g::matching_edge> role_reference(std::size_t left, std::size_t right, Edges const &edges) {
		auto const maximum = gf::dfs_matching(left, right, edges);
		std::vector<g::matching_edge> roles;
		for (std::size_t i = 0; i < edges.size(); ++i) {
			Edges without, remaining;
			for (std::size_t j = 0; j < edges.size(); ++j) {
				if (i != j) without.push_back(edges[j]);
				if (edges[j].from != edges[i].from && edges[j].to != edges[i].to) remaining.push_back(edges[j]);
			}
			if (gf::dfs_matching(left, right, without) < maximum)
				roles.push_back(g::matching_edge::mandatory);
			else if (1 + gf::dfs_matching(left, right, remaining) == maximum)
				roles.push_back(g::matching_edge::allowed);
			else
				roles.push_back(g::matching_edge::forbidden);
		}
		return roles;
	}

	using Reach = std::vector<std::vector<bool>>;

	Reach closure(std::size_t n, Edges const &edges) {
		Reach reach(n, std::vector<bool>(n, false));
		for (auto const &edge : edges) reach[edge.from][edge.to] = true;
		for (std::size_t k = 0; k < n; ++k)
			for (std::size_t u = 0; u < n; ++u)
				for (std::size_t v = 0; v < n; ++v)
					reach[u][v] = reach[u][v] || (reach[u][k] && reach[k][v]);
		return reach;
	}

	/** @brief Check every link and reconstructed vertex, also bounding traversal length before calling an accessor. */
	template<typename Cover>
	void certify_partition(std::size_t n, Reach const &allowed, Cover const &result, std::vector<std::vector<V>> const &parts) {
		REQUIRE(result.next.size() == n);
		REQUIRE(result.prev.size() == n);
		REQUIRE(parts.size() == result.count);
		std::vector<bool> seen(n, false);
		V previous_start = 0;
		bool first = true;
		for (auto const &part : parts) {
			REQUIRE_FALSE(part.empty());
			REQUIRE(part.size() <= n);
			REQUIRE(part.front() < n);
			if (!first) REQUIRE(previous_start < part.front());
			first = false;
			previous_start = part.front();
			REQUIRE(result.prev[part.front()] == g::none);
			REQUIRE(result.next[part.back()] == g::none);
			for (std::size_t i = 0; i < part.size(); ++i) {
				V const u = part[i];
				REQUIRE(u < n);
				REQUIRE_FALSE(seen[u]);
				seen[u] = true;
				if (i + 1 < part.size()) {
					V const v = part[i + 1];
					REQUIRE(v < n);
					REQUIRE(result.next[u] == v);
					REQUIRE(result.prev[v] == u);
					REQUIRE(allowed[u][v]);
				}
			}
		}
		for (bool bit : seen) REQUIRE(bit);
	}

	template<typename Cover>
	void safe_links(std::size_t n, Cover const &result) {
		REQUIRE(result.next.size() == n);
		REQUIRE(result.prev.size() == n);
		for (V start = 0; start < n; ++start) {
			V at = start;
			for (std::size_t steps = 0; at != g::none; ++steps) {
				REQUIRE(at < n);
				REQUIRE(steps < n);
				at = result.next[at];
			}
		}
	}

	void dag_certificates(std::size_t n, Edges const &edges) {
		auto const reach = closure(n, edges);
		Reach adjacent(n, std::vector<bool>(n, false));
		Edges closed;
		for (auto const &edge : edges) adjacent[edge.from][edge.to] = true;
		for (V u = 0; u < n; ++u)
			for (V v = 0; v < n; ++v)
				if (reach[u][v]) closed.push_back({u, v});
		auto const paths = g::minimum_path_cover(n, edges);
		REQUIRE(paths.count == n - gf::dfs_matching(n, n, edges));
		safe_links(n, paths);
		certify_partition(n, adjacent, paths, paths.paths());
		REQUIRE(paths.paths() == paths.paths());
		auto const chains = g::minimum_chain_cover(n, edges);
		REQUIRE(chains.count == n - gf::dfs_matching(n, n, closed));
		safe_links(n, chains);
		certify_partition(n, reach, chains, chains.chains());
		REQUIRE(chains.chains() == chains.chains());
		REQUIRE(chains.antichain.size() == n);
		std::size_t count = 0, largest = 0;
		for (std::size_t u = 0; u < n; ++u) {
			REQUIRE(chains.antichain[u] <= 1);
			count += chains.antichain[u];
			for (std::size_t v = u + 1; v < n; ++v)
				if (chains.antichain[u] && chains.antichain[v]) REQUIRE_FALSE((reach[u][v] || reach[v][u]));
		}
		REQUIRE(count == chains.count);
		REQUIRE(n <= 8);
		for (unsigned mask = 0; mask < (1u << n); ++mask) {
			bool valid = true;
			for (std::size_t u = 0; u < n; ++u)
				for (std::size_t v = u + 1; v < n; ++v)
					if ((mask & (1u << u)) && (mask & (1u << v)) && (reach[u][v] || reach[v][u])) valid = false;
			if (valid) largest = (std::max)(largest, std::size_t(std::popcount(mask)));
		}
		REQUIRE(count == largest);
	}

	template<typename R>
	concept accepts_edges = requires(R const &range, g::bipartite_matching_result const &matching) {
		g::bipartite_matching(2, 2, range);
		g::minimum_vertex_cover(2, 2, range, matching);
		g::maximum_independent_set(2, 2, range, matching);
		g::matching_edge_roles(2, 2, range, matching);
		g::minimum_path_cover(2, range);
		g::minimum_chain_cover(2, range);
	};
	static_assert(accepts_edges<std::forward_list<g::arc<>>>);
	static_assert(!accepts_edges<gf::InputOnly<g::arc<>>>);
}

TEST_CASE("bipartite matching fuzz: sizes Konig and per-copy roles", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, std::uint64_t) {
		std::size_t const left = std::size_t(random() % 9), right = std::size_t(random() % 9);
		Edges edges;
		if (left && right)
			for (std::size_t i = 0, m = std::size_t(random() % 20); i < m; ++i) edges.push_back({V(random() % left), V(random() % right)});
		auto const matching = g::bipartite_matching(left, right, edges);
		certificates(left, right, edges, matching);
		auto const roles = g::matching_edge_roles(left, right, edges, matching);
		REQUIRE(roles == role_reference(left, right, edges));
		if (left <= 5 && right <= 5 && edges.size() <= 12) {
			auto const exhaustive = gf::enumerate_matchings(left, right, edges);
			REQUIRE(matching.size == exhaustive.size);
			for (std::size_t i = 0; i < edges.size(); ++i)
				REQUIRE(roles[i] == (exhaustive.occurrences[i] == 0 ? g::matching_edge::forbidden : exhaustive.occurrences[i] == exhaustive.count ? g::matching_edge::mandatory
																																				  : g::matching_edge::allowed));
		}
	},
				   1000);
}

TEST_CASE("bipartite matching fuzz: random DAG partitions and antichains", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, std::uint64_t) {
		std::size_t const n = std::size_t(random() % 9);
		std::vector<V> order(n);
		for (V v = 0; v < n; ++v) order[v] = v;
		std::shuffle(order.begin(), order.end(), random);
		Edges edges;
		unsigned const density = unsigned(random() % 4);
		for (std::size_t i = 0; i < n; ++i)
			for (std::size_t j = i + 1; j < n; ++j)
				if (random() % 4 < density) {
					edges.push_back({order[i], order[j]});
					if (random() % 4 == 0) edges.push_back(edges.back());
				}
		dag_certificates(n, edges);
	},
				   1000);
}

TEST_CASE("bipartite matching fuzz: augmenting paths dense and unbalanced families", "[graph][fuzz]") {
	for (std::size_t left : {std::size_t(0), std::size_t(1), std::size_t(6), std::size_t(24)})
		for (std::size_t right : {std::size_t(0), std::size_t(1), std::size_t(6), std::size_t(24)}) {
			Edges edges;
			for (V u = 0; u < left; ++u)
				for (V v = 0; v < right; ++v) edges.push_back({u, v});
			certificates(left, right, edges, g::bipartite_matching(left, right, edges));
			std::ranges::reverse(edges);
			certificates(left, right, edges, g::bipartite_matching(left, right, edges));
		}
	for (V n : {V(2), V(7), V(40)}) {
		Edges edges{{0, n - 1}};
		for (V v = 1; v < n; ++v) {
			edges.push_back({v, v - 1});
			edges.push_back({v, v});
		}
		certificates(n, n, edges, g::bipartite_matching(n, n, edges));
	}
	for (auto const &family : {matching_review::longer_paths(1), matching_review::longer_paths(2), matching_review::longer_paths(3)}) {
		auto const result = g::bipartite_matching(family.left, family.right, family.edges);
		REQUIRE(result.size == family.expected);
		certificates(family.left, family.right, family.edges, result);
	}
	for (V n : {V(0), V(1), V(6)}) {
		Edges path, dense;
		for (V u = 0; u < n; ++u)
			for (V v = u + 1; v < n; ++v) {
				dense.push_back({u, v});
				if (v == u + 1) path.push_back({u, v});
			}
		dag_certificates(n, path);
		dag_certificates(n, dense);
	}
}

TEST_CASE("bipartite matching fuzz: ranges callbacks and shrinking results", "[graph][fuzz]") {
	Edges const edges{{0, 0}, {0, 1}, {1, 0}, {1, 0}, {2, 1}};
	auto check = [&](auto const &range) {
		auto const result = g::bipartite_matching(3, 2, range);
		certificates(3, 2, edges, result);
		certify_set(3, 2, edges, g::minimum_vertex_cover(3, 2, range, result), 2, true);
		certify_set(3, 2, edges, g::maximum_independent_set(3, 2, range, result), 3, false);
		REQUIRE(g::matching_edge_roles(3, 2, range, result) == role_reference(3, 2, edges));
	};
	check(edges);
	check(std::span(edges));
	check(std::forward_list<g::arc<>>(edges.begin(), edges.end()));
	auto read = fuzz::reentrant_callback([&] { return edges[0].to; }, [&](std::size_t i) { return edges[i]; });
	check(std::views::iota(std::size_t(0), edges.size()) | std::views::transform(std::ref(read)));
	auto filtered = edges | std::views::filter([](auto const &) { return true; });
	check(std::ranges::subrange(filtered.begin(), filtered.end()));
	Edges const dag{{0, 1}, {1, 2}};
	std::forward_list<g::arc<>> const forward(dag.begin(), dag.end());
	REQUIRE(g::minimum_path_cover(3, forward).count == 1);
	REQUIRE(g::minimum_chain_cover(3, std::span(dag)).count == 1);
	auto result = g::bipartite_matching(8, 8, edges);
	auto cover = g::minimum_vertex_cover(8, 8, edges, result);
	auto independent = g::maximum_independent_set(8, 8, edges, result);
	auto roles = g::matching_edge_roles(8, 8, edges, result);
	auto paths = g::minimum_path_cover(8, dag);
	auto chains = g::minimum_chain_cover(8, dag);
	for (int repeat = 0; repeat < 2; ++repeat) {
		result = g::bipartite_matching(0, 1, Edges{});
		certificates(0, 1, Edges{}, result);
		cover = g::minimum_vertex_cover(0, 1, Edges{}, result);
		independent = g::maximum_independent_set(0, 1, Edges{}, result);
		roles = g::matching_edge_roles(0, 1, Edges{}, result);
		certify_set(0, 1, Edges{}, cover, 0, true);
		certify_set(0, 1, Edges{}, independent, 1, false);
		REQUIRE(roles.empty());
		paths = g::minimum_path_cover(0, Edges{});
		chains = g::minimum_chain_cover(0, Edges{});
		REQUIRE(paths.count == 0);
		REQUIRE(paths.next.empty());
		REQUIRE(paths.prev.empty());
		REQUIRE(paths.paths().empty());
		REQUIRE(chains.count == 0);
		REQUIRE(chains.next.empty());
		REQUIRE(chains.prev.empty());
		REQUIRE(chains.chains().empty());
		REQUIRE(chains.antichain.empty());
	}
}

TEST_CASE("bipartite matching fuzz: allocation retries for every entry and accessor", "[graph][fuzz][allocations]") {
	Edges const edges{{0, 0}, {0, 1}, {1, 0}, {1, 0}, {2, 1}};
	auto const matching = g::bipartite_matching(3, 2, edges);
	gf::allocation_retry([&] { return g::bipartite_matching(3, 2, edges); }, [&](auto const &r) { certify(3, 2, edges, r); });
	gf::allocation_retry([&] { return g::minimum_vertex_cover(3, 2, edges, matching); }, [&](auto const &r) { certify_set(3, 2, edges, r, 2, true); });
	gf::allocation_retry([&] { return g::maximum_independent_set(3, 2, edges, matching); }, [&](auto const &r) { certify_set(3, 2, edges, r, 3, false); });
	auto const roles = role_reference(3, 2, edges);
	gf::allocation_retry([&] { return g::matching_edge_roles(3, 2, edges, matching); }, [&](auto const &r) { REQUIRE(r == roles); });
	for (Edges const &dag : {Edges{{0, 1}, {1, 2}}, {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}}) {
		auto const reach = closure(4, dag);
		Reach adjacent(4, std::vector<bool>(4, false));
		for (auto const &edge : dag) adjacent[edge.from][edge.to] = true;
		auto const paths = g::minimum_path_cover(4, dag);
		auto const chains = g::minimum_chain_cover(4, dag);
		gf::allocation_retry([&] { return g::minimum_path_cover(4, dag); }, [&](auto const &r) { REQUIRE(r.count == paths.count); safe_links(4, r); certify_partition(4, adjacent, r, r.paths()); });
		gf::allocation_retry([&] { return g::minimum_chain_cover(4, dag); }, [&](auto const &r) { REQUIRE(r.count == chains.count); safe_links(4, r); certify_partition(4, reach, r, r.chains()); });
		gf::allocation_retry([&] { return paths.paths(); }, [&](auto const &r) { certify_partition(4, adjacent, paths, r); });
		gf::allocation_retry([&] { return chains.chains(); }, [&](auto const &r) { certify_partition(4, reach, chains, r); });
	}
}

TEST_CASE("bipartite matching fuzz: cheap 32-bit id and count boundaries", "[graph][fuzz]") {
	Edges const empty;
	REQUIRE(atl_test::aborts([&] { (void)g::bipartite_matching(g::none, 0, empty); }));
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_path_cover(g::none, empty); }));
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_chain_cover((std::size_t(1) << 30) - 1, empty); }));
	auto const excessive = std::views::iota(atl::uint64(0), atl::uint64(g::none) + 1) | std::views::transform([](auto) { return g::arc<>{0, 0}; });
	REQUIRE(atl_test::aborts([&] { (void)g::bipartite_matching(1, 1, excessive); }));
}
