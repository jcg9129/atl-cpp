#include <atl/experimental/graph/euler_trail_variants.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/euler_trail.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <cstddef>
#include <forward_list>
#include <ranges>
#include <span>
#include <vector>
#include "../fuzz_support.hpp"
#include "../graph_fuzz_support.hpp"
#include "euler_trail_test_support.hpp"

namespace et = euler_test;
namespace gf = atl_test::graph_fuzz;
namespace fuzz = atl_test::fuzz;
namespace g = atl::graph;
namespace ex = atl::experimental;

namespace {
	struct input_rows {
		std::vector<std::vector<et::indexed_edge>> const &rows;

		std::size_t vertex_count() const { return rows.size(); }

		auto out_edges(et::V u) const { return gf::InputOnly<et::indexed_edge>{std::span(rows[u])}; }
	};

	struct generated_rows {
		std::vector<std::vector<et::indexed_edge>> const &rows;

		std::size_t vertex_count() const { return rows.size(); }

		auto out_edges(et::V u) const {
			return std::views::iota(std::size_t(0), rows[u].size()) | std::views::transform([this, u](auto i) { return rows[u][i]; });
		}
	};

	auto compressed(std::vector<std::vector<et::indexed_edge>> const &rows) {
		std::vector<atl::uint32> offsets{0};
		std::vector<et::indexed_edge> flat;
		for (auto const &row : rows) {
			flat.insert(flat.end(), row.begin(), row.end());
			offsets.push_back(atl::uint32(flat.size()));
		}
		return g::csr<et::indexed_edge>::adopt(std::move(offsets), std::move(flat));
	}

	template<typename Range>
	void check_list(g::vertex_id n, et::Edges const &edges, Range const &input, bool is_undirected, bool is_expected) {
		et::validate(n, edges, is_undirected, is_undirected ? g::euler_trail_undirected(n, input) : g::euler_trail(n, input), is_expected);
		et::validate(n, edges, is_undirected, is_undirected ? ex::euler_trail_undirected_by_vector_rows(n, input) : ex::euler_trail_by_vector_rows(n, input), is_expected);
	}

	void check(g::vertex_id n, et::Edges const &edges) {
		for (bool is_undirected : {false, true}) {
			auto const is_expected = et::exists(n, edges, is_undirected);
			if (edges.size() <= 9) REQUIRE(is_expected == et::exhaustive(n, edges, is_undirected));
			check_list(n, edges, edges, is_undirected, is_expected);
			check_list(n, edges, std::forward_list<g::arc<>>(edges.begin(), edges.end()), is_undirected, is_expected);
			check_list(n, edges, std::span(edges), is_undirected, is_expected);
			auto const proxy = std::views::iota(std::size_t(0), edges.size()) | std::views::transform([&](auto id) { return edges[id]; });
			check_list(n, edges, proxy, is_undirected, is_expected);
			auto const rows = et::adjacency(n, edges, is_undirected);
			auto const csr = compressed(rows);
			et::validate(n, edges, is_undirected, is_undirected ? g::euler_trail_undirected(input_rows{rows}) : g::euler_trail(input_rows{rows}), is_expected);
			et::validate(n, edges, is_undirected, is_undirected ? g::euler_trail_undirected(generated_rows{rows}) : g::euler_trail(generated_rows{rows}), is_expected);
			et::validate(n, edges, is_undirected, is_undirected ? g::euler_trail_undirected(rows) : g::euler_trail(rows), is_expected);
			et::validate(n, edges, is_undirected, is_undirected ? g::euler_trail_undirected(csr) : g::euler_trail(csr), is_expected);
			et::validate(n, edges, is_undirected, is_undirected ? ex::euler_trail_undirected_by_vector_rows(csr) : ex::euler_trail_by_vector_rows(csr), is_expected);
			std::vector<et::V> out;
			out.reserve(100);
			auto const *data = out.data();
			auto const capacity = out.capacity();
			for (int repeat = 0; repeat < 2; ++repeat) {
				auto info = is_undirected ? g::euler_trail_undirected(n, edges, out) : g::euler_trail(n, edges, out);
				et::validate(n, edges, is_undirected, info, out, is_expected);
				info = is_undirected ? g::euler_trail_undirected(csr, out) : g::euler_trail(csr, out);
				et::validate(n, edges, is_undirected, info, out, is_expected);
				info = is_undirected ? ex::euler_trail_undirected_by_vector_rows(csr, out) : ex::euler_trail_by_vector_rows(csr, out);
				et::validate(n, edges, is_undirected, info, out, is_expected);
				info = is_undirected ? g::euler_trail_undirected(0, et::Edges{}, out) : g::euler_trail(0, et::Edges{}, out);
				et::validate(0, {}, is_undirected, info, out, true);
				REQUIRE(out.data() == data);
				REQUIRE(out.capacity() == capacity);
			}
		}
	}

	template<typename Weight>
	void weighted_check(g::vertex_id n, et::Edges const &edges) {
		std::vector<g::arc<Weight>> weighted;
		for (auto const &e : edges) weighted.push_back({e.from, e.to, Weight(17)});
		for (bool is_undirected : {false, true}) check_list(n, edges, weighted, is_undirected, et::exists(n, edges, is_undirected));
	}

	template<typename Range>
	concept accepts_list = requires(Range const &range) { g::euler_trail(2, range); g::euler_trail_undirected(2, range); };
	template<typename Graph>
	concept accepts_graph = requires(Graph const &net) { g::euler_trail(net); g::euler_trail_undirected(net); };
	static_assert(accepts_list<std::forward_list<g::arc<>>>);
	static_assert(!accepts_list<gf::InputOnly<g::arc<>>>);
	static_assert(accepts_graph<std::vector<std::vector<et::indexed_edge>>>);
	static_assert(!accepts_graph<g::csr<et::V>>);

	struct floating_id {
		et::V to{};
		double id{};
	};

	struct bool_id {
		et::V to{};
		bool id{};
	};

	static_assert(!accepts_graph<std::vector<std::vector<floating_id>>>);
	static_assert(!accepts_graph<std::vector<std::vector<bool_id>>>);
}

TEST_CASE("Euler trails fuzz: multigraphs against closure and exhaustive edge-subset walks", "[graph][euler][fuzz]") {
	fuzz::sequence([](auto &random, std::uint64_t step) {
		auto const n = g::vertex_id(random() % 8);
		et::Edges edges;
		for (auto const &e : gf::random_edges(random, n, std::size_t(random() % 15))) edges.push_back({e.from, e.to});
		if (n != 0 && step % 3 == 0) {
			edges.clear();
			auto const start = et::V(random() % n);
			auto u = start;
			for (std::size_t i = 0, m = std::size_t(random() % 12); i < m; ++i) {
				auto const v = et::V(random() % n);
				edges.push_back({u, v});
				u = v;
			}
			if (step % 2 == 0) edges.push_back({u, start});
			std::ranges::shuffle(edges.begin(), edges.end(), random);
		}
		check(n, edges);
		weighted_check<int>(n, edges);
		weighted_check<double>(n, edges);
		weighted_check<atl::int128>(n, edges);
	},
				   1000);
}

TEST_CASE("Euler trails fuzz: disconnected balanced components and shrinking output", "[graph][euler][fuzz]") {
	check(7, {{1, 1}, {3, 3}});
	check(7, {{1, 2}, {2, 1}, {3, 4}, {4, 3}});
	check(7, {{1, 2}, {1, 2}, {1, 2}, {1, 2}});
	check(7, {{1, 2}, {2, 1}, {1, 3}, {3, 1}, {1, 4}, {4, 1}, {1, 1}});
	check(0, {});
	check(7, {});
	std::vector<et::V> out(100, g::none);
	auto const capacity = out.capacity();
	et::Edges const balanced{{2, 3}, {3, 2}};
	REQUIRE(g::euler_trail(7, balanced, out).is_feasible);
	et::Edges const failure{{1, 1}, {3, 3}};
	REQUIRE_FALSE(g::euler_trail(7, failure, out).is_feasible);
	REQUIRE(out.empty());
	REQUIRE(out.capacity() == capacity);
}

TEST_CASE("Euler trails fuzz: allocation failures retry all entry points on unchanged input", "[graph][euler][fuzz][allocations]") {
	et::Edges const edges{{2, 1}, {1, 2}, {2, 2}, {2, 3}, {3, 2}};
	for (bool is_undirected : {false, true}) {
		auto const rows = compressed(et::adjacency(5, edges, is_undirected));
		auto verify = [&](auto const &result) { et::validate(5, edges, is_undirected, result, true); };
		gf::allocation_retry([&] { return is_undirected ? g::euler_trail_undirected(5, edges) : g::euler_trail(5, edges); }, verify);
		gf::allocation_retry([&] { return is_undirected ? g::euler_trail_undirected(rows) : g::euler_trail(rows); }, verify);
		gf::allocation_retry([&] { return is_undirected ? ex::euler_trail_undirected_by_vector_rows(5, edges) : ex::euler_trail_by_vector_rows(5, edges); }, verify);
		gf::allocation_retry([&] { return is_undirected ? ex::euler_trail_undirected_by_vector_rows(rows) : ex::euler_trail_by_vector_rows(rows); }, verify);
		for (unsigned form = 0; form < 4; ++form) {
			struct state {
				g::euler_trail_info info{};
				std::vector<et::V> ids{g::none};
			};

			auto call = [&](state &s) {
				if (form == 0) s.info = is_undirected ? g::euler_trail_undirected(5, edges, s.ids) : g::euler_trail(5, edges, s.ids);
				if (form == 1) s.info = is_undirected ? g::euler_trail_undirected(rows, s.ids) : g::euler_trail(rows, s.ids);
				if (form == 2) s.info = is_undirected ? ex::euler_trail_undirected_by_vector_rows(5, edges, s.ids) : ex::euler_trail_by_vector_rows(5, edges, s.ids);
				if (form == 3) s.info = is_undirected ? ex::euler_trail_undirected_by_vector_rows(rows, s.ids) : ex::euler_trail_by_vector_rows(rows, s.ids);
			};
			auto const count = fuzz::allocation_sweep([] { return state{}; }, call, [&](state &s, bool has_failed) {
				if (!has_failed) et::validate(5, edges, is_undirected, s.info, s.ids, true);
				call(s);
				et::validate(5, edges, is_undirected, s.info, s.ids, true); });
			REQUIRE(count > 0);
		}
	}
}
