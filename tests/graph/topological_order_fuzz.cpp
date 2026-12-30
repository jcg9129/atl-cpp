#include <atl/graph/csr.hpp>
#include <atl/graph/topological_order.hpp>
#include <algorithm>
#include <functional>
#include <list>
#include <queue>
#include <span>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::Rows;
	using gf::V;

	/** @brief Recursive three-colour cycle model, with no indegree bookkeeping. */
	bool cyclic(Rows const &rows) {
		std::vector<unsigned> colour(rows.size());
		auto visit = [&](auto &&self, V u) -> bool {
			colour[u] = 1;
			for (auto v : rows[u])
				if (colour[v] == 1 || (colour[v] == 0 && self(self, v))) return true;
			colour[u] = 2;
			return false;
		};
		for (V u = 0; u < rows.size(); ++u)
			if (colour[u] == 0 && visit(visit, u)) return true;
		return false;
	}

	/** @brief Plain ready queue Kahn; separate containers for counters, ready ids and output. */
	template<typename Compare>
	std::vector<V> kahn(Rows const &rows, Compare cmp, bool fifo = false) {
		std::vector<std::size_t> degree(rows.size());
		for (auto const &row : rows)
			for (auto v : row) ++degree[v];
		auto reverse = [&](V a, V b) { return cmp(b, a); };
		std::priority_queue<V, std::vector<V>, decltype(reverse)> heap(reverse);
		std::queue<V> queue;
		auto push = [&](V v) { if (fifo) queue.push(v); else heap.push(v); };
		for (V v = 0; v < rows.size(); ++v)
			if (degree[v] == 0) push(v);
		std::vector<V> order;
		while (fifo ? !queue.empty() : !heap.empty()) {
			V const u = fifo ? queue.front() : heap.top();
			if (fifo)
				queue.pop();
			else
				heap.pop();
			order.push_back(u);
			for (auto v : rows[u])
				if (--degree[v] == 0) push(v);
		}
		if (order.size() != rows.size()) order.clear();
		return order;
	}

	void check(Rows const &rows, g::topological_order_result const &out) {
		bool const cycle = cyclic(rows);
		REQUIRE(bool(out) == !cycle);
		std::vector<bool> seen(rows.size());
		if (cycle) {
			REQUIRE(out.order.empty());
			REQUIRE_FALSE(out.cycle.empty());
			for (std::size_t i = 0; i < out.cycle.size(); ++i) {
				auto const u = out.cycle[i], v = out.cycle[(i + 1) % out.cycle.size()];
				REQUIRE(u < rows.size());
				REQUIRE_FALSE(seen[u]);
				seen[u] = true;
				REQUIRE(std::ranges::find(rows[u], v) != rows[u].end());
			}
		} else {
			REQUIRE(out.cycle.empty());
			REQUIRE(out.order.size() == rows.size());
			std::vector<std::size_t> position(rows.size());
			for (std::size_t i = 0; i < out.order.size(); ++i) {
				auto const v = out.order[i];
				REQUIRE(v < rows.size());
				REQUIRE_FALSE(seen[v]);
				seen[v] = true;
				position[v] = i;
			}
			for (V u = 0; u < rows.size(); ++u)
				for (auto v : rows[u]) REQUIRE(position[u] < position[v]);
		}
	}
}

TEST_CASE("topological fuzz: cycle witnesses and FIFO and lexicographic orders", "[graph][fuzz][topological]") {
	g::topological_order_result reused;
	f::sequence([&](auto &random, auto step) {
		auto const rows = gf::shaped_rows(random, step);
		auto exercise = [&](auto const &graph) {
			auto const fifo = g::topological_order(graph);
			check(rows, fifo);
			REQUIRE(fifo.order == kahn(rows, std::less<>{}, true));
			g::topological_order(graph, reused);
			check(rows, reused);
			REQUIRE(reused.order == fifo.order);
			g::topological_order(graph, reused);
			check(rows, reused);
			auto compare = [&](auto cmp) {
				auto const expected = kahn(rows, cmp);
				auto const out = g::lexicographic_topological_order(graph, cmp);
				check(rows, out);
				REQUIRE(out.order == expected);
				g::lexicographic_topological_order(graph, cmp, reused);
				check(rows, reused);
				REQUIRE(reused.order == expected);
			};
			compare(std::less<>{});
			compare(std::greater<>{});
			auto cmp = f::reentrant_callback([&] { return rows.size(); }, [&](V u, V v) { return std::pair(rows[u].size(), u) < std::pair(rows[v].size(), v); });
			compare(cmp);
			check(rows, g::lexicographic_topological_order(graph));
		};
		exercise(rows);
		exercise(g::csr<V>(rows.size(), gf::numbered_arcs(rows)));
		auto generated = g::implicit_graph(rows.size(), [&](V u) { return rows[u]; });
		exercise(generated);
		std::vector<std::span<V const>> spans;
		std::vector<std::list<V>> forward;
		for (auto const &row : rows) {
			spans.emplace_back(row);
			forward.emplace_back(row.begin(), row.end());
		}
		check(rows, g::topological_order(spans));
		check(rows, g::topological_order(forward));
	});
}

TEST_CASE("topological fuzz: retry every allocation in owning and reuse entry points", "[graph][fuzz][allocation]") {
	for (Rows const &rows : {Rows{{1, 2, 2}, {3}, {3}, {}}, Rows{{1}, {2}, {0}, {}}}) {
		auto const generated = g::implicit_graph(rows.size(), [&](V u) { return rows[u]; });
		for (int operation = 0; operation < 4; ++operation) {
			f::allocation_sweep(
				[] { return g::topological_order_result{}; },
				[&](auto &out) {
					if (operation == 0) out = g::topological_order(generated);
					if (operation == 1) g::topological_order(generated, out);
					if (operation == 2) out = g::lexicographic_topological_order(generated);
					if (operation == 3) g::lexicographic_topological_order(generated, std::greater<>{}, out);
				},
				[&](auto &out, bool) {
					g::topological_order(generated, out);
					check(rows, out);
					g::lexicographic_topological_order(generated, std::greater<>{}, out);
					check(rows, out);
					REQUIRE(out.order == kahn(rows, std::greater<>{}));
					g::topological_order(Rows{}, out);
					check({}, out);
				});
		}
	}
}

TEST_CASE("topological fuzz: degree selection across the 32-bit count boundary", "[graph][fuzz][limits]") {
	atl::uint64 const limit = g::none;
	for (auto count : {limit - 1, limit, limit + 1}) {
		auto row = std::views::iota(atl::uint64(0), count);
		REQUIRE(g::detail::topological_order_row_size(row) == count);
		auto graph = g::implicit_graph(1, [=](V) {
			return std::views::iota(atl::uint64(0), count) | std::views::transform([](auto) { return V(0); });
		});
		REQUIRE(g::detail::topological_order_small_degrees(graph) == (count <= limit));
	}
	auto sum = g::implicit_graph(2, [=](V v) {
		return std::views::iota(atl::uint64(0), v == 0 ? limit - 1 : 2) | std::views::transform([](auto) { return V(0); });
	});
	REQUIRE_FALSE(g::detail::topological_order_small_degrees(sum));
}
