#include <atl/graph/ternarization.hpp>
#include <array>
#include <functional>
#include <span>
#include <tuple>
#include <type_traits>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace ternarization_fuzz_fixture {
	struct read_edge {
		atl::graph::vertex_id from, to;
		int value;
		std::function<int(atl::graph::vertex_id, atl::graph::vertex_id, int)> const *read;
	};
}

template<>
struct atl::graph::graph_traits<ternarization_fuzz_fixture::read_edge> {
	static int weight(ternarization_fuzz_fixture::read_edge const &element) {
		return (*element.read)(element.from, element.to, element.value);
	}
};

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::V;

	/** @brief BFS the output, then contract each fake into its nearest real ancestor. No library tree query is used. */
	template<typename Weight>
	void certify(gf::Rows const &rows, gf::WeightedRows const &weights, V root, g::ternarization<Weight> const &out) {
		auto const n = rows.size(), total = out.tree.vertex_count();
		REQUIRE(out.real_count == n);
		REQUIRE(out.root == root);
		REQUIRE(total >= n);
		REQUIRE(total < 2 * n);
		REQUIRE_FALSE(out.is_real(g::none));
		REQUIRE_FALSE(out.is_real(V(n)));
		std::size_t arcs = 0;
		for (V v = 0; v < total; ++v) {
			REQUIRE(out.is_real(v) == (v < n));
			auto const edges = out.tree.out_edges(v);
			REQUIRE(edges.size() <= (v == root ? 2u : 3u));
			arcs += edges.size();
			for (auto const &edge : edges) {
				REQUIRE(edge.to < total);
				REQUIRE(edge.to != v);
				unsigned reverse_count = 0;
				for (auto const &reverse : out.tree.out_edges(edge.to))
					if (reverse.to == v) {
						REQUIRE(reverse.weight == edge.weight);
						++reverse_count;
					}
				REQUIRE(reverse_count == 1);
			}
		}
		REQUIRE(arcs == 2 * (total - 1));
		std::vector<V> parent(total, g::none), queue{root};
		std::vector<Weight> parent_weight(total);
		parent[root] = root;
		for (std::size_t i = 0; i < queue.size(); ++i)
			for (auto const &edge : out.tree.out_edges(queue[i]))
				if (parent[edge.to] == g::none) {
					parent[edge.to] = queue[i];
					parent_weight[edge.to] = edge.weight;
					queue.push_back(edge.to);
				}
		REQUIRE(queue.size() == total); // Connected plus total-1 edges certifies a tree.
		gf::tree_model const model(rows, root);
		for (V v = 0; v < total; ++v) {
			if (v >= n) REQUIRE(parent_weight[v] == Weight{});
			if (v >= n || v == root) continue;
			V p = parent[v];
			while (p >= n) p = parent[p];
			REQUIRE(p == model.parent[v]);
			REQUIRE(parent_weight[v] == Weight(gf::tree_edge_weight(weights, p, v)));
		}
		// Independently sum weights along the unique output paths, including zero/negative real edges.
		for (V s = 0; s < n; ++s) {
			std::vector<bool> seen(total);
			std::vector<Weight> distances(total);
			queue.assign(1, s);
			seen[s] = true;
			for (std::size_t i = 0; i < queue.size(); ++i)
				for (auto const &edge : out.tree.out_edges(queue[i]))
					if (!seen[edge.to]) {
						seen[edge.to] = true;
						distances[edge.to] = distances[queue[i]] + edge.weight;
						queue.push_back(edge.to);
					}
			for (V v = 0; v < n; ++v) REQUIRE(distances[v] == Weight(gf::tree_path_weight(model, weights, s, v)));
		}
	}

	template<typename Weight>
	auto transformed_edge_snapshot(g::ternarization<Weight> const &out) {
		std::vector<std::tuple<V, V, Weight>> result;
		for (V u = 0; u < out.tree.vertex_count(); ++u)
			for (auto const &edge : out.tree.out_edges(u)) result.emplace_back(u, edge.to, edge.weight);
		return result;
	}
}

TEST_CASE("ternarization fuzz: contract fakes back to the original weighted tree", "[graph][fuzz][ternarization]") {
	gf::Rows const singleton(1);
	auto reused = g::ternarization_of<atl::int64>(singleton, 0);
	f::sequence([&](auto &random, auto step) {
		auto const rows = gf::shaped_tree(random, step);
		auto const weights = gf::tree_weights(rows);
		V const root = V(random() % rows.size());
		auto out = g::ternarization_of<atl::int64>(std::span<gf::WeightedRows::value_type const>(weights), root);
		certify(rows, weights, root, out);
		REQUIRE(transformed_edge_snapshot(g::ternarization_of<atl::int64>(weights, root)) == transformed_edge_snapshot(out));
		reused = out;
		certify(rows, weights, root, reused);
		auto moved = std::move(out);
		REQUIRE(out.tree.vertex_count() == 0);
		REQUIRE(out.root == g::none);
		REQUIRE(out.real_count == 0);
		REQUIRE_FALSE(out.is_real(0));
		out = std::move(moved);
		REQUIRE(moved.tree.vertex_count() == 0);
		REQUIRE(moved.root == g::none);
		REQUIRE(moved.real_count == 0);
		REQUIRE(transformed_edge_snapshot(out) == transformed_edge_snapshot(reused));
		if (step % 3 == 0) {
			auto units = weights;
			for (auto &row : units)
				for (auto &edge : row) edge.weight = 1;
			auto row_view = rows | std::views::transform([](auto const &row) { return std::span<V const>(row); });
			certify(rows, units, root, g::ternarization_of(row_view, root));
		}
		reused = g::ternarization_of<atl::int64>(singleton, 0);
		certify(singleton, gf::tree_weights(singleton), 0, reused);
	},
				1000);
}

TEST_CASE("ternarization fuzz: high degree and long paths in both rootings", "[graph][fuzz][ternarization][limits]") {
	for (bool star : {false, true}) {
		gf::Rows rows(129);
		for (V v = 1; v < rows.size(); ++v) {
			V const p = star ? 0u : v - 1;
			rows[p].push_back(v);
			rows[v].push_back(p);
		}
		auto const weights = gf::tree_weights(rows);
		for (V root : {0u, 128u}) certify(rows, weights, root, g::ternarization_of(weights, root));
	}
}

TEST_CASE("ternarization fuzz: construction and copying preserve matching metadata after bad_alloc", "[graph][fuzz][ternarization][allocation]") {
	gf::Rows const rows{{1, 2, 3, 4}, {0, 5}, {0}, {0}, {0}, {1}};
	auto const weights = gf::tree_weights(rows);
	gf::allocation_retry([&] { return g::ternarization_of(weights, 0); }, [&](auto const &out) { certify(rows, weights, 0, out); });
	gf::allocation_retry([&] { return g::ternarization_of<atl::int64>(weights, 5); }, [&](auto const &out) { certify(rows, weights, 5, out); });
	auto units = weights;
	for (auto &row : units)
		for (auto &edge : row) edge.weight = 1;
	gf::allocation_retry([&] { return g::ternarization_of(rows, 5); }, [&](auto const &out) { certify(rows, units, 5, out); });
	auto const source = g::ternarization_of(weights, 0);
	gf::allocation_retry([&] { return g::ternarization<int>(source); }, [&](auto const &out) { certify(rows, weights, 0, out); });
	gf::Rows const small{{1}, {0}};
	auto const small_weights = gf::tree_weights(small);
	REQUIRE(f::allocation_sweep(
				[&] { return g::ternarization_of(small_weights, 1); },
				[&](auto &out) { out = source; },
				[&](auto &out, bool failed) {
					if (failed)
						certify(small, small_weights, 1, out);
					else
						certify(rows, weights, 0, out);
					out = source;
					certify(rows, weights, 0, out);
				})
			> 0);
}

TEST_CASE("ternarization fuzz: weight accessors observe the graph and their own inputs", "[graph][fuzz][ternarization]") {
	gf::Rows const rows{{1, 2, 3}, {0, 4}, {0}, {0}, {1}};
	auto const weights = gf::tree_weights(rows);
	std::vector<std::vector<ternarization_fuzz_fixture::read_edge>> observed(rows.size());
	std::size_t reads = 0;
	std::function<int(V, V, int)> accessor = f::reentrant_callback(
		[&] { return std::pair{observed.size(), weights.size()}; },
		[&](V u, V v, int value) {
			REQUIRE(value == gf::tree_edge_weight(weights, u, v));
			REQUIRE(std::ranges::any_of(observed[u], [&](auto const &element) { return element.to == v && element.value == value; }));
			++reads;
			return value;
		});
	for (V u = 0; u < rows.size(); ++u)
		for (auto const &edge : weights[u]) observed[u].push_back({u, edge.to, edge.weight, &accessor});
	certify(rows, weights, 3, g::ternarization_of(observed, 3));
	REQUIRE(reads > 0);
}
