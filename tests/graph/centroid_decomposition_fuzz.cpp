#include <atl/graph/centroid_decomposition.hpp>
#include <array>
#include <bit>
#include <span>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::V;
	using Record = std::array<V, 4>;

	struct separator_event {
		V center, up;
		std::vector<Record> records;
		std::vector<int> weights;
		bool operator==(separator_event const &) const = default;
	};

	/** @brief Exhaust all possible separators of each induced component; memoized only for tiny forests. */
	unsigned minimum_height(gf::Rows const &rows, unsigned mask, std::vector<unsigned> &memo) {
		if (mask == 0) return 0;
		if (memo[mask] != 0) return memo[mask];
		std::vector<bool> allowed(rows.size());
		for (V v = 0; v < rows.size(); ++v) allowed[v] = (mask & (1u << v)) != 0;
		auto height_of_parts = [&](auto const &parts) {
			unsigned height = 0;
			for (auto const &part : parts) {
				unsigned bits = 0;
				for (auto v : part) bits |= 1u << v;
				height = (std::max)(height, minimum_height(rows, bits, memo));
			}
			return height;
		};
		auto const parts = gf::tree_components(rows, allowed);
		if (parts.size() > 1) return memo[mask] = height_of_parts(parts);
		unsigned best = unsigned(rows.size());
		for (V c = 0; c < rows.size(); ++c)
			if (allowed[c]) best = (std::min)(best, 1 + height_of_parts(gf::tree_components(rows, allowed, c)));
		return memo[mask] = best;
	}

	unsigned classic_height(gf::Rows const &rows, std::vector<bool> const &allowed) {
		unsigned result = 0;
		for (auto const &part : gf::tree_components(rows, allowed)) {
			std::vector<bool> component(rows.size());
			for (auto v : part) component[v] = true;
			auto const centers = gf::brute_centroids(rows, component);
			component[centers.front()] = false;
			result = (std::max)(result, 1 + classic_height(rows, component));
		}
		return result;
	}

	/** @brief Certify events using BFS after earlier separators are removed, then compare the direct parent API. */
	std::vector<separator_event> certify(gf::Rows const &rows, bool weighted) {
		auto const weights = gf::tree_weights(rows);
		auto const original = rows;
		std::vector<separator_event> events;
		auto collect = [&](V c, V up, std::span<g::centroid_vertex const> records, std::span<g::edge<int> const> edges) {
			REQUIRE_FALSE(records.empty());
			separator_event event{c, up, {}, {}};
			for (auto const &r : records) event.records.push_back({r.vertex, r.parent, r.depth, r.branch});
			if (weighted) {
				REQUIRE(edges.size() == records.size());
				REQUIRE(edges[0].to == 0);
				REQUIRE(edges[0].weight == 0);
				for (std::size_t i = 0; i < edges.size(); ++i) {
					if (i != 0) REQUIRE(edges[i].to == records[i].vertex);
					event.weights.push_back(edges[i].weight);
				}
			}
			events.push_back(std::move(event));
		};
		if (weighted) {
			auto visitor = f::reentrant_callback([&] {
				int sum = 0;
				for (auto const &row : weights)
					for (auto const &edge : row) sum += edge.weight;
				return std::pair{rows == original, sum};
			},
												 collect);
			g::centroid_visit(weights, [&](V c, V up, std::span<g::centroid_vertex const> records, std::span<g::edge<int> const> edges = {}) { visitor(c, up, records, edges); });
		} else {
			auto visitor = f::reentrant_callback([&] { return rows == original; }, [&](V c, V up, std::span<g::centroid_vertex const> records) { collect(c, up, records, {}); });
			g::centroid_visit(std::span<gf::Rows::value_type const>(rows), [&](V c, V up, std::span<g::centroid_vertex const> records) { visitor(c, up, records); });
		}
		REQUIRE(events.size() == rows.size());
		std::vector<bool> remaining(rows.size(), true);
		std::vector<V> last(rows.size(), g::none), parents(rows.size(), g::none), levels(rows.size());
		std::vector<std::vector<unsigned>> coverage(rows.size(), std::vector<unsigned>(rows.size()));
		std::size_t total = 0;
		unsigned height = 0;
		for (auto const &event : events) {
			auto const c = event.center;
			CAPTURE(c);
			REQUIRE(c < rows.size());
			REQUIRE(remaining[c]);
			REQUIRE(event.up == last[c]);
			parents[c] = event.up;
			levels[c] = event.up == g::none ? 1u : levels[event.up] + 1;
			height = (std::max)(height, unsigned(levels[c]));
			std::vector<V> expected;
			for (auto const &part : gf::tree_components(rows, remaining))
				if (std::ranges::find(part, c) != part.end()) expected = part;
			gf::tree_model const rooted(rows, c);
			REQUIRE_FALSE(event.records.empty());
			REQUIRE(event.records[0] == Record{c, g::none, 0, g::none});
			std::vector<V> actual;
			std::vector<bool> seen(rows.size());
			std::vector<int> folded(rows.size());
			std::vector<V> branch_root;
			V previous_branch = g::none;
			for (auto const &r : event.records) {
				auto const [v, p, depth, branch] = r;
				REQUIRE(v < rows.size());
				REQUIRE_FALSE(seen[v]);
				actual.push_back(v);
				if (v != c) {
					REQUIRE(p == rooted.parent[v]);
					REQUIRE(depth == rooted.depth[v]);
					REQUIRE(seen[p]);
					REQUIRE(branch != g::none);
					if (branch != previous_branch) {
						REQUIRE(branch == branch_root.size());
						branch_root.push_back(rooted.path(c, v)[1]);
						previous_branch = branch;
					}
					REQUIRE(rooted.path(c, v)[1] == branch_root[branch]);
					last[v] = c;
					if (weighted) {
						auto const i = actual.size() - 1;
						REQUIRE(event.weights[i] == gf::tree_edge_weight(weights, p, v));
						folded[v] = folded[p] + event.weights[i];
						REQUIRE(folded[v] == gf::tree_path_weight(rooted, weights, c, v));
					}
				}
				seen[v] = true;
			}
			std::ranges::sort(actual);
			std::ranges::sort(expected);
			REQUIRE(actual == expected);
			for (auto const &a : event.records)
				for (auto const &b : event.records)
					if (a[0] < b[0] && a[3] != b[3]) {
						REQUIRE(rooted.path(a[0], b[0]).size() - 1 == a[2] + b[2]);
						++coverage[a[0]][b[0]];
					}
			total += actual.size();
			remaining[c] = false;
		}
		gf::tree_model const model(rows);
		for (V u = 0; u < rows.size(); ++u)
			for (V v = u + 1; v < rows.size(); ++v) REQUIRE(coverage[u][v] == (model.root[u] == model.root[v] ? 1u : 0u));
		REQUIRE(g::centroid_decomposition(rows) == parents);
		auto row_view = rows | std::views::transform([](auto const &row) { return std::span<V const>(row); });
		REQUIRE(g::centroid_decomposition(row_view) == parents);
		REQUIRE(total <= rows.size() * std::bit_width(rows.size()));
		REQUIRE(height <= classic_height(rows, std::vector<bool>(rows.size(), true)));
		if (rows.size() <= 8) {
			std::vector<unsigned> memo(std::size_t(1) << rows.size());
			REQUIRE(height == minimum_height(rows, (1u << rows.size()) - 1, memo));
		}
		return events;
	}
}

TEST_CASE("centroid decomposition fuzz: independent separator components, parents and optimal heights", "[graph][fuzz][centroid]") {
	f::sequence([](auto &random, auto step) {
		auto rows = gf::shaped_tree(random, step, 10);
		if (step % 4 == 0) rows = gf::tree_forest(std::move(rows), random);
		if (step % 31 == 0) rows.clear();
		auto const first = certify(rows, step % 2 == 0);
		REQUIRE(certify(rows, step % 2 == 0) == first);
	},
				1000);
}

TEST_CASE("centroid decomposition fuzz: allocating APIs retry after partial visits", "[graph][fuzz][centroid][allocation]") {
	gf::Rows const rows{{1, 2, 3}, {0, 4}, {0}, {0}, {1}, {6}, {5}, {}};
	auto const expected = g::centroid_decomposition(rows);
	gf::allocation_retry([&] { return g::centroid_decomposition(rows); }, [&](auto const &out) { REQUIRE(out == expected); });
	auto const weights = gf::tree_weights(rows);
	for (bool weighted : {false, true}) {
		struct observations {
			std::vector<V> parents;
			std::vector<unsigned> calls;
		};

		auto run = [&](observations &out) {
			std::ranges::fill(out.parents, g::none);
			std::ranges::fill(out.calls, 0u);
			auto record = [&](V c, V up) { out.parents[c] = up; ++out.calls[c]; };
			if (weighted)
				g::centroid_visit(weights, [&](V c, V up, auto, std::span<g::edge<int> const>) { record(c, up); });
			else
				g::centroid_visit(rows, [&](V c, V up, std::span<g::centroid_vertex const>) { record(c, up); });
		};
		REQUIRE(f::allocation_sweep(
					[&] { return observations{std::vector<V>(rows.size()), std::vector<unsigned>(rows.size())}; },
					run,
					[&](auto &out, bool failed) {
						if (!failed) REQUIRE(out.parents == expected);
						run(out);
						REQUIRE(out.parents == expected);
						REQUIRE(std::ranges::all_of(out.calls, [](unsigned count) { return count == 1; }));
						certify(rows, weighted);
					})
				> 0);
	}
}

TEST_CASE("centroid decomposition fuzz: deeper paths and high-degree separator spans", "[graph][fuzz][centroid][limits]") {
	for (bool star : {false, true}) {
		gf::Rows rows(257);
		for (V v = 1; v < rows.size(); ++v) {
			V const p = star ? 0u : v - 1;
			rows[p].push_back(v);
			rows[v].push_back(p);
		}
		auto const parents = g::centroid_decomposition(rows);
		std::vector<V> last(rows.size(), g::none), levels(rows.size());
		std::size_t events = 0, total = 0, pairs = 0;
		g::centroid_visit(rows, [&](V c, V up, std::span<g::centroid_vertex const> records) {
			++events;
			total += records.size();
			REQUIRE(up == parents[c]);
			REQUIRE(up == last[c]);
			levels[c] = up == g::none ? 1u : levels[up] + 1;
			REQUIRE(levels[c] <= V(std::bit_width(rows.size())));
			for (auto const &r : records) {
				V const distance = star ? (r.vertex == c ? 0u : r.vertex == 0 || c == 0 ? 1u
																						: 2u)
										: (std::max)(r.vertex, c) - (std::min)(r.vertex, c);
				REQUIRE(r.depth == distance);
				if (r.vertex != c) last[r.vertex] = c;
				for (auto const &s : records)
					if (r.vertex < s.vertex && r.branch != s.branch) ++pairs;
			}
		});
		REQUIRE(events == rows.size());
		REQUIRE(total <= rows.size() * std::bit_width(rows.size()));
		REQUIRE(pairs == rows.size() * (rows.size() - 1) / 2);
	}
}
