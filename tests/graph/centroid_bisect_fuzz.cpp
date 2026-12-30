#include <atl/graph/centroid_bisect.hpp>
#include <array>
#include <span>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::V;
	using Record = std::array<V, 3>;

	struct bisection_event {
		V center;
		std::array<std::vector<Record>, 2> groups;
		std::array<std::vector<int>, 2> weights;
		bool operator==(bisection_event const &) const = default;
	};

	std::vector<bisection_event> certify(gf::Rows const &rows, bool weighted) {
		auto const weights = gf::tree_weights(rows);
		auto const original = rows;
		gf::tree_model const initial(rows);
		std::vector<bisection_event> events;
		auto collect = [&](V c, std::span<g::visit const> a, std::span<g::visit const> b,
						   std::span<g::edge<int> const> ea, std::span<g::edge<int> const> eb) {
			bisection_event event{c, {}, {}};
			std::array const groups{a, b};
			std::array const edges{ea, eb};
			for (std::size_t side = 0; side < 2; ++side) {
				if (weighted) REQUIRE(groups[side].size() == edges[side].size());
				for (std::size_t i = 0; i < groups[side].size(); ++i) {
					auto const &r = groups[side][i];
					event.groups[side].push_back({r.vertex, r.parent, r.depth});
					if (weighted) {
						// Rerooted parent edges deliberately retain their initial BFS orientation.
						REQUIRE(r.vertex < rows.size());
						REQUIRE(edges[side][i].to == (initial.parent[r.vertex] == r.parent ? r.vertex : r.parent));
						event.weights[side].push_back(edges[side][i].weight);
					}
				}
			}
			events.push_back(std::move(event));
		};
		if (weighted) {
			auto visitor = f::reentrant_callback([&] { return rows == original; }, collect);
			auto row_view = weights | std::views::transform([](auto const &row) { return std::span<g::edge<int> const>(row); });
			g::centroid_bisect(row_view, [&](V c, std::span<g::visit const> a, std::span<g::visit const> b, std::span<g::edge<int> const> ea = {}, std::span<g::edge<int> const> eb = {}) { visitor(c, a, b, ea, eb); });
		} else {
			auto visitor = f::reentrant_callback([&] { return rows == original; }, [&](V c, auto a, auto b) { collect(c, a, b, {}, {}); });
			g::centroid_bisect(std::span<gf::Rows::value_type const>(rows), [&](V c, std::span<g::visit const> a, std::span<g::visit const> b) { visitor(c, a, b); });
		}
		// Independently account for the component splits. The library need not choose a particular centroid.
		std::vector<std::vector<V>> pending;
		std::size_t expected_events = 0;
		for (auto part : gf::tree_components(rows, std::vector<bool>(rows.size(), true)))
			if (part.size() > 2) {
				expected_events += part.size() - 2;
				std::ranges::sort(part);
				pending.push_back(std::move(part));
			}
		std::vector<std::vector<unsigned>> coverage(rows.size(), std::vector<unsigned>(rows.size()));
		for (auto const &event : events) {
			auto const c = event.center;
			CAPTURE(c);
			REQUIRE(c < rows.size());
			gf::tree_model const model(rows, c);
			std::vector<bool> allowed(rows.size());
			allowed[c] = true;
			std::vector<V> component{c};
			std::vector<int> folded(rows.size());
			std::size_t const mass = event.groups[0].size() + event.groups[1].size();
			for (std::size_t side = 0; side < 2; ++side) {
				auto const &group = event.groups[side];
				REQUIRE_FALSE(group.empty());
				REQUIRE(3 * group.size() >= mass);
				std::vector<bool> seen(rows.size());
				seen[c] = true;
				std::vector<V> child{c};
				for (std::size_t i = 0; i < group.size(); ++i) {
					auto const [v, p, depth] = group[i];
					REQUIRE(v < rows.size());
					REQUIRE_FALSE(allowed[v]);
					REQUIRE(p == model.parent[v]);
					REQUIRE(depth == model.depth[v]);
					REQUIRE(seen[p]);
					seen[v] = allowed[v] = true;
					component.push_back(v);
					child.push_back(v);
					if (weighted) {
						REQUIRE(event.weights[side][i] == gf::tree_edge_weight(weights, p, v));
						folded[v] = folded[p] + event.weights[side][i];
						REQUIRE(folded[v] == gf::tree_path_weight(model, weights, c, v));
					}
				}
				if (child.size() > 2) {
					std::ranges::sort(child);
					pending.push_back(std::move(child));
				}
			}
			std::ranges::sort(component);
			auto const found = std::ranges::find(pending, component);
			REQUIRE(found != pending.end());
			pending.erase(found);
			auto const candidates = gf::brute_centroids(rows, allowed);
			REQUIRE(std::ranges::find(candidates, c) != candidates.end());
			for (auto const &a : event.groups[0])
				for (auto const &b : event.groups[1]) {
					REQUIRE(model.path(a[0], b[0]).size() - 1 == a[2] + b[2]);
					if (weighted) REQUIRE(gf::tree_path_weight(model, weights, a[0], b[0]) == folded[a[0]] + folded[b[0]]);
					++coverage[(std::min)(a[0], b[0])][(std::max)(a[0], b[0])];
				}
		}
		REQUIRE(pending.empty());
		REQUIRE(events.size() == expected_events);
		for (V u = 0; u < rows.size(); ++u)
			for (V v = u + 1; v < rows.size(); ++v) REQUIRE(coverage[u][v] == (initial.path(u, v).size() > 2 ? 1u : 0u));
		return events;
	}
}

TEST_CASE("centroid bisection fuzz: brute centroids, balanced splits and exact path pair partition", "[graph][fuzz][centroid-bisect]") {
	f::sequence([](auto &random, auto step) {
		auto rows = gf::shaped_tree(random, step, 11);
		if (step % 4 == 0) rows = gf::tree_forest(std::move(rows), random);
		if (step % 31 == 0) rows.clear();
		auto const first = certify(rows, step % 2 == 0);
		REQUIRE(certify(rows, step % 2 == 0) == first);
	},
				1000);
}

TEST_CASE("centroid bisection fuzz: both callback forms recover from partial allocation failure", "[graph][fuzz][centroid-bisect][allocation]") {
	gf::Rows const rows{{1, 2, 3}, {0, 4}, {0}, {0}, {1}, {6}, {5}, {}};
	auto const weights = gf::tree_weights(rows);
	for (bool weighted : {false, true}) {
		auto run = [&](std::size_t &pairs) {
			pairs = 0;
			if (weighted)
				g::centroid_bisect(weights, [&](V, auto a, auto b, std::span<g::edge<int> const>, std::span<g::edge<int> const>) { pairs += a.size() * b.size(); });
			else
				g::centroid_bisect(rows, [&](V, std::span<g::visit const> a, std::span<g::visit const> b) { pairs += a.size() * b.size(); });
		};
		REQUIRE(f::allocation_sweep(
					[] { return std::size_t(0); }, run,
					[&](auto &pairs, bool failed) {
						// Five-vertex component: ten pairs minus its four edges; the other components add none.
						if (!failed) REQUIRE(pairs == 6);
						run(pairs);
						REQUIRE(pairs == 6);
						certify(rows, weighted);
					})
				> 0);
	}
}

TEST_CASE("centroid bisection fuzz: deeper paths and a repeatedly retained star center", "[graph][fuzz][centroid-bisect][limits]") {
	for (bool star : {false, true}) {
		gf::Rows rows(257);
		for (V v = 1; v < rows.size(); ++v) {
			V const p = star ? 0u : v - 1;
			rows[p].push_back(v);
			rows[v].push_back(p);
		}
		std::size_t events = 0, pairs = 0;
		g::centroid_bisect(rows, [&](V c, std::span<g::visit const> a, std::span<g::visit const> b) {
			++events;
			REQUIRE(3 * (std::min)(a.size(), b.size()) >= a.size() + b.size());
			for (auto group : {a, b})
				for (auto const &r : group) {
					V const distance = star ? (r.vertex == 0 || c == 0 ? 1u : 2u) : (std::max)(r.vertex, c) - (std::min)(r.vertex, c);
					REQUIRE(r.depth == distance);
				}
			pairs += a.size() * b.size();
		});
		REQUIRE(events == rows.size() - 2);
		REQUIRE(pairs == rows.size() * (rows.size() - 1) / 2 - (rows.size() - 1));
	}
}
