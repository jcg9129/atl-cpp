#pragma once
#include <atl/graph/euler_trail.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
#include <ranges>
#include <vector>

namespace euler_test {
	namespace g = atl::graph;
	using V = g::vertex_id;
	using Edges = std::vector<g::arc<>>;

	struct indexed_edge {
		V to{};
		V id{};
	};

	inline auto adjacency(g::vertex_id n, Edges const &edges, bool is_undirected) {
		std::vector<std::vector<indexed_edge>> rows(n);
		for (V id = 0; id < edges.size(); ++id) {
			auto const &e = edges[id];
			rows[e.from].push_back({e.to, id});
			if (is_undirected) rows[e.to].push_back({e.from, id});
		}
		// Different row order and list order must preserve the identity contract.
		for (auto &row : rows) std::ranges::reverse(row);
		return rows;
	}

	/** @brief Independent existence test by degree counts and transitive weak closure. */
	inline bool exists(g::vertex_id n, Edges const &edges, bool is_undirected) {
		std::vector<int> in(n), out(n);
		std::vector<std::vector<bool>> reach(n, std::vector<bool>(n));
		for (auto const &e : edges) {
			++out[e.from];
			++in[e.to];
			reach[e.from][e.to] = reach[e.to][e.from] = true;
		}
		for (std::size_t k = 0; k < n; ++k)
			for (std::size_t u = 0; u < n; ++u)
				for (std::size_t v = 0; v < n; ++v) reach[u][v] = reach[u][v] || (reach[u][k] && reach[k][v]);
		unsigned positive = 0, negative = 0, odd = 0;
		for (std::size_t u = 0; u < n; ++u) {
			odd += unsigned((in[u] + out[u]) % 2);
			if (out[u] - in[u] == 1)
				++positive;
			else if (in[u] - out[u] == 1)
				++negative;
			else if (!is_undirected && out[u] != in[u])
				return false;
			for (std::size_t v = 0; v < n; ++v)
				if (u != v && in[u] + out[u] != 0 && in[v] + out[v] != 0 && !reach[u][v]) return false;
		}
		return is_undirected ? odd == 0 || odd == 2 : (positive == 0 && negative == 0) || (positive == 1 && negative == 1);
	}

	/** @brief Exhaust every edge subset and current vertex, without using degree/connectivity criteria. */
	inline bool exhaustive(g::vertex_id n, Edges const &edges, bool is_undirected) {
		REQUIRE(edges.size() <= 9);
		if (edges.empty()) return true;
		auto const masks = std::size_t(1) << edges.size();
		std::vector<std::vector<bool>> reachable(masks, std::vector<bool>(n));
		for (std::size_t u = 0; u < n; ++u) reachable[0][u] = true;
		for (std::size_t mask = 0; mask < masks; ++mask)
			for (std::size_t u = 0; u < n; ++u)
				if (reachable[mask][u])
					for (std::size_t id = 0; id < edges.size(); ++id)
						if ((mask & (std::size_t(1) << id)) == 0) {
							auto const &e = edges[id];
							auto const next = mask | (std::size_t(1) << id);
							if (e.from == u) reachable[next][e.to] = true;
							if (is_undirected && e.to == u) reachable[next][e.from] = true;
						}
		return std::ranges::any_of(reachable.back(), [](bool bit) { return bit; });
	}

	/** @brief Validate identity, walking direction, canonical start, and the required endpoint. */
	inline void validate(g::vertex_id n, Edges const &edges, bool is_undirected, g::euler_trail_info info, std::vector<V> const &ids, bool is_expected) {
		REQUIRE(info.is_feasible == is_expected);
		if (!info.is_feasible || edges.empty()) {
			REQUIRE(info.start == g::none);
			REQUIRE(ids.empty());
			return;
		}
		REQUIRE(info.start < n);
		REQUIRE(ids.size() == edges.size());
		std::vector<std::size_t> in(n), out(n);
		for (auto const &e : edges) {
			++out[e.from];
			++in[e.to];
		}
		V first = g::none, last = g::none;
		for (V u = 0; u < n; ++u) {
			if (in[u] + out[u] != 0 && first == g::none) first = u;
			if (is_undirected && (in[u] + out[u]) % 2 != 0) {
				if (last == g::none) first = u;
				last = u;
			}
			if (!is_undirected && out[u] > in[u]) first = u;
			if (!is_undirected && in[u] > out[u]) last = u;
		}
		if (last == g::none) last = first;
		REQUIRE(info.start == first);
		std::vector<bool> used(edges.size());
		V at = info.start;
		for (auto id : ids) {
			REQUIRE(id < edges.size());
			REQUIRE_FALSE(used[id]);
			used[id] = true;
			auto const &e = edges[id];
			if (is_undirected && e.to == at)
				at = e.from;
			else {
				REQUIRE(e.from == at);
				at = e.to;
			}
		}
		REQUIRE(at == last);
	}

	inline void validate(g::vertex_id n, Edges const &edges, bool is_undirected, g::euler_trail_result const &result, bool is_expected) {
		validate(n, edges, is_undirected, {result.is_feasible, result.start}, result.edge_ids, is_expected);
	}
}
