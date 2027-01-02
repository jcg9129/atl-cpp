#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/k_shortest_result.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <set>
#include <utility>
#include <vector>

namespace atl_test::simple_paths {
	using V = atl::graph::vertex_id;

	struct path {
		long double length{};
		std::vector<V> ids;
	};

	template<typename Weight>
	std::vector<path> exhaustive(V n, std::vector<atl::graph::arc<Weight>> const &edges, V source, V target) {
		std::vector<path> result;
		std::vector<bool> used(n);
		std::vector<V> ids;
		auto dfs = [&](auto &&self, V v, long double length) -> void {
			if (v == target) {
				result.push_back({length, ids});
				return;
			}
			used[v] = true;
			for (V id = 0; id < edges.size(); ++id) {
				auto const &e = edges[id];
				if (e.from != v || used[e.to]) continue;
				ids.push_back(id);
				self(self, e.to, length + static_cast<long double>(e.weight));
				ids.pop_back();
			}
			used[v] = false;
		};
		dfs(dfs, source, 0);
		std::ranges::sort(result, {}, &path::length);
		return result;
	}

	template<typename Length>
	bool valid_offsets(atl::graph::k_shortest_result<Length> const &out) {
		return out.offsets.size() == out.lengths.size() + 1 && out.offsets.front() == 0
			&& std::ranges::is_sorted(out.offsets) && out.offsets.back() == out.edge_ids.size();
	}

	template<typename Weight, typename Length>
	std::vector<std::vector<V>> certify(V n, std::vector<atl::graph::arc<Weight>> const &edges, V source, V target,
										atl::graph::k_shortest_result<Length> const &out) {
		REQUIRE(valid_offsets(out)); // Validate ALL offsets before any indexing.
		REQUIRE(std::ranges::is_sorted(out.lengths));
		std::set<std::vector<V>> unique;
		std::vector<std::vector<V>> sequences;
		for (std::size_t i = 0; i < out.lengths.size(); ++i) {
			V v = source;
			std::vector<bool> used(n);
			used[v] = true;
			long double length = 0;
			std::vector<V> ids;
			for (auto j = out.offsets[i]; j < out.offsets[i + 1]; ++j) {
				auto const id = out.edge_ids[j];
				REQUIRE(id < edges.size());
				auto const &e = edges[id];
				REQUIRE(e.from == v);
				REQUIRE(e.to < n);
				REQUIRE_FALSE(used[e.to]);
				used[e.to] = true;
				v = e.to;
				length += static_cast<long double>(e.weight);
				ids.push_back(id);
			}
			REQUIRE(v == target);
			if constexpr (!std::floating_point<Weight> && !std::floating_point<Length>)
				REQUIRE(length == static_cast<long double>(out.lengths[i]));
			else
				REQUIRE(std::abs(length - static_cast<long double>(out.lengths[i])) <= 1e-5L * (1 + length));
			REQUIRE(unique.insert(ids).second);
			sequences.push_back(std::move(ids));
		}
		return sequences;
	}

	template<typename Weight, typename Length>
	void compare(V n, std::vector<atl::graph::arc<Weight>> const &edges, V source, V target, std::size_t k,
				 atl::graph::k_shortest_result<Length> const &out, std::vector<path> const &expected) {
		auto const sequences = certify(n, edges, source, target, out);
		auto const count = (std::min)(k, expected.size());
		REQUIRE(out.lengths.size() == count);
		for (std::size_t i = 0; i < count; ++i) REQUIRE(static_cast<long double>(out.lengths[i]) == expected[i].length);
		if (count == 0) return;
		std::multiset<std::vector<V>> wanted, actual;
		for (auto const &p : expected)
			if (count == expected.size() || p.length < expected[count - 1].length) wanted.insert(p.ids);
		for (std::size_t i = 0; i < count; ++i)
			if (count == expected.size() || static_cast<long double>(out.lengths[i]) < expected[count - 1].length) actual.insert(sequences[i]);
		REQUIRE(actual == wanted);
	}
}
