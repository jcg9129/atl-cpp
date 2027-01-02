#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/k_shortest_result.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl_test::simple_paths {
	using V = atl::graph::vertex_id;

	// Keep integral oracles exact even when long double has only 53 bits.
	template<typename Weight>
	using accumulator = std::conditional_t<std::floating_point<Weight>, long double, atl::uint128>;

	template<typename Weight>
	bool accumulate(accumulator<Weight> &sum, Weight weight) {
		if constexpr (std::floating_point<Weight>) {
			if (!std::isfinite(weight) || weight < 0) return false;
			sum += static_cast<long double>(weight);
			return std::isfinite(sum);
		} else {
			if constexpr (std::numeric_limits<Weight>::is_signed)
				if (weight < 0) return false;
			auto const value = atl::uint128(weight);
			if (value > (std::numeric_limits<atl::uint128>::max)() - sum) return false;
			sum += value;
			return true;
		}
	}

	template<typename Weight, typename Length>
	bool same_length(accumulator<Weight> sum, Length length) {
		if constexpr (!std::floating_point<Weight> && !std::floating_point<Length>) {
			if constexpr (std::numeric_limits<Length>::is_signed)
				if (length < 0) return false;
			return sum == atl::uint128(length);
		} else if constexpr (!std::floating_point<Weight>) {
			return static_cast<Length>(sum) == length;
		} else {
			return std::abs(sum - static_cast<long double>(length)) <= 1e-5L * (1 + sum);
		}
	}

	template<typename Weight>
	struct path {
		accumulator<Weight> length{};
		std::vector<V> ids;
	};

	template<typename Weight>
	std::vector<path<Weight>> exhaustive(V n, std::vector<atl::graph::arc<Weight>> const &edges, V source, V target) {
		std::vector<path<Weight>> result;
		std::vector<bool> used(n);
		std::vector<V> ids;
		auto dfs = [&](auto &&self, V v, accumulator<Weight> length) -> void {
			if (v == target) {
				result.push_back({length, ids});
				return;
			}
			used[v] = true;
			for (V id = 0; id < edges.size(); ++id) {
				auto const &e = edges[id];
				if (e.from != v || used[e.to]) continue;
				ids.push_back(id);
				auto next = length;
				REQUIRE(accumulate<Weight>(next, e.weight));
				self(self, e.to, next);
				ids.pop_back();
			}
			used[v] = false;
		};
		dfs(dfs, source, 0);
		std::ranges::sort(result, {}, &path<Weight>::length);
		return result;
	}

	template<typename Length>
	bool valid_offsets(atl::graph::k_shortest_result<Length> const &out) {
		return out.offsets.size() == out.lengths.size() + 1 && out.offsets.front() == 0
			&& std::ranges::is_sorted(out.offsets) && out.offsets.back() == out.edge_ids.size();
	}

	template<typename Weight, typename Length>
	bool valid_certificate(V n, std::vector<atl::graph::arc<Weight>> const &edges, V source, V target,
						   atl::graph::k_shortest_result<Length> const &out, std::vector<std::vector<V>> *sequences = nullptr) {
		// Check every offset before indexing, including boundaries of later paths.
		if (!valid_offsets(out) || !std::ranges::is_sorted(out.lengths) || source >= n || target >= n) return false;
		std::set<std::vector<V>> unique;
		for (std::size_t i = 0; i < out.lengths.size(); ++i) {
			V v = source;
			std::vector<bool> used(n);
			used[v] = true;
			accumulator<Weight> length{};
			std::vector<V> ids;
			for (auto j = out.offsets[i]; j < out.offsets[i + 1]; ++j) {
				auto const id = out.edge_ids[j];
				if (id >= edges.size()) return false;
				auto const &e = edges[id];
				if (e.from != v || e.to >= n || used[e.to]) return false;
				used[e.to] = true;
				v = e.to;
				if (!accumulate<Weight>(length, e.weight)) return false;
				ids.push_back(id);
			}
			if (v != target || !same_length<Weight>(length, out.lengths[i]) || !unique.insert(ids).second) return false;
			if (sequences) sequences->push_back(std::move(ids));
		}
		return true;
	}

	template<typename Weight, typename Length>
	std::vector<std::vector<V>> certify(V n, std::vector<atl::graph::arc<Weight>> const &edges, V source, V target,
										atl::graph::k_shortest_result<Length> const &out) {
		std::vector<std::vector<V>> sequences;
		REQUIRE(valid_certificate(n, edges, source, target, out, &sequences));
		return sequences;
	}

	// Non-asserting so a test can demonstrate rejection of an incorrectly ranked prefix.
	template<typename Weight, typename Length>
	bool valid_prefix_lengths(atl::graph::k_shortest_result<Length> const &out,
							  std::vector<path<Weight>> const &expected, std::size_t k) {
		auto const count = (std::min)(k, expected.size());
		if (out.lengths.size() != count) return false;
		for (std::size_t i = 0; i < count; ++i) {
			if constexpr (std::floating_point<Weight>) {
				if (static_cast<long double>(out.lengths[i]) != expected[i].length) return false;
			} else if (!same_length<Weight>(expected[i].length, out.lengths[i]))
				return false;
		}
		return true;
	}

	template<typename Weight, typename Length>
	void compare(V n, std::vector<atl::graph::arc<Weight>> const &edges, V source, V target, std::size_t k,
				 atl::graph::k_shortest_result<Length> const &out, std::vector<path<Weight>> const &expected) {
		auto const sequences = certify(n, edges, source, target, out);
		auto const count = (std::min)(k, expected.size());
		REQUIRE(valid_prefix_lengths(out, expected, k));
		if (count == 0) return;
		std::multiset<std::vector<V>> wanted, actual;
		for (auto const &p : expected)
			if (count == expected.size() || p.length < expected[count - 1].length) wanted.insert(p.ids);
		for (std::size_t i = 0; i < count; ++i)
			if (count == expected.size() || static_cast<accumulator<Weight>>(out.lengths[i]) < expected[count - 1].length) actual.insert(sequences[i]);
		REQUIRE(actual == wanted);
	}
}
