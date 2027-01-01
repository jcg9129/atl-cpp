#include <atl/graph/k_shortest_walks.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <queue>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>
#include "../fuzz_support.hpp"
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace gf = atl_test::graph_fuzz;
	namespace fuzz = atl_test::fuzz;
	using V = g::vertex_id;

	// Independent uniform-cost enumeration of walk prefixes. At most k arrivals
	// at each vertex suffice for the first k answers, even with zero-cost cycles.
	// The length bound also tests exhaustion without expanding irrelevant walks.
	template<typename Weight>
	std::vector<double> brute(V n, std::vector<g::arc<Weight>> const &edges, V source, V target, std::size_t k, double bound) {
		std::vector<std::size_t> pops(n);
		std::vector<double> result;
		using Entry = std::pair<double, V>;
		std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
		queue.emplace(0, source);
		while (!queue.empty() && result.size() < k) {
			auto const [length, v] = queue.top();
			queue.pop();
			if (length > bound) break;
			if (pops[v]++ >= k) continue;
			if (v == target) result.push_back(length);
			for (auto const &e : edges)
				if (e.from == v) queue.emplace(length + double(e.weight), e.to);
		}
		return result;
	}

	template<typename Weight, typename Length>
	void certify(std::vector<g::arc<Weight>> const &edges, V source, V target, g::k_shortest_walks_result<Length> const &out) {
		REQUIRE(std::ranges::is_sorted(out.lengths));
		REQUIRE(out.offsets.size() == out.lengths.size() + 1);
		REQUIRE(out.offsets.front() == 0);
		REQUIRE(out.offsets.back() == out.edge_ids.size());
		for (std::size_t i = 0; i < out.lengths.size(); ++i) {
			REQUIRE(out.offsets[i] <= out.offsets[i + 1]);
			auto v = source;
			long double length = 0;
			for (auto j = out.offsets[i]; j < out.offsets[i + 1]; ++j) {
				auto const id = out.edge_ids[j];
				REQUIRE(id < edges.size());
				REQUIRE(edges[id].from == v);
				v = edges[id].to;
				length += edges[id].weight;
			}
			REQUIRE(v == target);
			REQUIRE(std::abs(length - static_cast<long double>(out.lengths[i])) <= 1e-5L * (1 + length));
		}
	}

	template<typename Sum, typename Weight>
	void compare(V n, std::vector<g::arc<Weight>> const &edges, V source, V target, std::size_t k) {
		auto const out = g::k_shortest_walks<Sum>(n, edges, source, target, k);
		certify(edges, source, target, out);
		REQUIRE(g::k_shortest_walks<Sum>(n, edges, source, target, k, g::lengths_only) == out.lengths);
		// All generated weights are multiples of 1/4; exactly representable here.
		auto const expected = brute(n, edges, source, target, k, 1000000);
		REQUIRE(out.lengths.size() == expected.size());
		for (std::size_t i = 0; i < expected.size(); ++i) REQUIRE(double(out.lengths[i]) == expected[i]);
		auto const bounded = brute(n, edges, source, target, k, 3);
		std::vector<double> prefix;
		for (auto value : out.lengths)
			if (value <= 3) prefix.push_back(double(value));
		REQUIRE(prefix == bounded);

		using Length = typename decltype(out.lengths)::value_type;
		g::k_shortest_walks_result<Length> reused;
		reused.lengths.reserve(k + 5);
		reused.offsets.reserve(k + 6);
		reused.edge_ids.reserve(out.edge_ids.size() + 10);
		auto const lc = reused.lengths.capacity(), oc = reused.offsets.capacity(), ec = reused.edge_ids.capacity();
		std::vector<Length> lengths;
		lengths.reserve(k + 5);
		auto const capacity = lengths.capacity();
		for (auto count : {k, std::size_t(0), k}) {
			g::k_shortest_walks<Sum>(n, edges, source, target, count, reused);
			g::k_shortest_walks<Sum>(n, edges, source, target, count, lengths);
			certify(edges, source, target, reused);
			REQUIRE(reused.lengths == lengths);
			REQUIRE(lengths.capacity() == capacity);
			REQUIRE(reused.lengths.capacity() == lc);
			REQUIRE(reused.offsets.capacity() == oc);
			REQUIRE(reused.edge_ids.capacity() == ec);
		}
	}

	template<typename Weight>
	void random_cases() {
		fuzz::sequence([](std::mt19937_64 &random, std::uint64_t step) {
			V const n = V(1 + random() % 7);
			std::vector<g::arc<Weight>> edges;
			// Shared shapes add long chains, disconnected components, dense ties and cycles.
			auto const rows = gf::shaped_rows(random, step, (std::max)(n, V(2)));
			auto add = [&](V from, V to) {
				Weight weight = Weight(random() % (sizeof(Weight) == 1 ? 2 : 4));
				if constexpr (std::floating_point<Weight>) weight /= Weight(4);
				edges.push_back({V(from % n), V(to % n), weight});
			};
			for (V u = 0; u < rows.size(); ++u)
				for (auto v : rows[u]) add(u, v);
			for (V i = 0; i < n; ++i) add(V(random() % n), V(random() % n));
			V const source = V(random() % n), target = step % 3 == 0 ? source : V(random() % n);
			auto const k = std::size_t(random() % 16);
			compare<void>(n, edges, source, target, k);
			compare<double>(n, edges, source, target, k);
			if constexpr (std::same_as<Weight, int>) {
				compare<atl::int128>(n, edges, source, target, k);
				compare<atl::uint128>(n, edges, source, target, k);
			}
		},
					   100);
	}
}

TEST_CASE("k shortest walks differential fuzz", "[graph][fuzz][k_shortest_walks]") {
	random_cases<signed char>();
	random_cases<unsigned char>();
	random_cases<short>();
	random_cases<unsigned short>();
	random_cases<int>();
	random_cases<unsigned>();
	random_cases<atl::int64>();
	random_cases<atl::uint64>();
	random_cases<float>();
	random_cases<double>();
	random_cases<long double>();
}

TEST_CASE("k shortest walks floating rounding and bool", "[graph][fuzz][k_shortest_walks]") {
	std::vector<g::arc<float>> const rounding{{0, 1, 0.1f}, {1, 2, 0.2f}, {0, 2, 0.3f}, {2, 0, 0.01f}};
	auto const r = g::k_shortest_walks(3, rounding, 0, 2, 100);
	certify(rounding, 0, 2, r);
	std::vector<g::arc<bool>> const bits{{0, 1, true}, {1, 0, false}, {0, 0, false}};
	certify(bits, 0, 1, g::k_shortest_walks(2, bits, 0, 1, 1));
	compare<int>(2, bits, 0, 1, 15);
	std::vector<g::arc<unsigned>> const zero{{0, 0, 0}, {0, 1, 0}, {1, 0, 0}};
	compare<atl::int128>(2, zero, 0, 1, 10);
}

TEST_CASE("k shortest walks allocation failures and retry", "[graph][fuzz][allocations]") {
	std::vector<g::arc<int>> const edges{{0, 1, 1}, {1, 2, 1}, {0, 2, 3}, {2, 0, 0}, {1, 1, 0}};
	auto check = [&](auto const &r) {
		REQUIRE(r.lengths == std::vector<int>(12, 2));
		certify(edges, 0, 2, r);
	};
	gf::allocation_retry([&] { return g::k_shortest_walks(3, edges, 0, 2, 12); }, check);
	gf::allocation_retry([&] { return g::k_shortest_walks(3, edges, 0, 2, 12, g::lengths_only); }, [](auto const &r) { REQUIRE(r == std::vector<int>(12, 2)); });
	auto const allocations = fuzz::allocation_sweep(
		[] { return g::k_shortest_walks_result<int>{}; },
		[&](auto &out) { g::k_shortest_walks(3, edges, 0, 2, 12, out); },
		[&](auto &out, bool) { g::k_shortest_walks(3, edges, 0, 2, 12, out); check(out); });
	REQUIRE(allocations > 0);
	auto const length_allocations = fuzz::allocation_sweep(
		[] { return std::vector<int>{}; },
		[&](auto &out) { g::k_shortest_walks(3, edges, 0, 2, 12, out); },
		[&](auto &out, bool) { g::k_shortest_walks(3, edges, 0, 2, 12, out); REQUIRE(out == std::vector<int>(12, 2)); });
	REQUIRE(length_allocations > 0);
}
