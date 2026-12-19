#include <atl/experimental/graph/bipartite_matching_variants.hpp>
#include <atl/experimental/graph/chain_cover_variants.hpp>
#include <atl/graph/bipartite_matching.hpp>
#include <atl/graph/max_flow.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch.hpp>
#include <cstddef>
#include <forward_list>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <random>
#include <ranges>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>
#include "../../benchmarks/memory.hpp"
#include "../expect_abort.hpp"
#include "matching_review_families.hpp"

namespace g = atl::graph;
namespace ex = atl::experimental;
using atl::uint32;
using atl::uint64;
using atl::uint8;

namespace {
	/** @brief Certify mutual pairs, input-edge membership and cardinality. */
	void certify(std::size_t left, std::size_t right, std::vector<g::arc<>> const &edges,
				 g::bipartite_matching_result const &r) {
		REQUIRE(r.left_pair.size() == left);
		REQUIRE(r.right_pair.size() == right);
		std::set<std::pair<uint32, uint32>> present;
		for (auto const &e : edges) present.insert({e.from, e.to});
		std::size_t matched = 0;
		for (uint32 l = 0; l < left; ++l)
			if (r.left_pair[l] != g::none) {
				REQUIRE(r.right_pair[r.left_pair[l]] == l);
				REQUIRE(present.contains({l, r.left_pair[l]}));
				++matched;
			}
		for (uint32 w = 0; w < right; ++w)
			if (r.right_pair[w] != g::none) REQUIRE(r.left_pair[r.right_pair[w]] == w);
		REQUIRE(matched == r.size);
	}

	/** @brief Simple independent augmenting-path oracle for small active sides. */
	[[nodiscard]] std::size_t augmenting_matching_size(std::size_t left, std::size_t right,
													   std::vector<g::arc<>> const &edges) {
		std::vector<std::vector<uint32>> adjacent(left);
		for (auto const &e : edges) adjacent[e.from].push_back(e.to);
		std::vector<uint32> owner(right, g::none);
		std::vector<uint8> seen(right);
		auto const augment = [&](auto const &self, uint32 l) -> bool {
			for (uint32 const w : adjacent[l]) {
				if (seen[w]) continue;
				seen[w] = true;
				if (owner[w] == g::none || self(self, owner[w])) {
					owner[w] = l;
					return true;
				}
			}
			return false;
		};
		std::size_t size = 0;
		for (uint32 l = 0; l < left; ++l) {
			std::ranges::fill(seen, false);
			size += augment(augment, l);
		}
		return size;
	}

	void check_augmenting_oracle(std::size_t left, std::size_t right, std::vector<g::arc<>> const &edges) {
		auto const matching = g::bipartite_matching(left, right, edges);
		REQUIRE(matching.size == augmenting_matching_size(left, right, edges));
		certify(left, right, edges, matching);
	}

	/** @brief Independent cardinality oracle via a unit-capacity flow reduction. */
	[[nodiscard]] std::size_t flow_matching_size(std::size_t left, std::size_t right,
												 std::vector<g::arc<>> const &edges) {
		auto const s = uint32(left + right), t = uint32(left + right + 1);
		std::vector<g::flow_arc<int>> arcs;
		for (auto const &e : edges) arcs.push_back({e.from, uint32(left) + e.to, 1});
		for (uint32 l = 0; l < left; ++l) arcs.push_back({s, l, 1});
		for (uint32 w = 0; w < right; ++w) arcs.push_back({uint32(left) + w, t, 1});
		return std::size_t(g::max_flow_value(left + right + 2, arcs, s, t));
	}
}

TEST_CASE("bipartite_matching: deficient auction adds no allocations", "[graph][allocations]") {
	for (uint32 const k : {8u, 16u, 32u, 64u}) {
		// A deficient auction proves maximality without an HK handoff.
		// Isolated vertices also cover skewed sides.
		for (std::size_t const isolated : {std::size_t(0), std::size_t(128)}) {
			CAPTURE(k, isolated);
			std::vector<g::arc<>> edges;
			for (uint32 i = 0; i < k; ++i) {
				edges.push_back({i, i});
				edges.push_back({k, i});
			}
			auto run = [&] { return g::bipartite_matching(k + 1 + isolated, k + 1, edges); };
// Main uses this allocation bound, independent of k. Debug iterator
// proxies are allocator-dependent and excluded from this fixed bound.
#if !defined(_ITERATOR_DEBUG_LEVEL) || _ITERATOR_DEBUG_LEVEL == 0
			CHECK(atl_bench::memory::probe(run).allocations <= 13);
#endif
			auto const matching = run();
			REQUIRE(matching.size == k);
			certify(k + 1 + isolated, k + 1, edges, matching);
		}
	}
}

TEST_CASE("bipartite_matching: productive forest periods stay linear without extra allocations", "[graph][allocations]") {
	for (uint32 const k : {32u, 65u, 128u, 257u}) {
		CAPTURE(k);
		uint32 const d = k * (3 * k + 17) / 2;
		uint32 left = 0, right = 0;
		std::vector<g::arc<>> edges;
		for (uint32 i = 0; i < d; ++i) {
			for (uint32 j = 0; j < 3; ++j) edges.push_back({left, right++});
			++left;
		}
		for (uint32 n = k; n < 2 * k; ++n) {
			for (uint32 i = 1; i < n; ++i) {
				edges.push_back({left + i, right});
				edges.push_back({left + i - 1, right++});
			}
			left += n;
			uint32 const joint = left - 1;
			for (uint32 j = 0; j < 9; ++j) {
				edges.push_back({left, right});
				edges.push_back({joint, right++});
				edges.push_back({left++, right++});
			}
		}
		auto run = [&] { return g::bipartite_matching(left, right, edges); };
// Main's allocation bound on rm-1's bounded-degree forest family.
// Debug iterators add allocator-dependent container proxies.
#if !defined(_ITERATOR_DEBUG_LEVEL) || _ITERATOR_DEBUG_LEVEL == 0
		CHECK(atl_bench::memory::probe(run).allocations <= 13);
#endif
		auto const matching = run();
		REQUIRE(matching.size == left);
		certify(left, right, edges, matching);

		// Pass a test-only observer to the same CSR engine. Count full bid
		// rows, queue pops and V+m per relabel, plus each HK phase. The
		// no-HK assertion rejects the premature handoff even though that
		// version also has a linear bound on its auction work alone.
		std::vector<uint32> lo(left + 1), ro(right + 1), lt(edges.size()), rt(edges.size());
		for (auto const &e : edges) {
			++lo[e.from + 1];
			++ro[e.to + 1];
		}
		for (uint32 l = 0; l < left; ++l) lo[l + 1] += lo[l];
		for (uint32 w = 0; w < right; ++w) ro[w + 1] += ro[w];
		auto lc = lo, rc = ro;
		for (auto const &e : edges) {
			lt[lc[e.from]++] = e.to;
			rt[rc[e.to]++] = e.from;
		}
		uint64 auction_work = 0, hk_phases = 0;
		auto const observe = [&](bool auction, uint64 work) {
			if (auction)
				auction_work += work;
			else
				hk_phases += work;
		};
		auto const counted = g::detail::bipartite_matching_csr(left, right, lo, lt, ro, rt, observe);
		CHECK(counted.size == left);
		CHECK(hk_phases == 0);
		CHECK(auction_work <= 16 * (uint64(left) + right + edges.size()));
	}
}

namespace {
	struct matching_rows {
		std::vector<uint32> offset{0}, target;

		void row(std::initializer_list<uint32> vertices) {
			target.insert(target.end(), vertices);
			finish();
		}

		void finish() { offset.push_back(uint32(target.size())); }

		void check(uint32 left, bool isolated = false) const {
			uint32 const right = uint32(offset.size() - 1);
			std::vector<uint32> lo(left + 1), lt(target.size());
			for (uint32 l : target) ++lo[l + 1];
			for (uint32 l = 0; l < left; ++l) lo[l + 1] += lo[l];
			auto cursor = lo;
			for (uint32 w = 0; w < right; ++w)
				for (uint32 i = offset[w]; i < offset[w + 1]; ++i) lt[cursor[target[i]]++] = w;
			uint64 hk_phases = 0, total_work = 0;

			struct observer {
				uint64 &hk_phases, &total_work;

				void operator()(bool auction, uint64 work) const {
					if (!auction) hk_phases += work;
				}

				void engine_work(bool, uint64 work) const { total_work += work; }
			} observe{hk_phases, total_work};

			auto const counted = g::detail::bipartite_matching_csr(left, right, lo, lt, offset, target, observe);
			REQUIRE(counted.size == left - uint32(isolated));
			CHECK(hk_phases <= uint64(isolated));
			// B is linear on these forests; the fixed prefix and work ratio
			// bound the entire race even when main's auction churns.
			CHECK(total_work <= 6'000'000 + 800 * (uint64(left) + right + target.size()));
			for (uint32 l = 0; l < left - uint32(isolated); ++l) {
				uint32 const w = counted.left_pair[l];
				REQUIRE(w < right);
				CHECK(counted.right_pair[w] == l);
				CHECK(std::find(target.begin() + offset[w], target.begin() + offset[w + 1], l) != target.begin() + offset[w + 1]);
			}
		}
	};
}

TEST_CASE("bipartite_matching: stalled forest recovers at the next relabel", "[graph]") {
	for (uint32 const k : {1u, 2u, 4u, 8u}) {
		CAPTURE(k);
		matching_rows rows;
		std::vector<uint32> bases;
		uint32 left = 0;
		for (uint32 n = 32 * k; n <= 40 * k; ++n) {
			uint32 const trunk = left;
			for (uint32 i = 1; i < n; ++i) rows.row({trunk + i - 1, trunk + i});
			left += n;
			bases.push_back(left);
			for (uint32 arm = 0; arm < 12; ++arm)
				for (uint32 j = 1; j <= 4 * k; ++j, left += 3) {
					rows.row({left, left + 1, left + 2, j == 4 * k ? trunk : left + 3});
					rows.row({left + 1});
					rows.row({left + 2});
				}
		}
		for (uint32 arm = 0; arm < 12; ++arm)
			for (uint32 base : bases) rows.row({base + 12 * k * arm});
		rows.check(left);
	}
}

TEST_CASE("bipartite_matching: costly deficient bidders cannot starve the first relabel", "[graph]") {
	for (uint32 const k : {64u, 128u, 256u, 384u}) {
		CAPTURE(k);
		matching_rows rows;
		// Distinct cyclic neighbors; the largest case exhausted the old
		// budget before its first vertex-count relabel period elapsed.
		for (uint32 w = 0; w < 3 * k; ++w) {
			for (uint32 j = 0; j < (std::min)(k, uint32(256)); ++j) rows.target.push_back((w + j) % k);
			rows.finish();
		}
		uint32 left = k;
		for (uint32 n = k; n < 2 * k; ++n) {
			for (uint32 i = 0; i + 1 < n; ++i) rows.row({left + i, left + i + 1});
			rows.row({left});
			left += n;
		}
		rows.check(left);
	}
}

TEST_CASE("bipartite_matching: reachable costly core with a long escape path", "[graph]") {
	for (uint32 const k : {16u, 32u, 64u, 128u}) {
		CAPTURE(k);
		matching_rows rows;
		// The core starts connected to a free tail. After the initial
		// pass fills the path, a relabel must retire the surplus bidders.
		for (uint32 w = 0; w < 2 * k; ++w) {
			for (uint32 j = 0; j < k; ++j) rows.target.push_back((w + j) % k);
			rows.target.push_back(k);
			rows.finish();
		}
		uint32 const length = 16 * k;
		for (uint32 i = 0; i + 1 < length; ++i) rows.row({k + i, k + i + 1});
		// The isolated left remains unmatched; A can finish before B starts.
		// This scheduled case checks cardinality, not an unsuccessful HK phase.
		rows.check(k + length + 1, true);
	}
}

TEST_CASE("bipartite_matching: reachable costly bidders recover after path progress", "[graph]") {
	for (uint32 const k : {16u, 32u, 64u, 128u}) {
		CAPTURE(k);
		matching_rows rows;
		uint32 const length = 16 * k;
		// Path rights go first, so the initial pass leaves the tail free.
		// The expensive surplus core bidders still reach it when bidding
		// starts again. They can retire only after the path advances.
		for (uint32 i = 0; i + 1 < length; ++i) rows.row({k + i, k + i + 1});
		for (uint32 w = 0; w < 2 * k; ++w) {
			for (uint32 j = 0; j < k; ++j) rows.target.push_back((w + j) % k);
			rows.target.push_back(k);
			rows.finish();
		}
		rows.check(k + length + 1, true);
	}
}

TEST_CASE("bipartite_matching: forest recovery tolerates arm and trunk variations", "[graph]") {
	for (bool const equal_lengths : {false, true})
		for (uint32 const arms : {2u, 12u, 48u})
			for (uint32 const sections : {1u, 4u, 16u})
				for (uint32 const pendants : {0u, 2u, 8u}) {
					CAPTURE(equal_lengths, arms, sections, pendants);
					matching_rows rows;
					std::vector<uint32> bases;
					uint32 left = 0;
					for (uint32 component = 0; component < 8; ++component) {
						uint32 const trunk = left;
						uint32 const length = 32 + (equal_lengths ? 0 : component);
						for (uint32 i = 1; i < length; ++i) rows.row({trunk + i - 1, trunk + i});
						left += length;
						bases.push_back(left);
						for (uint32 arm = 0; arm < arms; ++arm)
							for (uint32 j = 0; j < sections; ++j, left += pendants + 1) {
								for (uint32 z = 0; z <= pendants; ++z) rows.target.push_back(left + z);
								rows.target.push_back(j + 1 == sections ? trunk : left + pendants + 1);
								rows.finish();
								for (uint32 z = 1; z <= pendants; ++z) rows.row({left + z});
							}
					}
					for (uint32 arm = 0; arm < arms; ++arm)
						for (uint32 base : bases) rows.row({base + (pendants + 1) * sections * arm});
					rows.check(left);
				}
}

TEST_CASE("bipartite_matching: pendant diversions on a single path stay linear", "[graph]") {
	for (uint32 const length : {64u, 256u, 1024u})
		for (uint32 const pendants : {2u, 8u, 32u}) {
			CAPTURE(length, pendants);
			matching_rows rows;
			uint32 left = 0;
			for (uint32 i = 0; i < length; ++i, left += pendants + 1) {
				for (uint32 j = 0; j <= pendants; ++j) rows.target.push_back(left + j);
				rows.target.push_back(left + pendants + 1);
				rows.finish();
				for (uint32 j = 1; j <= pendants; ++j) rows.row({left + j});
			}
			rows.row({0});
			rows.check(left + 1);
		}
}

TEST_CASE("bipartite_matching: triangular rows stay within the HK work bound", "[graph]") {
	for (uint32 const n : {64u, 128u, 256u, 512u, 1024u, 3072u}) {
		CAPTURE(n);
		matching_rows rows;
		for (uint32 w = 0; w < n; ++w) {
			for (uint32 l = 0; l < n - w; ++l) rows.target.push_back(l);
			rows.finish();
		}

		struct observer {
			uint64 auction = 0, greedy = 0, phases = 0, hk = 0, total = 0;

			void operator()(bool is_auction, uint64 work) { (is_auction ? auction : phases) += work; }

			void greedy_work(uint64 work) { greedy += work; }

			void hk_work(uint64 work) { hk += work; }

			void engine_work(bool, uint64 work) { total += work; }
		} observe;

		// The triangular adjacency matrix is symmetric, so the same CSR
		// describes both directions. Its perfect matching is unique.
		g::detail::matching_engine engine(n, n, rows.offset, rows.target, rows.offset, rows.target, false);
		while (!engine.run(4096, observe)) {
		}
		auto const matching = std::move(engine.result);
		CHECK(g::detail::bipartite_matching_csr(n, n, rows.offset, rows.target, rows.offset, rows.target).size == matching.size);
		REQUIRE(matching.size == n);
		CHECK(engine.all_left_active);
		CHECK(engine.active.capacity() == 0);
		CHECK(observe.auction == 0);
		CHECK(observe.greedy > 0);
		CHECK(observe.hk > 0);
		CHECK(observe.hk <= observe.total);
		CHECK(observe.total <= 65 * (2 * uint64(n) + rows.target.size()) + 1);
		CHECK(observe.hk <= 64 * (2 * uint64(n) + rows.target.size()));
		CHECK(observe.phases > 0);
		for (uint32 l = 0; l < n; ++l) {
			CHECK(matching.left_pair[l] == n - 1 - l);
			CHECK(matching.right_pair[l] == n - 1 - l);
		}
	}
}

TEST_CASE("bipartite_matching: reversed band controls finish in the initial pass", "[graph]") {
	for (uint32 const width : {2u, 4u, 16u, 64u})
		for (uint32 const n : {512u, 4096u}) {
			CAPTURE(width, n);
			matching_rows rows;
			for (uint32 w = 0; w < n; ++w) {
				for (uint32 l = n - w - 1; l < (std::min)(n, n - w - 1 + width); ++l) rows.target.push_back(l);
				rows.finish();
			}
			rows.check(n);
		}
}

TEST_CASE("bipartite_matching: maximum and valid on random graphs", "[graph]") {
	auto seed = GENERATE(take(10, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const left = std::size_t(1 + rng() % 12), right = std::size_t(1 + rng() % 12);
	std::size_t const m = std::size_t(rng() % 30);
	std::vector<g::arc<>> edges;
	for (std::size_t i = 0; i < m; ++i)
		edges.push_back({uint32(rng() % left), uint32(rng() % right)}); // parallels legal

	auto const want = flow_matching_size(left, right, edges);
	auto const hk = g::bipartite_matching(left, right, edges);
	REQUIRE(hk.size == want);
	certify(left, right, edges, hk);

	auto const kuhn = ex::bipartite_matching_by_kuhn(left, right, edges);
	REQUIRE(kuhn.size == want);
	certify(left, right, edges, kuhn);

	auto const hopcroft = ex::bipartite_matching_by_hopcroft_karp(left, right, edges);
	REQUIRE(hopcroft.size == want);
	certify(left, right, edges, hopcroft);

	auto const passes = ex::bipartite_matching_by_kuhn_passes(left, right, edges);
	REQUIRE(passes.size == want);
	certify(left, right, edges, passes);

	// König: the cover touches every edge and matches the matching's size —
	// weak duality makes that pair a proof of minimality
	auto const cover = g::minimum_vertex_cover(left, right, edges, hk);
	REQUIRE(cover.size == hk.size);
	std::size_t chosen = 0;
	for (auto const c : cover.left) chosen += c;
	for (auto const c : cover.right) chosen += c;
	REQUIRE(chosen == cover.size);
	for (auto const &e : edges) REQUIRE((cover.left[e.from] || cover.right[e.to]));

	auto const is = g::maximum_independent_set(left, right, edges, hk);
	REQUIRE(is.size == left + right - hk.size);
	for (uint32 l = 0; l < left; ++l) REQUIRE(is.left[l] == !cover.left[l]);
	for (uint32 w = 0; w < right; ++w) REQUIRE(is.right[w] == !cover.right[w]);
	for (auto const &e : edges) REQUIRE(!(is.left[e.from] && is.right[e.to]));
}

TEST_CASE("bipartite_matching: canonical shapes", "[graph]") {
	// perfect matching on a line: l_i - r_i and l_i - r_{i-1}
	std::size_t const n = 1000;
	std::vector<g::arc<>> line;
	for (uint32 i = 0; i < n; ++i) {
		line.push_back({i, i});
		if (i > 0) line.push_back({i, i - 1});
	}
	auto const chain = g::bipartite_matching(n, n, line);
	REQUIRE(chain.size == n);
	certify(n, n, line, chain);

	std::vector<g::arc<>> star;
	for (uint32 w = 0; w < 50; ++w) star.push_back({0, w});
	REQUIRE(g::bipartite_matching(std::size_t(1), std::size_t(50), star).size == 1);

	REQUIRE(g::bipartite_matching(std::size_t(3), std::size_t(4), std::vector<g::arc<>>{}).size == 0);

	std::vector<g::arc<>> par{{0, 0}, {0, 0}, {0, 0}};
	auto const dup = g::bipartite_matching(std::size_t(1), std::size_t(1), par);
	REQUIRE(dup.size == 1);
	certify(1, 1, par, dup);
}

TEST_CASE("bipartite_matching: every contender on canonical and mid-size shapes", "[graph]") {
	auto const all = [](std::size_t left, std::size_t right, std::vector<g::arc<>> const &edges) {
		auto const want = flow_matching_size(left, right, edges);
		auto const library = g::bipartite_matching(left, right, edges);
		REQUIRE(library.size == want);
		certify(left, right, edges, library);
		auto const hk = ex::bipartite_matching_by_hopcroft_karp(left, right, edges);
		REQUIRE(hk.size == want);
		certify(left, right, edges, hk);
		auto const kuhn = ex::bipartite_matching_by_kuhn(left, right, edges);
		REQUIRE(kuhn.size == want);
		certify(left, right, edges, kuhn);
		auto const passes = ex::bipartite_matching_by_kuhn_passes(left, right, edges);
		REQUIRE(passes.size == want);
		certify(left, right, edges, passes);
	};
	std::size_t const n = 2000;
	std::vector<g::arc<>> line;
	for (uint32 i = 0; i < n; ++i) {
		line.push_back({i, i});
		if (i > 0) line.push_back({i, i - 1});
	}
	all(n, n, line);
	std::vector<g::arc<>> star;
	for (uint32 w = 0; w < 50; ++w) star.push_back({0, w});
	all(1, 50, star);
	all(3, 4, {});
	all(1, 1, {{0, 0}, {0, 0}, {0, 0}});
	all(0, 5, {});
	all(5, 0, {});

	std::mt19937_64 rng(7);
	for (int round = 0; round < 3; ++round) {
		std::size_t const left = std::size_t(1500 + rng() % 1000), right = std::size_t(1500 + rng() % 1000);
		std::vector<g::arc<>> random;
		for (std::size_t i = 0; i < 3 * left; ++i) random.push_back({uint32(rng() % left), uint32(rng() % right)});
		all(left, right, random);
	}
	// permuted cycle with window chords: long alternating paths, no locality
	std::vector<uint32> pl(n), pr(n);
	for (uint32 i = 0; i < n; ++i) pl[i] = pr[i] = i;
	std::ranges::shuffle(pl, rng);
	std::ranges::shuffle(pr, rng);
	std::vector<g::arc<>> cycle;
	for (uint32 i = 0; i < n; ++i) {
		cycle.push_back({pl[i], pr[i]});
		cycle.push_back({pl[i], pr[(i + 1) % n]});
		cycle.push_back({pl[i], pr[i < 30 ? uint32(rng() % (i + 1)) : i - uint32(rng() % 30)]});
	}
	std::ranges::shuffle(cycle, rng);
	all(n, n, cycle);
}

TEST_CASE("bipartite_matching: parallel star and empty sides against augmenting paths", "[graph]") {
	for (std::size_t const n : {std::size_t(1), std::size_t(4096), std::size_t(65536)}) {
		CAPTURE(n);
		std::vector<g::arc<>> edges;
		for (std::size_t i = 0; i < n; ++i) {
			edges.push_back({0, 0});
			edges.push_back({0, 1});
		}
		check_augmenting_oracle(n, 2, edges);
		for (auto &e : edges) std::swap(e.from, e.to);
		check_augmenting_oracle(2, n, edges);
	}
	check_augmenting_oracle(0, 0, {});
	check_augmenting_oracle(0, 100, {});
	check_augmenting_oracle(100, 0, {});
	check_augmenting_oracle(100, 200, {});
}

TEST_CASE("bipartite_matching: parallel bottleneck and a long path remain maximum", "[graph][allocations]") {
	uint32 constexpr n = 256;
	std::vector<g::arc<>> edges;
	// This deficient component keeps one free right bidding on a costly
	// row while the other component still needs a long augmentation.
	for (int copy = 0; copy < 1024; ++copy) {
		edges.push_back({0, 0});
		edges.push_back({0, 1});
	}
	for (uint32 v = 0; v + 1 < n; ++v) {
		edges.push_back({1 + v, 2 + v});
		edges.push_back({1 + v, 3 + v});
	}
	edges.push_back({n, 2});
	check_augmenting_oracle(n + 1, n + 2, edges);
	REQUIRE(g::bipartite_matching(n + 1, n + 2, edges).size == n + 1);
	[[maybe_unused]] auto run = [&] { return g::bipartite_matching(n + 1, n + 2, edges); };
// Main uses this allocation bound; deep HK coverage is checked below.
// Debug iterators add allocator-dependent container proxies.
#if !defined(_ITERATOR_DEBUG_LEVEL) || _ITERATOR_DEBUG_LEVEL == 0
	CHECK(atl_bench::memory::probe(run).allocations <= 13);
#endif
}

TEST_CASE("bipartite_matching: parallel bottleneck with paths of different lengths", "[graph]") {
	std::vector<g::arc<>> edges;
	for (int copy = 0; copy < 4096; ++copy) {
		edges.push_back({0, 0});
		edges.push_back({0, 1});
	}
	uint32 left = 1, right = 2;
	for (uint32 const length : {uint32(128), uint32(256), uint32(512)}) {
		for (uint32 v = 0; v + 1 < length; ++v) {
			edges.push_back({left + v, right + v});
			edges.push_back({left + v, right + v + 1});
		}
		edges.push_back({left + length - 1, right});
		left += length;
		right += length;
	}
	check_augmenting_oracle(left, right, edges);
	REQUIRE(g::bipartite_matching(left, right, edges).size == left);
}

TEST_CASE("bipartite_matching: exhaustive small graphs against augmenting paths", "[graph]") {
	for (uint32 left = 0; left <= 3; ++left)
		for (uint32 right = 0; right <= 3; ++right)
			for (uint32 mask = 0; mask < (uint32(1) << (left * right)); ++mask) {
				CAPTURE(left, right, mask);
				std::vector<g::arc<>> edges;
				for (uint32 l = 0; l < left; ++l)
					for (uint32 w = 0; w < right; ++w)
						if (mask & (uint32(1) << (l * right + w))) edges.push_back({l, w});
				check_augmenting_oracle(left, right, edges);
			}
}

TEST_CASE("bipartite_matching: adversarial families against augmenting paths", "[graph]") {
	std::mt19937_64 rng(0x7a31);
	for (int round = 0; round < 12; ++round) {
		uint32 const n = 96 + uint32(rng() % 96);
		std::vector<uint32> pl(n), pr(n);
		for (uint32 v = 0; v < n; ++v) pl[v] = pr[v] = v;
		std::ranges::shuffle(pl, rng);
		std::ranges::shuffle(pr, rng);
		for (int family = 0; family < 4; ++family) {
			CAPTURE(round, family, n);
			std::vector<g::arc<>> edges;
			auto const add = [&](uint32 l, uint32 w) {
				uint32 const copies = 1 + uint32(rng() % 4);
				for (uint32 copy = 0; copy < copies; ++copy) edges.push_back({pl[l], pr[w]});
			};
			if (family == 0) {
				// Nested neighborhoods stress bidding and relabeling with
				// a unique perfect matching.
				for (uint32 w = 0; w < n; ++w)
					for (uint32 l = 0; l + w < n; ++l) add(l, w);
			} else if (family == 1) {
				// A long alternating cycle, with many parallel distractors.
				for (uint32 v = 0; v < n; ++v) {
					add(v, v);
					add(v, (v + 1) % n);
					if (rng() % 3 == 0) add(v, uint32(rng() % n));
				}
			} else if (family == 2) {
				// Hall bottlenecks and isolated vertices on both sides.
				for (uint32 v = 0; v < 8 * n; ++v) add(uint32(rng() % (n / 4)), uint32(rng() % (n - 3)));
			} else {
				// Disconnected blocks with opposite side imbalances.
				for (uint32 v = 0; v < 8 * n; ++v) {
					add(uint32(rng() % (n / 4)), uint32(rng() % (n / 2)));
					add(n / 2 + uint32(rng() % (n / 2)), 3 * n / 4 + uint32(rng() % (n / 4)));
				}
			}
			std::ranges::shuffle(edges, rng);
			check_augmenting_oracle(n, n, edges);
			// Repeat with a costly deficient component competing with the
			// paths in the auction queue.
			for (auto &e : edges) {
				++e.from;
				e.to += 2;
			}
			for (uint32 copy = 0; copy < 4 * n; ++copy) {
				edges.push_back({0, 0});
				edges.push_back({0, 1});
			}
			check_augmenting_oracle(n + 1, n + 2, edges);
		}
	}
}

TEST_CASE("bipartite_matching: path cover and chain cover with antichain certificate", "[graph]") {
	auto seed = GENERATE(take(10, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = std::size_t(1 + rng() % 14);
	std::vector reach(n, std::vector<bool>(n, false));
	std::vector<g::arc<>> edges;
	for (uint32 a = 0; a < n; ++a)
		for (uint32 b = a + 1; b < n; ++b)
			if (rng() % 3 == 0) { // edges follow index order: a DAG
				reach[a][b] = true;
				edges.push_back({a, b});
			}
	std::set<std::pair<uint32, uint32>> direct;
	for (auto const &e : edges) direct.insert({e.from, e.to});
	for (std::size_t k = 0; k < n; ++k) // reachability for the certificates
		for (std::size_t i = 0; i < n; ++i)
			if (reach[i][k])
				for (std::size_t j = 0; j < n; ++j)
					if (reach[k][j]) reach[i][j] = true;

	// path cover: vertex-disjoint paths along direct edges, minimal by König
	// against the certified matching size
	auto const cover = g::minimum_path_cover(n, edges);
	auto const paths = cover.paths();
	REQUIRE(paths.size() == cover.count);
	REQUIRE(cover.count == n - g::bipartite_matching(n, n, edges).size);
	std::vector<uint8> seen(n, 0);
	for (auto const &path : paths)
		for (std::size_t i = 0; i < path.size(); ++i) {
			REQUIRE(!seen[path[i]]);
			seen[path[i]] = 1;
			if (i + 1 < path.size()) REQUIRE(direct.contains({path[i], path[i + 1]}));
		}
	for (auto const s : seen) REQUIRE(s);

	// chain cover + antichain: mutually certifying by Dilworth equality
	auto const dil = g::minimum_chain_cover(n, edges);
	auto const chains = dil.chains();
	REQUIRE(chains.size() == dil.count);
	std::ranges::fill(seen, uint8(0));
	for (auto const &chain : chains)
		for (std::size_t i = 0; i < chain.size(); ++i) {
			REQUIRE(!seen[chain[i]]);
			seen[chain[i]] = 1;
			if (i + 1 < chain.size()) REQUIRE(reach[chain[i]][chain[i + 1]]);
		}
	for (auto const s : seen) REQUIRE(s);
	std::size_t antichain = 0;
	for (uint32 a = 0; a < n; ++a) {
		antichain += dil.antichain[a];
		for (uint32 b = 0; b < n; ++b)
			if (dil.antichain[a] && dil.antichain[b] && a != b) REQUIRE(!reach[a][b]);
	}
	REQUIRE(antichain == dil.count);
}

TEST_CASE("bipartite_matching: edge classification across all maximum matchings", "[graph]") {
	auto seed = GENERATE(take(10, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const left = std::size_t(1 + rng() % 8), right = std::size_t(1 + rng() % 8);
	std::size_t const m = std::size_t(rng() % 18);
	std::vector<g::arc<>> edges;
	for (std::size_t i = 0; i < m; ++i)
		edges.push_back({uint32(rng() % left), uint32(rng() % right)}); // parallels legal

	auto const matching = g::bipartite_matching(left, right, edges);
	auto const kind = g::matching_edge_roles(left, right, edges, matching);
	REQUIRE(kind.size() == m);

	for (std::size_t i = 0; i < m; ++i) {
		// in SOME maximum matching <=> forcing the edge (removing everything
		// at its endpoints) still reaches the maximum with it included
		std::vector<g::arc<>> forced;
		for (std::size_t j = 0; j < m; ++j)
			if (edges[j].from != edges[i].from && edges[j].to != edges[i].to)
				forced.push_back(edges[j]);
		bool const in_some = 1 + flow_matching_size(left, right, forced) == matching.size;

		// in ALL maximum matchings <=> deleting this copy lowers the maximum
		std::vector<g::arc<>> without;
		for (std::size_t j = 0; j < m; ++j)
			if (j != i) without.push_back(edges[j]);
		bool const in_all = flow_matching_size(left, right, without) < matching.size;

		auto const want = !in_some ? g::matching_edge::forbidden
						: in_all   ? g::matching_edge::mandatory
								   : g::matching_edge::allowed;
		REQUIRE(kind[i] == want);
	}
}

TEST_CASE("bipartite_matching: edge classification canonical shapes", "[graph]") {
	std::vector<g::arc<>> lone{{0, 0}};
	auto const one = g::bipartite_matching(std::size_t(1), std::size_t(1), lone);
	REQUIRE(g::matching_edge_roles(1, 1, lone, one)[0] == g::matching_edge::mandatory);

	std::vector<g::arc<>> fork{{0, 0}, {0, 1}};
	auto const pick = g::bipartite_matching(std::size_t(1), std::size_t(2), fork);
	auto const forked = g::matching_edge_roles(1, 2, fork, pick);
	REQUIRE(forked[0] == g::matching_edge::allowed);
	REQUIRE(forked[1] == g::matching_edge::allowed);

	std::vector<g::arc<>> square{{0, 0}, {1, 1}, {0, 1}};
	auto const two = g::bipartite_matching(std::size_t(2), std::size_t(2), square);
	auto const chords = g::matching_edge_roles(2, 2, square, two);
	REQUIRE(chords[0] == g::matching_edge::mandatory);
	REQUIRE(chords[1] == g::matching_edge::mandatory);
	REQUIRE(chords[2] == g::matching_edge::forbidden);

	std::vector<g::arc<>> par{{0, 0}, {0, 0}};
	auto const dup = g::bipartite_matching(std::size_t(1), std::size_t(1), par);
	auto const copies = g::matching_edge_roles(1, 1, par, dup);
	REQUIRE(copies[0] == g::matching_edge::allowed);
	REQUIRE(copies[1] == g::matching_edge::allowed);
}

TEST_CASE("bipartite cover: a non-maximum or mis-sized matching is asserted", "[graph]") {
	std::vector<g::arc<>> const edges{{0, 0}, {1, 0}, {1, 1}};
	auto shrunk = g::bipartite_matching(2, 2, edges);
	REQUIRE(shrunk.size == 2);
	for (auto &r : shrunk.right_pair)
		if (r == 1) r = g::none; // drop the pair (1, 1)
	shrunk.left_pair[1] = g::none;
	shrunk.size = 1;
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_vertex_cover(2, 2, edges, shrunk); }));
	auto const full = g::bipartite_matching(2, 2, edges);
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_vertex_cover(2, 3, edges, full); }));
	REQUIRE(atl_test::aborts([&] { (void)g::matching_edge_roles(3, 2, edges, full); }));
}

TEST_CASE("bipartite matching uses heap stacks on million-vertex alternating paths", "[graph]") {
	atl::uint32 constexpr n = 1000000;
	std::vector<g::arc<>> edges;
	edges.reserve(2 * std::size_t(n) - 1);
	for (atl::uint32 v = 0; v + 1 < n; ++v) {
		edges.push_back({v, v});
		edges.push_back({v, v + 1});
	}
	edges.push_back({n - 1, 0});
	auto const certify_path = [](g::bipartite_matching_result const &r) {
		REQUIRE(r.size == n);
		for (atl::uint32 v = 0; v < n; ++v) {
			REQUIRE(r.left_pair[v] == (v + 1) % n);
			REQUIRE(r.right_pair[(v + 1) % n] == v);
		}
	};
	certify_path(g::bipartite_matching(n, n, edges));
	certify_path(ex::bipartite_matching_by_hopcroft_karp(n, n, edges));
	certify_path(ex::bipartite_matching_by_kuhn(n, n, edges));
	certify_path(ex::bipartite_matching_by_kuhn_passes(n, n, edges));
}

TEST_CASE("bipartite matching asserts id and DAG bounds", "[graph]") {
	std::vector<g::arc<>> const empty;
	REQUIRE(atl_test::aborts([&] { (void)g::bipartite_matching(g::none, 0, empty); }));
	REQUIRE(atl_test::aborts([&] { (void)g::bipartite_matching(0, g::none, empty); }));
	std::vector<g::arc<>> const invalid{{1, 0}};
	REQUIRE(atl_test::aborts([&] { (void)g::bipartite_matching(1, 1, invalid); }));
	std::vector<g::arc<>> const cycle{{0, 1}, {1, 0}};
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_path_cover(2, cycle); }));
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_chain_cover(2, cycle); }));
}

TEST_CASE("empty cover links do not reserve a stale aggregate count", "[graph][reaudit]") {
	g::path_cover paths;
	paths.count = (std::numeric_limits<std::size_t>::max)();
	REQUIRE(paths.paths().empty());
	g::chain_cover chains;
	chains.count = (std::numeric_limits<std::size_t>::max)();
	REQUIRE(chains.chains().empty());
}

TEST_CASE("cover reconstruction asserts matching member domains", "[graph][reaudit]") {
	auto check = [](auto cover, auto reconstruct) {
		cover.prev = {g::none};
		REQUIRE(atl_test::aborts([&] { (void)reconstruct(cover); }));
		cover.next = {g::none};
		cover.count = 2;
		REQUIRE(atl_test::aborts([&] { (void)reconstruct(cover); }));
	};
	check(g::path_cover{}, [](auto const &cover) { return cover.paths(); });
	check(g::chain_cover{}, [](auto const &cover) { return cover.chains(); });
}

TEST_CASE("path cover documentation: cyclic input can still admit acyclic matched successors", "[graph]") {
	std::vector<g::arc<>> edges{{0, 1}, {1, 2}, {2, 1}};
	auto matching = g::bipartite_matching(3, 3, edges);
	REQUIRE(matching.size == 2);
	REQUIRE(matching.left_pair == std::vector<g::vertex_id>{1, 2, g::none});
}

namespace {
	using reach_matrix = std::vector<std::vector<uint8>>;

	[[nodiscard]] reach_matrix dag_reachability(std::size_t n, std::vector<g::arc<>> const &edges) {
		reach_matrix reach(n, std::vector<uint8>(n, 0));
		for (auto const &edge : edges) reach[edge.from][edge.to] = 1;
		for (std::size_t k = 0; k < n; ++k)
			for (std::size_t u = 0; u < n; ++u)
				for (std::size_t v = 0; v < n; ++v)
					reach[u][v] |= reach[u][k] && reach[k][v];
		return reach;
	}

	/** @brief Independent oracle: enumerate every vertex subset and maximize its incomparable size. */
	[[nodiscard]] std::size_t brute_width(reach_matrix const &reach) {
		std::size_t width = 0;
		for (uint32 mask = 0; mask < (uint32(1) << reach.size()); ++mask) {
			bool incomparable = true;
			for (std::size_t u = 0; u < reach.size(); ++u)
				for (std::size_t v = 0; v < reach.size(); ++v)
					if ((mask >> u & 1) && (mask >> v & 1) && reach[u][v]) incomparable = false;
			if (incomparable) width = (std::max)(width, std::size_t(std::popcount(mask)));
		}
		return width;
	}

	/** @brief Check full partition, mutual links, comparable neighbors and the Dilworth certificate. */
	void certify_chain_cover(reach_matrix const &reach, g::chain_cover const &cover, std::size_t want) {
		std::size_t const n = reach.size();
		REQUIRE(cover.count == want);
		REQUIRE(cover.next.size() == n);
		REQUIRE(cover.prev.size() == n);
		REQUIRE(cover.antichain.size() == n);
		std::vector<uint8> seen(n, 0);
		std::size_t starts = 0, antichain_size = 0;
		for (uint32 v = 0; v < n; ++v) {
			if (cover.prev[v] == g::none) {
				++starts;
				for (uint32 at = v; at != g::none; at = cover.next[at]) {
					REQUIRE(at < n);
					REQUIRE(!seen[at]); // also bounds traversal when malformed links contain a cycle
					seen[at] = 1;
					if (cover.next[at] != g::none) {
						REQUIRE(cover.next[at] < n);
						REQUIRE(cover.prev[cover.next[at]] == at);
						REQUIRE(reach[at][cover.next[at]]);
					}
				}
			}
			REQUIRE(cover.antichain[v] <= 1);
			antichain_size += cover.antichain[v];
			for (uint32 u = 0; u < n; ++u)
				if (cover.antichain[u] && cover.antichain[v]) REQUIRE(!reach[u][v]);
		}
		REQUIRE(starts == want);
		REQUIRE(antichain_size == want);
		REQUIRE(std::ranges::all_of(seen, [](uint8 value) { return value == 1; }));
		REQUIRE(cover.chains().size() == want);
	}

	void compare_chain_covers(std::size_t n, std::vector<g::arc<>> const &edges, bool brute = false) {
		auto const reach = dag_reachability(n, edges);
		auto const closure = g::detail::minimum_chain_cover_by_closure(n, edges, edges.size());
		auto const want = brute ? brute_width(reach) : closure.count;
		certify_chain_cover(reach, closure, want);
		certify_chain_cover(reach, g::minimum_chain_cover(n, edges), want);
		certify_chain_cover(reach, ex::minimum_chain_cover_by_bounded_flow(n, edges), want);
		certify_chain_cover(reach, g::detail::minimum_chain_cover_by_cancellation(n, edges, edges.size()), want);
	}
}

TEST_CASE("chain cover: exhaustive DAGs through six vertices against subset oracle", "[graph][chain_cover]") {
	// Every DAG has a topological numbering, so these include every DAG up to relabeling.
	// Reverse the numbering on alternating inputs to exercise arbitrary vertex labels too.
	for (uint32 n = 0; n <= 6; ++n) {
		std::vector<g::arc<>> possible;
		for (uint32 u = 0; u < n; ++u)
			for (uint32 v = u + 1; v < n; ++v) possible.push_back({u, v});
		for (uint32 mask = 0; mask < (uint32(1) << possible.size()); ++mask) {
			CAPTURE(n, mask);
			std::vector<g::arc<>> edges;
			for (std::size_t i = 0; i < possible.size(); ++i)
				if (mask >> i & 1) {
					auto const edge = possible[i];
					edges.push_back(mask % 2 ? g::arc<>{n - 1 - edge.from, n - 1 - edge.to} : edge);
				}
			compare_chain_covers(n, edges, true);
		}
	}
}

TEST_CASE("chain cover: random relabeled and canonical DAGs", "[graph][chain_cover]") {
	std::mt19937 rng(9182);
	for (uint32 n : {1U, 2U, 6U, 12U, 35U, 80U}) {
		std::vector<g::arc<>> chain;
		for (uint32 v = 1; v < n; ++v) chain.push_back({v, v - 1});
		compare_chain_covers(n, chain, n <= 12);
		compare_chain_covers(n, {}, n <= 12);
		for (uint32 trial = 0; trial < 15; ++trial) {
			std::vector<uint32> labels(n);
			for (uint32 v = 0; v < n; ++v) labels[v] = v;
			std::ranges::shuffle(labels, rng);
			std::vector<g::arc<>> edges;
			for (uint32 u = 0; u < n; ++u)
				for (uint32 v = u + 1; v < n; ++v)
					if (rng() % (trial % 3 + 2) == 0) {
						edges.push_back({labels[u], labels[v]});
						if (rng() % 4 == 0) edges.push_back(edges.back());
					}
			std::ranges::shuffle(edges, rng);
			compare_chain_covers(n, edges, n <= 12);
		}
	}
	for (uint32 width : {2U, 5U, 12U}) {
		std::vector<g::arc<>> layered;
		for (uint32 layer = 0; layer < 3; ++layer)
			for (uint32 u = 0; u < width; ++u)
				for (uint32 v = 0; v < width; ++v) layered.push_back({layer * width + u, (layer + 1) * width + v});
		compare_chain_covers(4 * width, layered);
	}
	// Sharing the bottleneck is necessary: path cover has three paths, chain cover only two.
	compare_chain_covers(5, {{0, 2}, {1, 2}, {2, 3}, {2, 4}}, true);
}

namespace {
	struct counted_edge_iterator {
		using value_type = g::arc<>;
		using difference_type = std::ptrdiff_t;
		using iterator_concept = std::forward_iterator_tag;
		using iterator_category = std::forward_iterator_tag;

		value_type const *position{};
		std::size_t *increments{};

		value_type const &operator*() const { return *position; }

		counted_edge_iterator &operator++() {
			++*increments;
			++position;
			return *this;
		}

		counted_edge_iterator operator++(int) {
			auto previous = *this;
			++*this;
			return previous;
		}

		bool operator==(counted_edge_iterator const &) const = default;
	};
}

TEST_CASE("chain cover: unsized forward ranges stay within main's input passes", "[graph][chain_cover]") {
	for (std::size_t const m : {32U, 64U, 128U, 256U}) {
		std::vector<g::arc<>> const edges(m, {0, 1});
		std::size_t increments = 0;
		auto const input = std::ranges::subrange(counted_edge_iterator{edges.data(), &increments},
												 counted_edge_iterator{edges.data() + edges.size(), &increments});
		static_assert(std::ranges::forward_range<decltype(input)>);
		static_assert(!std::ranges::sized_range<decltype(input)>);
		for (std::size_t const n : {2U, 128U}) {
			CAPTURE(n, m);
			// Main counts once and builds the closure CSR in two input passes,
			// including its DAG check, whether assertions are enabled or not.
			increments = 0;
			auto const cover = g::minimum_chain_cover(n, input);
			REQUIRE(cover.count == n - 1);
			if (n == 2) {
				REQUIRE(g::detail::chain_cover_use_closure(n, m));
				REQUIRE(increments == 3 * m);
			} else {
				REQUIRE_FALSE(g::detail::chain_cover_use_closure(n, m));
				REQUIRE(increments <= 3 * m);
			}
		}
	}
}

TEST_CASE("chain cover: dispatch density and closure-id boundaries", "[graph][chain_cover]") {
	// n divisible by 3 makes the density boundary n^2 / 9 exact, with legal simple
	// DAGs immediately on either side. The oracle checks links and both certificates.
	uint32 constexpr n = 195;
	std::size_t constexpr threshold = 4225;
	static_assert(!g::detail::chain_cover_use_closure(n, threshold - 1));
	static_assert(g::detail::chain_cover_use_closure(n, threshold));
	static_assert(!g::detail::chain_cover_use_closure(0, 0));
	static_assert(g::detail::chain_cover_use_closure(20000, std::size_t(uint64(20000) * 19999 / 2)));
	static_assert(g::detail::chain_cover_use_closure(92682, std::size_t(uint64(92682) * 92681 / 2)));
	static_assert(!g::detail::chain_cover_use_closure(92683, g::none)); // closure edge ids would overflow uint32
	static_assert(!g::detail::chain_cover_use_closure(g::none - 1, g::none));
	std::vector<g::arc<>> edges;
	for (uint32 u = 0; u < n; ++u)
		for (uint32 v = u + 1; v < n; ++v) edges.push_back({n - 1 - u, n - 1 - v});
	std::mt19937 rng(1234);
	std::ranges::shuffle(edges, rng);
	edges.resize(threshold);
	compare_chain_covers(n, edges);
	edges.pop_back();
	compare_chain_covers(n, edges);
}

TEST_CASE("chain cover: bounded flow rejects cyclic and invalid inputs", "[graph][chain_cover]") {
	std::vector<g::arc<>> const cycle{{0, 1}, {1, 0}};
	REQUIRE(atl_test::aborts([&] { (void)ex::minimum_chain_cover_by_bounded_flow(2, cycle); }));
	REQUIRE(atl_test::aborts([&] { (void)g::detail::minimum_chain_cover_by_cancellation(2, cycle, cycle.size()); }));
	std::vector<g::arc<>> const invalid{{0, 2}};
	REQUIRE(atl_test::aborts([&] { (void)ex::minimum_chain_cover_by_bounded_flow(2, invalid); }));
	REQUIRE(atl_test::aborts([&] { (void)g::detail::minimum_chain_cover_by_cancellation(2, invalid, invalid.size()); }));
}

TEST_CASE("chain cover: flow contenders support constexpr and forward ranges", "[graph][chain_cover]") {
	static_assert([] {
		std::array<g::arc<>, 4> const edges{{{0, 2}, {1, 2}, {2, 3}, {2, 4}}};
		auto const bounded = ex::minimum_chain_cover_by_bounded_flow(5, edges);
		auto const cancellation = g::minimum_chain_cover(5, edges);
		auto const closure = g::detail::minimum_chain_cover_by_closure(5, edges, edges.size());
		return bounded.count == 2 && bounded.chains().size() == 2
			&& cancellation.count == 2 && cancellation.chains().size() == 2
			&& closure.count == 2 && closure.chains().size() == 2;
	}());
	std::forward_list<g::arc<>> const edges{{4, 2}, {3, 2}, {2, 1}, {2, 0}, {2, 0}};
	auto const reach = dag_reachability(5, {{4, 2}, {3, 2}, {2, 1}, {2, 0}});
	certify_chain_cover(reach, ex::minimum_chain_cover_by_bounded_flow(5, edges), 2);
	certify_chain_cover(reach, g::minimum_chain_cover(5, edges), 2);
}

TEST_CASE("chain cover: flow contenders on large chains and antichains", "[graph][chain_cover]") {
	uint32 constexpr n = 50000;
	std::vector<g::arc<>> edges;
	for (uint32 v = 1; v < n; ++v) edges.push_back({v, v - 1});
	auto const certify_large_cover = [](g::chain_cover const &cover, bool is_chain) {
		REQUIRE(cover.count == (is_chain ? 1 : n));
		std::size_t antichain_size = 0;
		for (uint32 v = 0; v < n; ++v) {
			REQUIRE(cover.next[v] == (is_chain && v > 0 ? v - 1 : g::none));
			REQUIRE(cover.prev[v] == (is_chain && v + 1 < n ? v + 1 : g::none));
			REQUIRE(cover.antichain[v] <= 1);
			antichain_size += cover.antichain[v];
		}
		REQUIRE(antichain_size == cover.count);
		REQUIRE(cover.chains().size() == cover.count);
	};
	certify_large_cover(ex::minimum_chain_cover_by_bounded_flow(n, edges), true);
	certify_large_cover(g::minimum_chain_cover(n, edges), true);
	edges.clear();
	certify_large_cover(ex::minimum_chain_cover_by_bounded_flow(n, edges), false);
	certify_large_cover(g::minimum_chain_cover(n, edges), false);
}

namespace {
	struct matching_work {
		uint64 phases = 0, finish = 0, augmentations = 0;
		uint64 dense_visits = 0, dense_max_visits = 0, path_augments = 0;
		bool shortest_only = true;
		std::size_t phase_depth = 0;
		std::size_t shallowest_path = (std::numeric_limits<std::size_t>::max)(), deepest_path = 0;
		std::size_t longest = 0;

		void operator()(bool is_auction, uint64 work) {
			if (!is_auction) {
				phases += work;
				phase_depth = 0;
			}
		}

		void hk_work(uint64 work) { finish += work; }

		void hk_augment(uint32, std::size_t depth) {
			++augmentations;
			if (phase_depth == 0) phase_depth = depth;
			shortest_only &= phase_depth == depth;
			longest = (std::max)(longest, depth);
		}
	};

	matching_work check_review_graph(matching_review::Graph const &graph) {
		auto const left = graph.left, right = graph.right;
		auto const &edges = graph.edges;
		std::vector<uint32> lo(left + 1), lt(edges.size()), ro(right + 1), rt(edges.size());
		for (auto const &e : edges) {
			++lo[e.from + 1];
			++ro[e.to + 1];
		}
		for (uint32 l = 0; l < left; ++l) lo[l + 1] += lo[l];
		for (uint32 w = 0; w < right; ++w) ro[w + 1] += ro[w];
		auto lc = lo, rc = ro;
		for (auto const &e : edges) {
			lt[lc[e.from]++] = e.to;
			rt[rc[e.to]++] = e.from;
		}
		matching_work work;

		// Optional hooks retain the existing observer interface; there is no
		// additional policy parameter in the matching engine.
		struct observer {
			matching_work &work;
			matching_review::Graph const &graph;
			std::vector<uint32> visits;

			void hk_scan_left(uint32 l, uint64) {
				for (auto [begin, end] : graph.dense_regions)
					if (l >= begin && l < end) {
						++work.dense_visits;
						work.dense_max_visits = (std::max)(work.dense_max_visits, uint64(++visits[l]));
					}
			}

			void operator()(bool auction, uint64 count) const { work(auction, count); }

			void hk_work(uint64 count) const { work.hk_work(count); }

			void hk_augment(uint32 root, std::size_t depth) const {
				work.hk_augment(root, depth);
				if (root >= graph.path_begin) {
					++work.path_augments;
					work.shallowest_path = (std::min)(work.shallowest_path, depth);
					work.deepest_path = (std::max)(work.deepest_path, depth);
				}
			}
		};

		auto observe = observer{work, graph, std::vector<uint32>(left)};
		g::detail::matching_engine engine(left, right, lo, lt, ro, rt, false);
		engine.active.resize(left);
		engine.queue.reserve(left);
		engine.dist.resize(left);
		engine.cursor.resize(left);
		engine.state = g::detail::matching_engine::step::collect_left;
		while (!engine.run(4096, observe)) {
		}
		auto const matching = std::move(engine.result);
		auto const scheduled = g::detail::bipartite_matching_csr(left, right, lo, lt, ro, rt);
		REQUIRE(scheduled.size == matching.size);
		certify(left, right, edges, scheduled);
		auto const scheduled_cover = g::minimum_vertex_cover(left, right, edges, scheduled);
		bool scheduled_covered = true;
		for (auto const &e : edges) scheduled_covered &= scheduled_cover.left[e.from] || scheduled_cover.right[e.to];
		REQUIRE(scheduled_covered);
		if (graph.expected != g::none) REQUIRE(matching.size == graph.expected);
		std::size_t pairs = 0;
		bool valid = true;
		for (uint32 l = 0; l < left; ++l) {
			uint32 const w = matching.left_pair[l];
			if (w == g::none) continue;
			++pairs;
			valid &= w < right && matching.right_pair[w] == l;
			valid &= std::find(lt.begin() + lo[l], lt.begin() + lo[l + 1], w) != lt.begin() + lo[l + 1];
		}
		for (uint32 w = 0; w < right; ++w) {
			uint32 const l = matching.right_pair[w];
			valid &= l == g::none || (l < left && matching.left_pair[l] == w);
		}
		REQUIRE(valid);
		REQUIRE(pairs == matching.size);
		auto const cover = g::minimum_vertex_cover(left, right, edges, matching);
		REQUIRE(cover.size == matching.size);
		bool covered = true;
		for (auto const &e : edges) covered &= cover.left[e.from] || cover.right[e.to];
		REQUIRE(covered);
		CHECK(work.finish <= 4 * uint64(edges.size()) * work.phases);
		CHECK(work.shortest_only);
		return work;
	}
}

TEST_CASE("bipartite_matching: B1 original and live multi exit no-timing variants", "[graph][matching-review]") {
	for (uint32 k : {128u, 192u})
		for (int variant = 0; variant < 5; ++variant) {
			CAPTURE(k, variant);
			auto const graph = matching_review::b1(k, variant);
			auto const work = check_review_graph(graph);
			CHECK(work.phases > 0);
			if (variant != 2 && variant != 4) {
				CHECK(work.augmentations > 0);
				CHECK(work.dense_max_visits > 0);
			}
			CHECK(work.dense_max_visits <= work.phases);
		}
}

TEST_CASE("bipartite_matching: forward shortest phases cover rm4 A and its dense D component", "[graph][matching-review]") {
	for (uint32 k : {8u, 16u, 32u, 64u}) {
		CAPTURE(k);
		auto const graph = matching_review::longer_paths(k);
		auto const work = check_review_graph(graph);
		CHECK(work.finish <= 4 * (uint64(graph.left) + graph.right + graph.edges.size()) * work.phases);
	}
}

TEST_CASE("bipartite_matching: rm4 B and C keep all five boundary adjacency orders", "[graph][matching-review]") {
	for (uint32 k : {8u, 16u})
		for (unsigned mode = 0; mode < 5; ++mode) {
			CAPTURE(k, mode);
			auto const graph = matching_review::balanced(k, mode);
			auto const work = check_review_graph(graph);
			CHECK(work.finish <= 4 * (uint64(graph.left) + graph.right + graph.edges.size()) * work.phases);
		}
}

TEST_CASE("bipartite_matching: DYING regions are reconsidered after successful HK phases", "[graph][matching-review]") {
	for (uint32 k : {16u, 32u})
		for (int variant = 0; variant < 3; ++variant) {
			CAPTURE(k, variant);
			auto const graph = matching_review::dying(k, variant);
			auto const work = check_review_graph(graph);
			CHECK(work.phases > 0);
			CHECK(work.phases > 1);
			CHECK(work.augmentations > 0);
			CHECK(work.finish <= 4 * (uint64(graph.left) + graph.right + graph.edges.size()) * work.phases);
		}
}

TEST_CASE("bipartite_matching: work observer proves deep successful HK paths", "[graph][matching-review]") {
	for (bool different_lengths : {false, true}) {
		CAPTURE(different_lengths);
		auto const work = check_review_graph(matching_review::handoff(different_lengths));
		REQUIRE(work.phases > 0);
		CHECK(work.path_augments > 0);
		CHECK(work.deepest_path > 1000);
		CHECK(work.dense_max_visits <= work.phases);
		if (different_lengths) {
			CHECK(work.path_augments >= 2);
			CHECK(work.shallowest_path < work.deepest_path);
		}
	}
}

TEST_CASE("bipartite_matching: a dense region losing its exits stays correct in forward HK", "[graph][matching-review]") {
	for (uint32 k : {16u, 32u})
		for (bool connected : {false, true}) {
			CAPTURE(k, connected);
			auto const work = check_review_graph(matching_review::dying_during_hk(k, connected));
			CHECK(work.phases > 2);
			CHECK(work.augmentations > 0);
			CHECK(work.dense_max_visits > 0);
		}
}

TEST_CASE("bipartite_matching: R controls have cardinality certificates and bounded observed work", "[graph][matching-review]") {
	for (uint32 k : {8u, 16u, 32u, 64u}) {
		matching_review::Graph graph;
		graph.dimensions(k + 1, k + 1, k);
		for (uint32 i = 0; i < k; ++i) {
			graph.add(i, i);
			graph.add(k, i);
		}
		auto const work = check_review_graph(graph);
		CHECK(work.phases <= 2);
	}
	for (bool different_lengths : {false, true}) {
		matching_review::Rows rows;
		uint32 const copies = different_lengths ? 4096u : 1024u;
		rows.rt.insert(rows.rt.end(), copies, 0);
		rows.finish();
		rows.rt.insert(rows.rt.end(), copies, 0);
		rows.finish();
		uint32 left = 1;
		for (uint32 length : different_lengths ? std::initializer_list<uint32>{128u, 256u, 512u} : std::initializer_list<uint32>{256u}) {
			rows.row({left, left + length - 1});
			for (uint32 i = 1; i + 1 < length; ++i) rows.row({left + i - 1, left + i});
			rows.row({left + length - 2});
			left += length;
		}
		auto graph = rows.graph(left);
		graph.expected = left;
		auto const work = check_review_graph(graph);
		CHECK(work.finish <= 4 * (uint64(graph.left) + graph.right + graph.edges.size()) * work.phases);
	}
}

namespace {
	struct scheduler_observer {
		bool started_b = false, finished_a = false, finished = false;

		void operator()(bool, uint64) const {}

		void engine_started_b() { started_b = true; }

		void engine_finished(bool auction) {
			finished = true;
			finished_a = auction;
		}
	};

	struct matching_csr_test {
		std::size_t left, right;
		std::vector<uint32> lo, lt, ro, rt;

		matching_csr_test(std::size_t l, std::size_t r, std::vector<g::arc<>> const &edges)
			: left(l), right(r), lo(l + 1), lt(edges.size()), ro(r + 1), rt(edges.size()) {
			for (auto const &e : edges) {
				++lo[e.from + 1];
				++ro[e.to + 1];
			}
			for (std::size_t i = 0; i < l; ++i) lo[i + 1] += lo[i];
			for (std::size_t i = 0; i < r; ++i) ro[i + 1] += ro[i];
			auto lc = lo, rc = ro;
			for (auto const &e : edges) {
				lt[lc[e.from]++] = e.to;
				rt[rc[e.to]++] = e.from;
			}
		}
	};
}

TEST_CASE("bipartite_matching: either scheduler winner is maximum", "[graph][matching-scheduler]") {
	for (unsigned scenario : {0u, 1u, 2u}) {
		CAPTURE(scenario);
		bool const want_a = scenario != 2u, want_b_started = scenario != 0u;
		auto graph = scenario == 0u ? matching_review::longer_paths(16) : matching_review::b1(192u, 2);
		if (scenario == 2u) {
			graph = {};
			graph.dimensions(40'000, 2, 1);
			for (uint32 i = 0; i < graph.left; ++i) {
				graph.add(0, 0);
				graph.add(0, 1);
			}
		}
		matching_csr_test csr(graph.left, graph.right, graph.edges);
		scheduler_observer work;

		// The engine takes its observer by value; reference fields forward the
		// optional scheduler hooks without adding any scheduling policy.
		struct observer {
			scheduler_observer &work;

			void operator()(bool, uint64) const {}

			void engine_started_b() const { work.engine_started_b(); }

			void engine_finished(bool a) const { work.engine_finished(a); }
		};

		auto const r = g::detail::bipartite_matching_csr(csr.left, csr.right, csr.lo, csr.lt, csr.ro, csr.rt, observer{work});
		REQUIRE(work.finished);
		CHECK(work.finished_a == want_a);
		CHECK(work.started_b == want_b_started);
#if !defined(_ITERATOR_DEBUG_LEVEL) || _ITERATOR_DEBUG_LEVEL == 0
		auto run = [&] { return g::detail::bipartite_matching_csr(csr.left, csr.right, csr.lo, csr.lt, csr.ro, csr.rt); };
		CHECK(atl_bench::memory::probe(run).allocations <= std::size_t(want_b_started ? 7 : 5));
#endif
		REQUIRE(r.size == graph.expected);
		auto const cover = g::minimum_vertex_cover(csr.left, csr.right, graph.edges, r);
		bool covered = true;
		for (auto const &e : graph.edges) covered &= cover.left[e.from] || cover.right[e.to];
		CHECK(covered);
	}
}

TEST_CASE("bipartite_matching: small ordinary shapes finish before B starts", "[graph][matching-scheduler][allocations]") {
	std::mt19937 rng(1);
	for (unsigned shape = 0; shape < 8; ++shape) {
		CAPTURE(shape);
		uint32 const n = 64, right = shape == 4 ? 8u : n;
		std::vector<g::arc<>> edges;
		if (shape == 0 || shape == 4 || shape == 5 || shape == 6) {
			uint32 const count = shape < 5 ? 2 * n : (shape == 5 ? n * n / 9 : n * n / 3);
			for (uint32 i = 0; i < count; ++i) edges.push_back({uint32(rng() % n), uint32(rng() % right)});
		} else if (shape == 7) {
			for (uint32 l = 0; l < n; ++l)
				for (uint32 w = 0; w < n; ++w) edges.push_back({l, w});
		} else if (shape == 3) {
			std::vector<uint32> pl(n), pr(n);
			for (uint32 i = 0; i < n; ++i) pl[i] = pr[i] = i;
			std::ranges::shuffle(pl, rng);
			std::ranges::shuffle(pr, rng);
			for (uint32 i = 0; i < n; ++i) {
				edges.push_back({pl[i], pr[i]});
				edges.push_back({pl[i], pr[(i + 1) % n]});
				edges.push_back({pl[i], pr[i < 8 ? uint32(rng() % (i + 1)) : i - uint32(rng() % 8)]});
			}
			std::ranges::shuffle(edges, rng);
		} else {
			for (uint32 i = 0; i < n; ++i) {
				if (shape == 1) {
					for (uint32 j = i >= 2 ? i - 2 : 0; j <= i; ++j) edges.push_back({i, j});
					if (i > 0) edges.push_back({i, uint32(rng() % i)});
				} else {
					edges.push_back({i, i});
					if (i > 0) edges.push_back({i, i - 1});
				}
			}
		}
		matching_csr_test csr(n, right, edges);
		bool started_b = false;

		struct observer {
			bool &started;

			void operator()(bool, uint64) const {}

			void engine_started_b() const { started = true; }
		};

		auto const r = g::detail::bipartite_matching_csr(n, right, csr.lo, csr.lt, csr.ro, csr.rt, observer{started_b});
		CHECK_FALSE(started_b);
		CHECK(r.size == augmenting_matching_size(n, right, edges));
#if !defined(_ITERATOR_DEBUG_LEVEL) || _ITERATOR_DEBUG_LEVEL == 0
		auto run = [&] { return g::bipartite_matching(n, right, edges); };
		CHECK(atl_bench::memory::probe(run).allocations <= 13);
#endif
	}
}

TEST_CASE("bipartite_matching: one-unit slices preserve both engines and HK paths", "[graph][matching-scheduler]") {
	for (uint32 mask = 0; mask < (1u << 9); ++mask) {
		std::vector<g::arc<>> edges;
		for (uint32 l = 0; l < 3; ++l)
			for (uint32 w = 0; w < 3; ++w)
				if (mask & (1u << (3 * l + w))) edges.push_back({l, w});
		matching_csr_test csr(3, 3, edges);
		for (bool auction : {false, true}) {
			g::detail::matching_engine engine(3, 3, csr.lo, csr.lt, csr.ro, csr.rt, auction);

			// Drive both real engines through every slice boundary.

			struct budget_observer {
				uint64 spent = 0;

				void operator()(bool, uint64) const {}

				void engine_work(bool, uint64 work) { spent = work; }
			} observe;

			CHECK(engine.run(0, observe) == (engine.limit == 0));
			uint64 calls = 0;
			while (!engine.run(1, observe)) {
				REQUIRE(observe.spent == 1);
				REQUIRE(++calls < 1024);
			}
			CHECK(engine.run(0, observe));
			CHECK(engine.result.size == augmenting_matching_size(3, 3, edges));
			certify(3, 3, edges, engine.result);
		}
	}
	// Force suspension in a long duplicate row and during a multi-edge flip.
	std::vector<g::arc<>> edges(4096, {1, 0});
	edges.insert(edges.begin(), {{0, 0}, {0, 1}});
	matching_csr_test csr(2, 2, edges);
	for (bool auction : {false, true}) {
		g::detail::matching_engine engine(2, 2, csr.lo, csr.lt, csr.ro, csr.rt, auction);

		struct budget_observer {
			uint64 spent = 0;

			void operator()(bool, uint64) const {}

			void engine_work(bool, uint64 work) { spent = work; }
		} observe;

		uint64 calls = 0;
		while (!engine.run(1, observe)) {
			REQUIRE(observe.spent == 1);
			REQUIRE(++calls < 1000000);
		}
		CHECK(engine.result.size == 2);
		certify(2, 2, edges, engine.result);
	}
}

TEST_CASE("bipartite_matching: uncapped auction stays linear on the rm6 multigraph", "[graph][matching-scheduler]") {
	for (uint32 k : {8u, 16u, 32u, 64u, 128u}) {
		CAPTURE(k);
		auto const graph = matching_review::uncapped_auction(k);
		matching_csr_test csr(graph.left, graph.right, graph.edges);
		uint64 a = 0, b = 0;
		bool winner_a = false;

		struct observer {
			uint64 &a, &b;
			bool &winner_a;

			void operator()(bool, uint64) const {}

			void engine_work(bool auction, uint64 count) const { (auction ? a : b) += count; }

			void engine_finished(bool auction) const { winner_a = auction; }
		};

		auto const matching = g::detail::bipartite_matching_csr(csr.left, csr.right, csr.lo, csr.lt, csr.ro, csr.rt, observer{a, b, winner_a});
		REQUIRE(matching.size == graph.expected);
		certify(csr.left, csr.right, graph.edges, matching);
		CHECK(winner_a);
		CHECK(b == 0);
		// A fixed bound independent of the number of distinct path lengths.
		CHECK(a <= 280 * uint64(graph.left));
	}
}

TEST_CASE("bipartite_matching: exact auction slice completion does not allocate B", "[graph][matching-scheduler]") {
	constexpr uint32 n = 5'999'999;
	std::vector<uint32> lo{0, 1, 1}, ro(n + 1), lt{n - 1}, rt{0};
	ro.back() = 1;
	bool started = false;
	uint64 charged = 0;

	struct observer {
		bool &started;
		uint64 &charged;

		void operator()(bool, uint64) const {}

		void engine_started_b() const { started = true; }

		void engine_work(bool, uint64 work) const { charged += work; }
	};

	auto const matching = g::detail::bipartite_matching_csr(2, n, lo, lt, ro, rt, observer{started, charged});
	CHECK(matching.size == 1);
	CHECK(charged == 6'000'000);
	CHECK_FALSE(started);
}

TEST_CASE("bipartite_matching: greedy certificates avoid HK scratch", "[graph][matching-scheduler][allocations]") {
	STATIC_REQUIRE(!std::is_copy_constructible_v<g::detail::matching_engine>);
	STATIC_REQUIRE(!std::is_copy_assignable_v<g::detail::matching_engine>);
	STATIC_REQUIRE(!std::is_move_constructible_v<g::detail::matching_engine>);
	STATIC_REQUIRE(!std::is_move_assignable_v<g::detail::matching_engine>);
	std::vector<g::arc<>> edges{{0, 0}, {0, 1}};
	matching_csr_test csr(2, 3, edges);

	struct observer {
		uint64 auction = 0, greedy = 0, phases = 0;

		void operator()(bool a, uint64 n) { (a ? auction : phases) += n; }

		void greedy_work(uint64 n) { greedy += n; }
	} observe;

	g::detail::matching_engine engine(2, 3, csr.lo, csr.lt, csr.ro, csr.rt, false);
	while (!engine.run(1, observe)) {
	}
	REQUIRE(engine.result.size == 1);
	CHECK(observe.auction == 0);
	CHECK(observe.greedy == 3);
	CHECK(observe.phases == 0);
	CHECK(engine.active.capacity() == 0);
	CHECK(engine.dist.capacity() == 0);
	CHECK(engine.cursor.capacity() == 0);
	CHECK(engine.queue.capacity() == 0);
}

TEST_CASE("bipartite_matching: sparse certificates stop before the initial queue ends", "[graph][matching-scheduler]") {
	for (uint32 position : {0u, 64u, 127u}) {
		std::vector<g::arc<>> edges{{0, position}};
		auto const matching = g::bipartite_matching(2, 128, edges);
		REQUIRE(matching.size == 1);
		certify(2, 128, edges, matching);
		matching_csr_test csr(2, 128, edges);
		g::detail::matching_engine engine(2, 128, csr.lo, csr.lt, csr.ro, csr.rt, true);

		struct observer {
			uint64 charged = 0;

			void operator()(bool, uint64) const noexcept {}

			void engine_work(bool, uint64 work) noexcept { charged += work; }
		} observe;

		REQUIRE(engine.run(129, observe));
		CHECK(engine.head == position + 1);
		CHECK(observe.charged == uint64(position) + 2);
	}
}

TEST_CASE("bipartite_matching: random auction slices preserve every uncapped reference decision", "[graph][matching-scheduler]") {
	std::mt19937 rng(831);
	for (unsigned sample = 0; sample < 1000; ++sample) {
		uint32 const left = 1 + uint32(rng() % 12), right = 1 + uint32(rng() % 12);
		std::vector<g::arc<>> edges;
		uint32 const count = uint32(rng() % 128);
		for (uint32 i = 0; i < count; ++i) edges.push_back({uint32(rng() % left), uint32(rng() % right)});
		matching_csr_test csr(left, right, edges);
		g::bipartite_matching_result reference{0, std::vector<uint32>(left, g::none), std::vector<uint32>(right, g::none)};
		std::vector<uint64> labels(left);
		std::vector<uint32> bidders(right), queue;
		for (uint32 w = 0; w < right; ++w) bidders[w] = w;
		uint64 const period = uint64(left) + right, infinity = (std::numeric_limits<uint64>::max)();
		uint64 ticks = period;
		std::size_t head = 0;
		while (head < bidders.size() && reference.size < (std::min)(left, right)) {
			if (ticks == period) {
				std::ranges::fill(labels, infinity);
				queue.clear();
				for (uint32 l = 0; l < left; ++l)
					if (reference.left_pair[l] == g::none) {
						labels[l] = 0;
						queue.push_back(l);
					}
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const l = queue[at];
					for (uint32 p = csr.lo[l]; p < csr.lo[l + 1]; ++p) {
						uint32 const next = reference.right_pair[csr.lt[p]];
						if (next != g::none && labels[next] > labels[l] + 2) {
							labels[next] = labels[l] + 2;
							queue.push_back(next);
						}
					}
				}
				ticks = 0;
			}
			++ticks;
			uint32 const w = bidders[head++];
			uint32 best = g::none;
			uint64 minimum = infinity;
			for (uint32 p = csr.ro[w]; p < csr.ro[w + 1]; ++p)
				if (labels[csr.rt[p]] < minimum) {
					best = csr.rt[p];
					minimum = labels[best];
				}
			if (best == g::none) continue;
			uint32 const old = reference.left_pair[best];
			if (old == g::none)
				++reference.size;
			else {
				reference.right_pair[old] = g::none;
				bidders.push_back(old);
			}
			reference.left_pair[best] = w;
			reference.right_pair[w] = best;
			labels[best] = minimum + 2;
		}
		g::detail::matching_engine engine(left, right, csr.lo, csr.lt, csr.ro, csr.rt, true);

		struct observer {
			uint64 spent = 0;

			void operator()(bool, uint64) const {}

			void engine_work(bool, uint64 work) { spent = work; }
		} observe;

		uint64 calls = 0;
		while (true) {
			uint64 const allowance = 1 + uint64(rng() % 31);
			bool const done = engine.run(allowance, observe);
			CHECK(observe.spent <= allowance);
			if (done) break;
			REQUIRE(observe.spent == allowance);
			REQUIRE(++calls < 100000);
		}
		CHECK(engine.result.size == reference.size);
		CHECK(engine.result.left_pair == reference.left_pair);
		CHECK(engine.result.right_pair == reference.right_pair);
		// Exercise the otherwise impractically large graph's label fallback too.
		g::detail::matching_engine whole(left, right, csr.lo, csr.lt, csr.ro, csr.rt, true);
		whole.wide_labels = true;
		whole.level_large.resize(left);
		whole.level.clear();
		REQUIRE(whole.run((std::numeric_limits<uint64>::max)(), observe));
		CHECK(engine.result.left_pair == whole.result.left_pair);
		CHECK(engine.result.right_pair == whole.result.right_pair);
		certify(left, right, edges, engine.result);
	}
}

TEST_CASE("bipartite_matching: charged scheduler inequalities include setup slices", "[graph][matching-scheduler]") {
	for (unsigned scenario : {0u, 1u, 2u, 3u}) {
		auto graph = scenario == 0 ? matching_review::longer_paths(16) : matching_review::uncapped_auction(256);
		if (scenario == 2) graph = matching_review::b1(192, 2);
		if (scenario == 3) {
			graph = {};
			graph.dimensions(40000, 2, 1);
			for (uint32 i = 0; i < graph.left; ++i) {
				graph.add(0, 0);
				graph.add(0, 1);
			}
		}
		matching_csr_test csr(graph.left, graph.right, graph.edges);

		struct observer {
			uint64 &a, &b;

			void operator()(bool, uint64) const {}

			void engine_work(bool auction, uint64 work) const { (auction ? a : b) += work; }
		};

		uint64 solo_a = 0, solo_b = 0;
		observer observe{solo_a, solo_b};
		g::detail::matching_engine a(csr.left, csr.right, csr.lo, csr.lt, csr.ro, csr.rt, true);
		g::detail::matching_engine b(csr.left, csr.right, csr.lo, csr.lt, csr.ro, csr.rt, false);
		while (!a.run(4096, observe)) {
		}
		while (!b.run(4096, observe)) {
		}
		uint64 raced_a = 0, raced_b = 0;
		auto const result = g::detail::bipartite_matching_csr(csr.left, csr.right, csr.lo, csr.lt, csr.ro, csr.rt, observer{raced_a, raced_b});
		REQUIRE(result.size == a.result.size);
		REQUIRE(result.size == b.result.size);
		uint64 const total = raced_a + raced_b, start = 6'000'000;
		CHECK(total <= start + 100 * solo_b);
		if (solo_a <= start)
			CHECK(total == solo_a);
		else
			CHECK(total <= solo_a + 256 + (2311 * (solo_a - start) + 202751) / 202752);
	}
}

TEST_CASE("bipartite_matching: unsaturated half-distances preserve the relabel clock", "[graph][matching-scheduler]") {
	std::vector<g::arc<>> edges{{0, 0}, {0, 1}, {0, 2}};
	matching_csr_test csr(2, 3, edges);
	g::detail::matching_engine engine(2, 3, csr.lo, csr.lt, csr.ro, csr.rt, true);
	g::detail::matching_work_observer observe;
	CHECK(engine.queue.capacity() == 0);
	while (!engine.run(1, observe)) {
	}
	CHECK(engine.level[0] == g::none);
	CHECK(engine.queue.capacity() >= 2);
	CHECK(engine.result.size == 1);
	certify(2, 3, edges, engine.result);
}

TEST_CASE("bipartite_matching: isolated lefts are collected once for HK", "[graph][matching-scheduler]") {
	for (uint32 isolated : {0u, 2u, 7u}) {
		std::vector<g::arc<>> edges;
		for (uint32 l = 0; l < 8; ++l)
			if (l != isolated) edges.push_back({l, 0});
		matching_csr_test csr(8, 2, edges);
		g::detail::matching_engine engine(8, 2, csr.lo, csr.lt, csr.ro, csr.rt, false);
		g::detail::matching_work_observer observe;
		while (!engine.run(1, observe)) {
		}
		CHECK_FALSE(engine.all_left_active);
		CHECK(engine.one_left_isolated);
		CHECK(engine.active.capacity() == 0);
		CHECK(engine.active_count == 7);
		std::size_t gap = 0;
		for (uint32 i = 0; i < 7; ++i) CHECK(engine.active_left(i, gap) == i + uint32(i >= isolated));
		CHECK(engine.queue.capacity() >= engine.active_count);
		CHECK(engine.queue.size() <= engine.active_count);
		CHECK(engine.result.size == 1);
		certify(8, 2, edges, engine.result);
	}
}

TEST_CASE("bipartite_matching: initial right reservations accept one-unit slices", "[graph][matching-scheduler]") {
	for (uint32 n : {1u, 4096u, 65536u}) {
		std::vector<g::arc<>> edges{{0, n - 1}};
		matching_csr_test csr(1, n, edges);
		g::detail::matching_engine engine(1, n, csr.lo, csr.lt, csr.ro, csr.rt, true);
		g::detail::matching_work_observer observe;
		uint64 calls = 1;
		while (!engine.run(1, observe)) ++calls;
		CHECK(calls == uint64(n) + 1);
		certify(1, n, edges, engine.result);
	}
}

TEST_CASE("bipartite_matching: compact HK sentinel boundary supports deep flips", "[graph][matching-scheduler]") {
	for (uint32 n : {65535u, 65536u}) {
		std::vector<g::arc<>> edges;
		for (uint32 l = 0; l + 1 < n; ++l) {
			edges.push_back({l, l});
			edges.push_back({l, l + 1});
		}
		edges.push_back({n - 1, 0});
		matching_csr_test csr(n, n, edges);
		g::detail::matching_engine engine(n, n, csr.lo, csr.lt, csr.ro, csr.rt, false);
		g::detail::matching_work_observer observe;
		while (!engine.run(4096, observe)) {
		}
		CHECK(engine.queue.narrow == (n == 65535u));
		CHECK(engine.dist.narrow == (n == 65535u));
		REQUIRE(engine.result.size == n);
		certify(n, n, edges, engine.result);
	}
}

TEST_CASE("bipartite_matching: compact buffer decodes its sentinel consistently", "[graph][matching-scheduler]") {
	for (bool narrow : {false, true}) {
		g::detail::matching_index_buffer buffer;
		buffer.narrow = narrow;
		buffer.push_back(g::none);
		CHECK(buffer[0] == g::none);
		CHECK(buffer.back() == buffer[0]);
	}
}

TEST_CASE("bipartite_matching: unsaturated label width includes the last finite value", "[graph][matching-scheduler]") {
	using engine = g::detail::matching_engine;
	constexpr uint32 infinity = (std::numeric_limits<uint32>::max)();
	CHECK_FALSE(engine::needs_wide_labels(1, infinity - 2));
	CHECK(engine::needs_wide_labels(1, infinity - 1));
	CHECK_FALSE(engine::needs_wide_labels(infinity / 2, 1));
	CHECK(engine::needs_wide_labels(infinity / 2, 2));
}

TEST_CASE("bipartite_matching: compact distances support wide left ids", "[graph][matching-scheduler]") {
	std::vector<g::arc<>> edges{{99998, 0}, {99998, 1}, {99999, 0}};
	matching_csr_test csr(100000, 2, edges);
	g::detail::matching_engine engine(100000, 2, csr.lo, csr.lt, csr.ro, csr.rt, false);
	g::detail::matching_work_observer observe;
	while (!engine.run(4096, observe)) {
	}
	CHECK_FALSE(engine.queue.narrow);
	CHECK(engine.dist.narrow);
	CHECK(engine.dist.size() == 100000);
	CHECK(engine.result.size == 2);
	certify(100000, 2, edges, engine.result);
}

TEST_CASE("bipartite_matching: unreachable bidders preserve the uncapped relabel period", "[graph][matching-scheduler]") {
	for (uint32 s : {4u, 8u, 12u}) {
		uint32 const k = s * s, d = k * k, n = s * (s + 3) / 2;
		uint32 const left = k + 5 + n, right = d + left;
		std::vector<g::arc<>> edges;
		for (uint32 j = 0; j < d; ++j) edges.push_back({0, j});
		edges.push_back({1, d});
		edges.push_back({1, d + 1});
		for (uint32 j = 0; j < k + 2; ++j) {
			uint32 const w = d + 2 + j;
			if (j == k - 1) {
				edges.push_back({k + 1, w});
				edges.push_back({k + 2, w});
			} else {
				for (uint32 i = 0; i < k; ++i) edges.push_back({2 + i, w});
			}
		}
		edges.push_back({k + 3, d + k + 4});
		for (uint32 j = 0; j < d; ++j) edges.push_back({k + 4, d + k + 4});
		uint32 l = k + 5, r = d + k + 5;
		for (uint32 t = 1; t <= s; ++t) {
			edges.push_back({l + t, r});
			for (uint32 j = 0; j < t; ++j) {
				edges.push_back({l + j, r + j});
				edges.push_back({l + j, r + j + 1});
			}
			l += t + 1;
			r += t + 1;
		}
		matching_csr_test csr(left, right, edges);

		struct observer {
			uint64 work = 0;

			void operator()(bool, uint64) const {}

			void engine_work(bool, uint64 count) { work += count; }
		} observe;

		g::detail::matching_engine engine(left, right, csr.lo, csr.lt, csr.ro, csr.rt, true);
		REQUIRE(engine.run((std::numeric_limits<uint64>::max)(), observe));
		CHECK(engine.result.size == left - 1);
		CHECK(observe.work == 9 * uint64(d) + 9 * uint64(left) + 4 * uint64(k) + 2 * uint64(s) + 17 + 2 * uint64(left) * k);
	}
}

TEST_CASE("bipartite_matching: dense gap ids resume across HK roots and phases", "[graph][matching-scheduler]") {
	for (auto holes : {std::pair{0u, 1u}, std::pair{0u, 13u}, std::pair{4u, 5u}, std::pair{5u, 9u}}) {
		auto const id = [&](uint32 i) {
			if (i >= holes.first) ++i;
			if (i >= holes.second) ++i;
			return i;
		};
		std::vector<g::arc<>> edges;
		for (uint32 i = 0; i < 11; ++i) {
			edges.push_back({id(i), i});
			edges.push_back({id(i), i + 1});
		}
		edges.push_back({id(11), 0});
		matching_csr_test csr(14, 12, edges);
		g::detail::matching_engine engine(14, 12, csr.lo, csr.lt, csr.ro, csr.rt, false);
		g::detail::matching_work_observer observe;
		while (!engine.run(1, observe)) {
		}
		CHECK(engine.active_gaps);
		CHECK(engine.active.size() == 2);
		CHECK(engine.active_count == 12);
		std::size_t gap = 0;
		for (uint32 i = 0; i < 12; ++i) CHECK(engine.active_left(i, gap) == id(i));
		CHECK(engine.result.size == 12);
		certify(14, 12, edges, engine.result);
	}
}
