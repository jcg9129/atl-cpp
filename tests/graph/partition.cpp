#include <atl/graph/partition.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
#include <memory>
#include <random>
#include <vector>
#include "../expect_abort.hpp"
#include "copy_failure_test_support.hpp"

namespace g = atl::graph;
using atl::uint32;

TEST_CASE("vertex_partition: groups match bucket oracle on random partitions", "[graph]") {
	std::mt19937 rng(3);
	for (int iter = 0; iter < 500; ++iter) {
		std::size_t const n = rng() % 40, count = n == 0 ? 0 : 1 + rng() % n;
		std::vector<uint32> component(n);
		for (std::size_t v = 0; v < n; ++v) component[v] = v < count ? uint32(v) : uint32(rng() % count);
		std::ranges::shuffle(component, rng);
		g::vertex_partition const p{component, count};
		std::vector<std::vector<g::vertex_id>> nested(p.count());
		for (std::size_t v = 0; v < p.component.size(); ++v) nested[p.component[v]].push_back(g::vertex_id(v));
		auto const flat = p.groups();
		REQUIRE(flat.count() == count);
		REQUIRE(flat.members.size() == n);
		REQUIRE(flat.offsets.back() == n);
		for (std::size_t c = 0; c < count; ++c)
			REQUIRE(std::ranges::equal(flat[c], nested[c]));
	}
}

TEST_CASE("vertex_groups: empty and out-of-range", "[graph]") {
	g::vertex_groups const none;
	REQUIRE(none.count() == 0);
	REQUIRE(g::vertex_partition{{}, 0}.groups().count() == 0);
	g::vertex_partition const p{{1, 0, 1}, 2};
	auto const flat = p.groups();
	REQUIRE(flat[0].size() == 1);
	REQUIRE(flat[1].size() == 2);
	CHECK(atl_test::aborts([&] { (void)flat[2]; }));
}

TEST_CASE("vertex_partition: out-of-range component id aborts", "[graph]") {
	CHECK(atl_test::aborts([] { g::vertex_partition const p{{0, 2, 1}, 2}; (void)p; }));
	CHECK(atl_test::aborts([] { g::vertex_partition const p{{0}, 0}; (void)p; }));
}

TEST_CASE("vertex_partition: unused ids and empty slices", "[graph]") {
	g::vertex_partition const empty{{}, 3};
	auto const flat = empty.groups();
	REQUIRE(empty.groups().size() == 3);
	for (std::size_t group = 0; group < flat.count(); ++group) REQUIRE(flat[group].empty());
	g::vertex_partition const partition{{0, 2}, 3};
	REQUIRE(partition.groups()[1].empty());
	REQUIRE(atl_test::aborts([&] { (void)partition.same(0, 2); }));
}

TEST_CASE("vertex_partition: many singleton components and unused ids", "[graph]") {
	constexpr uint32 n = 100'000;
	std::vector<uint32> ids(n);
	for (uint32 v = 0; v < n; ++v) ids[v] = 2 * (n - 1 - v);
	g::vertex_partition const p{std::move(ids), 2 * n};
	auto const flat = p.groups();
	REQUIRE(flat.count() == 2 * n);
	REQUIRE(flat.members.size() == n);
	for (uint32 c = 0; c < 2 * n; ++c) {
		if (c % 2 == 0) {
			if (flat[c].size() != 1 || flat[c][0] != n - 1 - c / 2) FAIL("incorrect singleton " << c);
		} else if (!flat[c].empty()) {
			FAIL("nonempty unused component " << c);
		}
	}
}

static_assert(std::ranges::random_access_range<g::vertex_groups>);
static_assert(std::ranges::random_access_range<g::vertex_groups const>);
static_assert(std::ranges::sized_range<g::vertex_groups>);
static_assert(std::same_as<std::ranges::range_value_t<g::vertex_groups>, std::span<g::vertex_id const>>);

TEST_CASE("vertex_groups: random access and range iteration", "[graph]") {
	auto const groups = g::vertex_partition{{2, 0, 2}, 4}.groups();
	REQUIRE(groups.end() - groups.begin() == 4);
	REQUIRE((groups.begin() + 2)[0][1] == 2);
	REQUIRE((*(2 + groups.begin())).size() == 2);
	auto it = groups.end();
	REQUIRE((*--it).empty());
	it -= 2;
	REQUIRE((*it++).empty());
	REQUIRE((*it--).size() == 2);
	REQUIRE(it < groups.end());
	std::size_t members = 0;
	for (auto group : groups) members += group.size();
	REQUIRE(members == 3);
	g::vertex_groups const empty;
	REQUIRE(empty.begin() == empty.end());
}

TEST_CASE("vertex groups and partitions: moved sources report empty", "[graph]") {
	atl::graph::vertex_groups groups{{0, 1}, {0}};
	auto moved = std::move(groups);
	REQUIRE(groups.count() == 0);
	REQUIRE(groups.empty());
	REQUIRE(groups.begin() == groups.end());
	REQUIRE(groups.members.empty());
	groups = std::move(moved);
	REQUIRE(moved.count() == 0);
	atl::graph::vertex_partition partition({0}, 1);
	auto owned = std::move(partition);
	REQUIRE(partition.count() == 0);
	REQUIRE(partition.component.empty());
	REQUIRE(partition.groups().empty());
	partition = std::move(owned);
	REQUIRE(owned.count() == 0);
}

TEST_CASE("vertex groups and partitions: failed allocation leaves empty reusable objects", "[graph]") {
	g::vertex_partition const source(std::vector<uint32>(1024, 1), 2);
	for (std::size_t failure : {std::size_t(0), std::size_t(1)}) {
		auto destination = g::vertex_partition({0}, 1).groups();
		auto incoming = source.groups();
		graph_copy_test::allocations_before_failure = failure;
		bool threw = false;
		try {
			destination = incoming;
		} catch (std::bad_alloc const &) {
			threw = true;
		}
		graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
		REQUIRE(threw);
		REQUIRE(destination.offsets.empty());
		REQUIRE(destination.members.empty());
		REQUIRE(destination.empty());
		REQUIRE(destination.begin() == destination.end());
		destination = incoming;
		REQUIRE(destination.members == incoming.members);
	}
	g::vertex_partition destination({0}, 1);
	graph_copy_test::allocations_before_failure = 0;
	bool threw = false;
	try {
		destination = source;
	} catch (std::bad_alloc const &) {
		threw = true;
	}
	graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
	REQUIRE(threw);
	REQUIRE(destination.component.empty());
	REQUIRE(destination.count() == 0);
	REQUIRE(destination.groups().empty());
	destination = source;
	REQUIRE(destination.count() == 2);
	REQUIRE(destination.component == source.component);
}

TEST_CASE("vertex groups and partitions: copy assignment reuses sufficient capacity", "[graph]") {
	g::vertex_groups groups({0, 1}, {0}), incoming({0, 1}, {1});
	g::vertex_partition partition({0}, 1), source({1}, 2);
	graph_copy_test::allocations_before_failure = 0;
	bool threw = false;
	try {
		groups = incoming;
		partition = source;
	} catch (std::bad_alloc const &) {
		threw = true;
	}
	graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
	REQUIRE_FALSE(threw);
	REQUIRE(groups.members == incoming.members);
	REQUIRE(groups.offsets == incoming.offsets);
	REQUIRE(partition.component == source.component);
	REQUIRE(partition.count() == 2);
	auto const *groups_alias = std::addressof(groups);
	auto const *partition_alias = std::addressof(partition);
	groups = *groups_alias;
	partition = *partition_alias;
	REQUIRE(groups[0][0] == 1);
	REQUIRE(partition.count() == 2);
}

TEST_CASE("vertex_groups: copies preserve both valid empty representations", "[graph]") {
	g::vertex_groups initial;
	auto moved = std::move(initial);
	auto copied = initial;
	REQUIRE(copied.offsets.empty());
	REQUIRE(copied.members.empty());
	REQUIRE(copied.count() == 0);
	REQUIRE(copied.begin() == copied.end());
	copied = moved;
	REQUIRE(copied.offsets == std::vector<uint32>{0});
	REQUIRE(copied.members.empty());
	REQUIRE(copied.count() == 0);
}
