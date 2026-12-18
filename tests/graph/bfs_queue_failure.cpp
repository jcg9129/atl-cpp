#include <atl/graph/traversal.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <new>
#include <vector>
#include "../expect_abort.hpp"

namespace {
	bool fail_array = false;

	struct allocation_failure {};
}

// The BFS queue uses array new; vectors and the test framework use scalar new.
void *operator new[](std::size_t size) {
	if (fail_array) {
		fail_array = false;
		throw allocation_failure{};
	}
	return ::operator new(size);
}

void operator delete[](void *data) noexcept { ::operator delete(data); }

void operator delete[](void *data, std::size_t) noexcept { ::operator delete(data); }

TEST_CASE("BFS external queue failure abandons private and shared runs consistently", "[graph]") {
	namespace g = atl::graph;
	std::vector<std::vector<g::vertex_id>> rows(70);
	for (g::vertex_id v = 0; v + 1 < rows.size(); ++v) rows[v] = {v, v + 1, v + 1};
	for (bool shared : {false, true}) {
		g::epoch_marker marks(rows.size());
		auto view = g::bfs(rows, 0, marks);
		{
			auto cursor = view.begin();
			for (int i = 0; i < 15; ++i) ++cursor;
			auto run = [&](auto &it) {
				fail_array = true;
				REQUIRE_THROWS_AS(++it, allocation_failure);
				REQUIRE_FALSE(fail_array);
				REQUIRE(it == view.end());
				// Marks already published to the caller persist when growth abandons the run.
				REQUIRE(view.reachable(16));
				if (!shared) REQUIRE(atl_test::aborts([&] { (void)view.rest(); }));
				auto copy = it;
				REQUIRE(view.rest().empty());
				REQUIRE(copy == view.end());
			};
			if (shared) {
				auto copy = cursor;
				run(copy);
			} else {
				run(cursor);
			}
		}
		REQUIRE(view.rest().empty());
		marks.next_run();
		std::size_t count = 0;
		for (auto node : view) {
			REQUIRE(node.vertex == count);
			REQUIRE(node.parent == (count ? count - 1 : 0));
			REQUIRE(node.depth == count);
			++count;
		}
		REQUIRE(count == rows.size());
	}
}

TEST_CASE("BFS external queue failure releases its retained allocation on unwinding", "[graph]") {
	namespace g = atl::graph;
	std::array<std::array<g::vertex_id, 1>, 3> const rows{{{1}, {2}, {2}}};
	g::epoch_marker marks(rows.size());
	auto view = g::bfs(rows, 0, marks);
	REQUIRE_THROWS_AS(([&] {
						  auto cursor = view.begin();
						  fail_array = true;
						  ++cursor;
					  }()),
					  allocation_failure);
	REQUIRE(view.rest().empty());
	view.finish();
	marks.next_run();
	std::size_t count = 0;
	for ([[maybe_unused]] auto node : view) ++count;
	REQUIRE(count == rows.size());
}

TEST_CASE("BFS queue failure while appending pending sources abandons the run", "[graph]") {
	namespace g = atl::graph;
	std::array<std::array<g::vertex_id, 0>, 3> const rows{};
	std::array<g::vertex_id, 3> const sources{0, 1, 2};
	g::epoch_marker marks(rows.size());
	auto view = g::bfs(rows, sources, marks);
	{
		auto cursor = view.begin();
		fail_array = true;
		REQUIRE_THROWS_AS(++cursor, allocation_failure);
		REQUIRE(cursor == view.end());
		REQUIRE(view.reachable(0));
		REQUIRE(view.reachable(1));
		REQUIRE_FALSE(view.reachable(2));
	}
	view.finish();
}

TEST_CASE("BFS initial queue failure rolls back retained state and preserves external marks", "[graph]") {
	namespace g = atl::graph;
	std::array<std::array<g::vertex_id, 1>, 3> const rows{{{1}, {2}, {2}}};
	for (bool use_rest : {false, true}) {
		for (bool clear_marks : {false, true}) {
			g::epoch_marker marks(rows.size());
			auto view = g::bfs(rows, 0, marks);
			fail_array = true;
			REQUIRE_THROWS_AS(view.begin(), allocation_failure);
			REQUIRE_FALSE(fail_array);
			REQUIRE(marks.visited(0));
			REQUIRE(view.reachable(0));
			REQUIRE_FALSE(marks.visited(1));
			if (clear_marks) marks.next_run();
			std::vector<g::vertex_id> visited;
			auto consume = [&](auto &&range) {
				for (auto node : range) visited.push_back(node.vertex);
			};
			if (use_rest)
				consume(view.rest());
			else
				consume(view);
			if (clear_marks)
				REQUIRE(visited == std::vector<g::vertex_id>{0, 1, 2});
			else
				REQUIRE(visited.empty());
		}
	}
}

TEST_CASE("BFS initial owned queue failure discards marks and permits retry", "[graph]") {
	namespace g = atl::graph;
	std::array<std::array<g::vertex_id, 1>, 3> const rows{{{1}, {2}, {2}}};
	auto view = g::bfs(rows, 0);
	fail_array = true;
	REQUIRE_THROWS_AS(view.begin(), allocation_failure);
	REQUIRE_FALSE(fail_array);
	REQUIRE_FALSE(view.reachable(0));
	std::vector<g::vertex_id> visited;
	for (auto node : view) visited.push_back(node.vertex);
	REQUIRE(visited == std::vector<g::vertex_id>{0, 1, 2});
}
