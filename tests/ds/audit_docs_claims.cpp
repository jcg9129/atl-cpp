#include <atl/ds/btree_map.hpp>
#include <atl/ds/persistent_segment_tree.hpp>
#include <atl/ds/persistent_vector.hpp>
#include <atl/ds/splay_engine.hpp>
#include <atl/types/alias.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace {
	/** @brief Reject large allocations only while testing the representable splay limit. */
	bool audit_reject_large_allocations = false;
	/** @brief Count allocations during a reserved mutation burst. */
	bool audit_watch_allocations = false;
	/** @brief Set when the large-allocation probe rejected a request. */
	bool audit_rejected_large_allocation = false;
	/** @brief Allocations observed in that burst. */
	std::size_t audit_allocation_count = 0;
	/** @brief Bytes requested in that burst. */
	std::size_t audit_allocation_bytes = 0;

	/** @brief Allocate test storage, with an optional bounded allocation probe. */
	void *audit_allocate(std::size_t bytes) {
		if (audit_watch_allocations) {
			++audit_allocation_count;
			audit_allocation_bytes += bytes;
		}
		if (audit_reject_large_allocations && bytes > 1048576) {
			audit_rejected_large_allocation = true;
			throw std::bad_alloc{};
		}
		if (void *result = std::malloc(bytes ? bytes : 1)) return result;
		throw std::bad_alloc{};
	}
}

/** @brief Replace scalar allocation for the audit probes. */
void *operator new(std::size_t bytes) { return audit_allocate(bytes); }

/** @brief Replace array allocation for the audit probes. */
void *operator new[](std::size_t bytes) { return audit_allocate(bytes); }

/** @brief Release scalar probe storage. */
void operator delete(void *pointer) noexcept { std::free(pointer); }

/** @brief Release array probe storage. */
void operator delete[](void *pointer) noexcept { std::free(pointer); }

/** @brief Release sized scalar probe storage. */
void operator delete(void *pointer, std::size_t) noexcept { std::free(pointer); }

/** @brief Release sized array probe storage. */
void operator delete[](void *pointer, std::size_t) noexcept { std::free(pointer); }

TEST_CASE("persistent segment reserve counting a range copy as two covers both boundaries") {
	std::array<int, 64> values{};
	atl::persistent_segment_tree tree(values, 0, std::plus<int>{});
	auto source = tree.set(0, 100).set(1, 1).set(62, 2).set(63, 200);
	tree.reserve(2 * 256);
	audit_allocation_count = 0;
	audit_watch_allocations = true;
	bool correct = true;
	for (int i = 0; i < 256; ++i) {
		auto version = tree.copy_range(source, 1, 63);
		correct = correct && version.fold() == 3;
	}
	audit_watch_allocations = false;
	REQUIRE(correct);
	REQUIRE(audit_allocation_count == 0);
}

TEST_CASE("semi vector fresh growth does not log unchanged child links") {
	using pool_type = atl::detail::semi_rrb_tree_pool<int, 2>;
	pool_type pool;
	pool_type::handle version{};
	std::array<pool_type::handle, 4> saved{};
	std::size_t saved_count = 0;
	for (int i = 0; i < 8193; ++i) {
		version = pool.push_back(version, int(i));
		if (i == 31 || i == 511 || i == 2047 || i == 8191) saved[saved_count++] = version;
	}
	REQUIRE(pool.branches.size() < 8193);
	for (auto const old : saved) {
		REQUIRE(pool.at(old, 0) == 0);
		REQUIRE(pool.at(old, old.size - 1) == int(old.size - 1));
	}
	REQUIRE(pool.at(version, 8192) == 8192);
}

TEST_CASE("splay reservation accepts every nonzero uint32 id when size_t permits") {
	if constexpr (sizeof(std::size_t) > sizeof(atl::uint32)) {
		atl::splay_links links;
		audit_reject_large_allocations = true;
		bool reached_allocator = false;
		try {
			links.reserve((std::numeric_limits<atl::uint32>::max)());
		} catch (std::bad_alloc const &) {
			reached_allocator = true;
		} catch (...) {
			audit_reject_large_allocations = false;
			throw;
		}
		audit_reject_large_allocations = false;
		REQUIRE(reached_allocator);
		REQUIRE(audit_rejected_large_allocation);
	}
}

TEST_CASE("B-tree reserve covers splits of already full leaves") {
	std::vector<int> keys;
	for (int i = 0; i < 8319; ++i) keys.push_back(2 * i);
	atl::btree_set<int> tree(atl::sorted_unique_t{}, keys);
	tree.reserve(65);
	audit_allocation_count = 0;
	audit_watch_allocations = true;
	for (int i = 0; i < 65; ++i) tree.insert(130 * i + 1);
	audit_watch_allocations = false;
	REQUIRE(audit_allocation_count == 0);
	REQUIRE(tree.size() == 8384);
	for (int i = 0; i < 65; ++i) REQUIRE(tree.contains(130 * i + 1));
}

namespace {
	/** @brief Bytes a fresh dense 8319-key B-tree requests for `reserve(n)`. */
	std::size_t btree_reserve_bytes(std::size_t n) {
		std::vector<int> keys;
		for (int i = 0; i < 8319; ++i) keys.push_back(2 * i);
		atl::btree_set<int> tree(atl::sorted_unique_t{}, keys);
		audit_allocation_bytes = 0;
		audit_watch_allocations = true;
		tree.reserve(n);
		audit_watch_allocations = false;
		return audit_allocation_bytes;
	}
}

TEST_CASE("B-tree reserve of one key on a dense tree stays small") {
	REQUIRE(btree_reserve_bytes(1) < btree_reserve_bytes(65));
}
