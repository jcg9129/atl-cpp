#include <atl/utils/counting_sort.hpp>
#include <atl/utils/radix_sort.hpp>
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>
#include "../fuzz_support.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;

	template<typename SortKey>
	struct SortRecord {
		SortKey key;
		std::uint32_t serial;
		bool operator==(SortRecord const &) const = default;
	};

	template<typename SortKey>
	SortKey small_span_key(std::mt19937_64 &random, std::uint64_t step) {
		auto const offset = static_cast<SortKey>(random() % (step % 5 == 0 ? 1u : 16u));
		if constexpr (std::same_as<SortKey, bool>) {
			return offset;
		} else {
			switch (step % 4) {
			case 0:
				return static_cast<SortKey>((std::numeric_limits<SortKey>::min)() + offset);
			case 1:
				return static_cast<SortKey>((std::numeric_limits<SortKey>::max)() - offset);
			default:
				return offset;
			}
		}
	}

	template<typename SortKey>
	void check_radix(std::vector<atl::detail::keyed_position<SortKey>> const &input) {
		auto expected = input;
		std::stable_sort(expected.begin(), expected.end(), [](auto const &left, auto const &right) { return left.key < right.key; });
		// 7 exercises partial final digits; 1 and 16 exercise the digit limits.
		auto check = [&]<int DigitWidth>() {
			auto actual = input;
			atl::detail::radix_sort<DigitWidth>(actual);
			REQUIRE(actual.size() == expected.size());
			for (std::size_t index = 0; index < actual.size(); ++index) {
				REQUIRE(actual[index].key == expected[index].key);
				REQUIRE(actual[index].position == expected[index].position);
			}
		};
		check.template operator()<7>();
		check.template operator()<1>();
		// The 65536 counters are useful coverage, but need not be cleared 1000 times.
		if (input.size() <= 1) check.template operator()<16>();
	}
}

TEMPLATE_TEST_CASE("sort fuzz: stable counting sort, projections and scratch reuse", "[utils][sort][fuzz]",
				   bool, char, signed char, unsigned char, wchar_t, char8_t, char16_t, char32_t,
				   short, unsigned short, int, unsigned, long, unsigned long, long long, unsigned long long, std::size_t) {
	using SortKey = TestType;
	using Record = SortRecord<SortKey>;
	std::vector<Record> records;
	std::vector<atl::uint32> offsets(17), order;
	fuzz::sequence([&](auto &random, auto step) {
		records.clear();
		auto const length = std::size_t(step % 12 == 0 ? 0 : step % 12 == 1 ? 1
																			: random() % 49);
		for (std::size_t index = 0; index < length; ++index) records.push_back({small_span_key<SortKey>(random, step), std::uint32_t(index)});
		auto const original = records;
		auto expected = original;
		std::stable_sort(expected.begin(), expected.end(), [](auto const &left, auto const &right) { return left.key < right.key; });
		if (step % 2 == 0)
			atl::counting_sort(std::span(records), &Record::key);
		else
			atl::counting_sort(records, [](Record const &entry) -> SortKey { return entry.key; });
		REQUIRE(records == expected);
		std::vector<atl::uint32> indices(length);
		std::iota(indices.begin(), indices.end(), 0u);
		atl::counting_sort(indices, [&](atl::uint32 index) { return original[index].key; });
		for (std::size_t index = 0; index < length; ++index) REQUIRE(original[indices[index]] == expected[index]);

		// bucket_by_key is the caller-owned-buffer entry point. Refill the same buffers.
		order.assign(length, UINT32_MAX);
		std::fill(offsets.begin(), offsets.end(), UINT32_MAX);
		std::vector<atl::uint128> buckets(length);
		for (auto &bucket : buckets) bucket = random() % 16;
		atl::detail::bucket_by_key(16, [&](std::size_t index) { return buckets[index]; }, offsets, order);
		std::vector<atl::uint32> expected_order;
		for (std::size_t bucket = 0; bucket < 16; ++bucket) {
			REQUIRE(offsets[bucket] == expected_order.size());
			for (std::size_t index = 0; index < length; ++index)
				if (buckets[index] == bucket) expected_order.push_back(std::uint32_t(index));
		}
		REQUIRE(offsets.back() == length);
		REQUIRE(order == expected_order);
		if (step % 31 == 0) atl::counting_sort_clear();
	});
	atl::counting_sort_clear();
}

TEMPLATE_TEST_CASE("sort fuzz: radix full-width unsigned keys and stable positions", "[utils][sort][fuzz]",
				   atl::uint8, atl::uint16, atl::uint32, atl::uint64, atl::uint128, std::size_t) {
	using SortKey = TestType;
	std::vector<atl::detail::keyed_position<SortKey>> records;
	fuzz::sequence([&](auto &random, auto step) {
		records.clear();
		auto const length = std::size_t(step % 12 == 0 ? 0 : step % 12 == 1 ? 1
																			: random() % 49);
		for (std::size_t index = 0; index < length; ++index) {
			SortKey key = static_cast<SortKey>(random());
			if constexpr (sizeof(SortKey) > 8) key |= SortKey(random()) << 64;
			switch (step % 6) {
			case 0:
				key = 0;
				break;
			case 1:
				key = (std::numeric_limits<SortKey>::max)();
				break;
			case 2:
				key = SortKey(SortKey(1) << unsigned(random() % (sizeof(SortKey) * 8)));
				break;
			case 3:
				key = SortKey(random() % 5);
				break;
			default:
				break;
			}
			records.push_back({key, std::uint32_t(index)});
		}
		check_radix(records);
	});
	std::vector<atl::detail::keyed_position<SortKey>> edges{{(std::numeric_limits<SortKey>::max)(), 0}, {0, 1}, {1, 2}, {0, 3}};
	check_radix(edges);
	auto expected = edges;
	std::stable_sort(expected.begin(), expected.end(), [](auto const &left, auto const &right) { return left.key < right.key; });
	atl::detail::radix_sort<16>(edges);
	for (std::size_t index = 0; index < edges.size(); ++index) {
		REQUIRE(edges[index].key == expected[index].key);
		REQUIRE(edges[index].position == expected[index].position);
	}
}

TEST_CASE("sort fuzz: identity keys, byte ranges and sparse buckets", "[utils][sort][fuzz]") {
	// The contractual span limit is 2^31, whose counters cost 8 GiB. Keep the
	// test small while checking extreme magnitudes, full byte ranges, and gaps.
	std::vector<int> values{65535, 0, 65535, 1, 32768, 0};
	auto expected = values;
	std::stable_sort(expected.begin(), expected.end());
	atl::counting_sort(values);
	REQUIRE(values == expected);
	std::vector<unsigned char> bytes;
	for (unsigned index = 256; index-- > 0;) bytes.push_back(static_cast<unsigned char>(index));
	atl::counting_sort(bytes);
	for (unsigned index = 0; index < 256; ++index) REQUIRE(bytes[index] == index);
	atl::counting_sort_clear();
}

TEST_CASE("sort fuzz: maximum legal counting span fails before a huge allocation", "[utils][sort][fuzz][allocation]") {
	std::vector<std::uint64_t> values{(std::uint64_t(1) << 31) - 1, 0};
	auto const original = values;
	atl::counting_sort_clear();
	if constexpr (sizeof(std::size_t) > 4) {
		// Permit the two-element permutation, then reject the 8 GiB count
		// allocation before asking the system for any of that storage.
		bool const failed = audit_allocations::fails_after(1, [&] { atl::counting_sort(values); });
		REQUIRE(failed);
	} else {
		// The count array cannot fit size_t even though the key span is legal.
		REQUIRE_THROWS_AS(atl::counting_sort(values), std::length_error);
	}
	REQUIRE(values == original);
	atl::counting_sort_clear();
}

TEST_CASE("sort fuzz: allocation sweeps and reuse after failure", "[utils][sort][fuzz][allocation]") {
	std::vector<SortRecord<int>> source{{9, 0}, {-7, 1}, {9, 2}, {0, 3}, {-7, 4}};
	auto expected = source;
	std::stable_sort(expected.begin(), expected.end(), [](auto const &left, auto const &right) { return left.key < right.key; });
	fuzz::allocation_sweep([&] { atl::counting_sort_clear(); return source; }, [](auto &values) { atl::counting_sort(values, &SortRecord<int>::key); }, [&](auto &values, bool failed) {
		REQUIRE(values == (failed ? source : expected));
		atl::counting_sort(values, &SortRecord<int>::key);
		REQUIRE(values == expected); });
	// counting_permutation allocates both caller-owned scratch arrays.
	fuzz::allocation_sweep([] { return atl::detail::counting_sort_scratch{}; }, [&](auto &scratch) {
		auto projection = &SortRecord<int>::key;
		atl::detail::counting_permutation(source, projection, scratch); }, [&](auto &scratch, [[maybe_unused]] bool failed) {
		auto projection = &SortRecord<int>::key;
		atl::detail::counting_permutation(source, projection, scratch);
		for (std::size_t index = 0; index < source.size(); ++index) REQUIRE(source[scratch.perm[index]] == expected[index]); });
	using RadixRecord = atl::detail::keyed_position<atl::uint128>;
	std::vector<RadixRecord> const radix_source{{atl::uint128(1) << 100, 0}, {0, 1}, {atl::uint128(-1), 2}, {0, 3}};
	fuzz::allocation_sweep([&] { return radix_source; }, [](auto &values) { atl::detail::radix_sort<7>(values); }, [&](auto &values, bool failed) {
		if (failed) {
			for (std::size_t index = 0; index < values.size(); ++index) {
				REQUIRE(values[index].key == radix_source[index].key);
				REQUIRE(values[index].position == radix_source[index].position);
			}
		}
		atl::detail::radix_sort<7>(values);
		REQUIRE(values[0].position == 1u);
		REQUIRE(values[1].position == 3u);
		REQUIRE(values[2].position == 0u);
		REQUIRE(values[3].position == 2u); });
	atl::counting_sort_clear();
}
