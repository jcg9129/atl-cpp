#include "../aggregate_fuzz_support.hpp"

using namespace atl_test::aggregate_fuzz;

namespace {
	struct modular_add {
		int modulus = 17;

		int operator()(int a, int b) const { return (a + b) % modulus; }
	};

	template<template<typename, typename> typename Container>
	void algebras() {
		run<Container>(0, modular_add{17}, modular_add{7}, [](std::uint64_t x) { return static_cast<int>(x % 7); });
		run<Container>(std::string{}, std::plus<std::string>{}, std::plus<std::string>{},
					   [](std::uint64_t x) { return std::string(48, static_cast<char>('a' + x % 26)); });
		auto narrow = []<typename T>() {
			// XOR stays in range for every intermediate fold, even at int8 width.
			run<Container>(T(0), std::bit_xor<>{}, std::bit_xor<>{}, [](std::uint64_t x) { return static_cast<T>(x % 64); });
		};
		narrow.template operator()<std::int8_t>();
		narrow.template operator()<std::int16_t>();
		narrow.template operator()<std::int32_t>();
		narrow.template operator()<std::int64_t>();
		narrow.template operator()<unsigned>();
	}

	template<template<typename, typename> typename Container>
	void copies() {
		copy_allocations<Container>(0, std::plus<>{}, std::deque<int>{1, 2, 3, 4});
		copy_allocations<Container>(std::string{}, std::plus<std::string>{},
									std::deque<std::string>{std::string(48, 'a'), std::string(48, 'b'), std::string(48, 'c')});
		copy_allocations<Container>(0, atl_test::range_fuzz::modular_add{{17}}, std::deque<int>{1, 2, 3});
	}

	template<template<typename, typename> typename Container>
	void callbacks() {
		std::function<void()> observe;
		using Op = atl_test::range_fuzz::observed_add;
		Container<int, Op> values(0, Op{&observe});
		values.push_back(1);
		values.push_back(2);
		bool inside = false;
		observe = atl_test::range_fuzz::observer(inside, [&] {
			REQUIRE(values.size() == 2);
			REQUIRE(values.front() == 1);
			REQUIRE(values.back() == 2);
			REQUIRE(values.fold() == 3);
		});
		REQUIRE(values.fold() == 3);
	}
}

TEST_CASE("aggregate_queue: replayable differential fuzz", "[aggregate_queue][fuzz]") { algebras<atl::aggregate_queue>(); }

TEST_CASE("aggregate_deque: replayable differential fuzz", "[aggregate_deque][fuzz]") { algebras<atl::aggregate_deque>(); }

TEST_CASE("aggregate containers: public allocation sweeps", "[aggregate_queue][aggregate_deque][allocations]") {
	allocations<atl::aggregate_queue>();
	allocations<atl::aggregate_deque>();
	growth_allocations<atl::aggregate_queue>();
	growth_allocations<atl::aggregate_deque>();
	copies<atl::aggregate_queue>();
	copies<atl::aggregate_deque>();
}

TEST_CASE("aggregate containers: read-only fold reentrancy", "[aggregate_queue][aggregate_deque][callbacks]") {
	callbacks<atl::aggregate_queue>();
	callbacks<atl::aggregate_deque>();
}
