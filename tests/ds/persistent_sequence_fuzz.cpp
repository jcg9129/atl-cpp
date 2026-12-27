#include <atl/ds/persistent_sequence.hpp>
#include <catch2/catch.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include "../sequence_fuzz_support.hpp"

TEST_CASE("persistent_sequence: branching versions differential fuzz", "[persistent_sequence][fuzz]") {
	using namespace atl_test::sequence_fuzz;
	SECTION("plain integers") { persistent_run<atl::persistent_sequence<int>, plain<int>>(); }
	SECTION("plain allocating strings") { persistent_run<atl::persistent_sequence<std::string>, plain<std::string>>(); }
	SECTION("integer sum") { persistent_run<atl::persistent_sequence<int, sum::operation>, sum>(); }
	SECTION("integer minimum") { persistent_run<atl::persistent_sequence<int, minimum_op>, minimum>(); }
	SECTION("integer maximum") { persistent_run<atl::persistent_sequence<int, maximum_op>, maximum>(); }
	SECTION("ordered string folds") { persistent_run<atl::persistent_sequence<std::string, string_fold::operation>, string_fold>(); }
	SECTION("aliased integer assignment tags") { persistent_run<atl::persistent_sequence<int, minimum_op, int, assign_int, assign_int>, assigned_minimum>(); }
	SECTION("aliased string assignment tags") { persistent_run<atl::persistent_sequence<std::string, string_fold::operation, std::string, assign_string, compose_string>, assigned_string>(); }
	SECTION("affine sum minimum maximum") { persistent_run<atl::persistent_sequence<statistics, statistics_op, affine, affine_mapping, affine_composition>, affine_statistics>(); }
}

TEST_CASE("persistent_sequence: allocation failure sweeps", "[persistent_sequence][allocations]") {
	using namespace atl_test::sequence_fuzz;
	SECTION("plain integers") { persistent_allocations<atl::persistent_sequence<int>, plain<int>>(); }
	SECTION("plain strings") { persistent_allocations<atl::persistent_sequence<std::string>, plain<std::string>>(); }
	SECTION("integer folds") { persistent_allocations<atl::persistent_sequence<int, sum::operation>, sum>(); }
	SECTION("allocating folds") { persistent_allocations<atl::persistent_sequence<std::string, string_fold::operation>, string_fold>(); }
	SECTION("allocating tags") { persistent_allocations<atl::persistent_sequence<std::string, string_fold::operation, std::string, assign_string, compose_string>, assigned_string>(); }
	SECTION("affine tags") { persistent_allocations<atl::persistent_sequence<statistics, statistics_op, affine, affine_mapping, affine_composition>, affine_statistics>(); }
}

TEST_CASE("persistent_sequence: reentrant algebra and traversal callbacks", "[persistent_sequence][callbacks]") {
	using namespace atl_test::sequence_fuzz;
	SECTION("ordered folds") { algebra_callbacks<atl::persistent_sequence<std::string, observing_operation<string_fold>>, string_fold>(); }
	SECTION("pending mappings") { algebra_callbacks<atl::persistent_sequence<statistics, observing_operation<affine_statistics>, affine, observing_mapping<affine_statistics>, affine_composition>, affine_statistics>(); }
}

TEST_CASE("persistent_sequence: saturated end splits retain exact folds", "[persistent_sequence][saturation]") {
	using S = atl::persistent_sequence<int, std::bit_xor<int>>;
	S values(std::vector<int>{1}, 0, std::bit_xor<int>{});
	for (unsigned doubling = 0; doubling < 32; ++doubling) values = values.concat(values);
	auto const saturated_size = static_cast<std::size_t>(UINT32_C(4294967295));
	REQUIRE(values.size() == saturated_size);
	REQUIRE(values.fold() == 0);
	for (bool consumes : {false, true}) {
		for (bool removes_first : {false, true}) {
			S source(values);
			auto parts = [&] {
				if (removes_first) return consumes ? std::move(source).split_first() : source.split_first();
				return consumes ? std::move(source).split_last() : source.split_last();
			}();
			auto const &single = removes_first ? parts.first : parts.second;
			auto const &rest = removes_first ? parts.second : parts.first;
			REQUIRE(single.size() == std::size_t(1));
			REQUIRE(single.fold() == 1);
			REQUIRE(single.at(0) == 1);
			REQUIRE(rest.size() == saturated_size);
			REQUIRE(rest.fold() == 1);
			// Positional reads forbid saturated sizes; remove one more end first.
			auto smaller_parts = removes_first ? rest.split_first() : rest.split_last();
			auto const &smaller = removes_first ? smaller_parts.second : smaller_parts.first;
			REQUIRE(smaller.size() == saturated_size - 1);
			REQUIRE(smaller.fold() == 0);
			REQUIRE(smaller.at(0) == 1);
			REQUIRE(smaller.at(smaller.size() - 1) == 1);
			REQUIRE(smaller.fold(0, 3) == 1);
			REQUIRE(smaller.fold(smaller.size() - 3, smaller.size()) == 1);
			REQUIRE(values.size() == saturated_size);
			REQUIRE(values.fold() == 0);
			if (!consumes) {
				REQUIRE(source.size() == saturated_size);
				REQUIRE(source.fold() == 0);
			}
		}
	}
}

TEST_CASE("persistent_sequence: empty cross arena concatenation selects the owning arena", "[persistent_sequence][concat]") {
	using namespace atl_test::sequence_fuzz;
	using S = atl::persistent_sequence<int, sum::operation>;
	auto left_full = make<S, sum>({2, 3, 5});
	auto right_full = make<S, sum>({7, 11});
	auto left_empty = left_full.erase(0, left_full.size());
	auto right_empty = right_full.erase(0, right_full.size());
	for (bool consumes : {false, true}) {
		for (bool has_left : {false, true}) {
			for (bool has_right : {false, true}) {
				if (has_left && has_right) continue;
				S receiver = has_left ? left_full : left_empty;
				S const &other = has_right ? right_full : right_empty;
				auto result = consumes ? std::move(receiver).concat(other) : receiver.concat(other);
				auto const expected = has_left ? std::vector<int>{2, 3, 5} : has_right ? std::vector<int>{7, 11}
																					   : std::vector<int>{};
				check<S, sum>(result, expected);
				check<S, sum>(other, has_right ? std::vector<int>{7, 11} : std::vector<int>{});
				if (!consumes) check<S, sum>(receiver, has_left ? std::vector<int>{2, 3, 5} : std::vector<int>{});
				// Appending to the result reveals which arena it retained, even for two empties.
				auto const left_nodes = left_full.arena_size();
				auto const right_nodes = right_full.arena_size();
				auto appended = result.push_back(13);
				REQUIRE(appended.arena_size() == result.arena_size());
				if (has_right) {
					REQUIRE(right_full.arena_size() > right_nodes);
					REQUIRE(left_full.arena_size() == left_nodes);
				} else {
					REQUIRE(left_full.arena_size() > left_nodes);
					REQUIRE(right_full.arena_size() == right_nodes);
				}
				auto appended_model = expected;
				appended_model.push_back(13);
				check<S, sum>(appended, appended_model);
			}
		}
	}
}
