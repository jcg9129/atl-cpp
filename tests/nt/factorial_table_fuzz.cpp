#include <atl/nt/batch_inverse.hpp>
#include <atl/nt/batch_inverse_core.hpp>
#include <atl/nt/factorial_table.hpp>
#include <atl/nt/factorial_table_core.hpp>
#include <atl/nt/mod_int.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <forward_list>
#include <limits>
#include <ranges>
#include <span>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"
#include "../nt_fuzz_support.hpp"
#include "audit_ranges.hpp"
#include "input_only.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	/** @brief Plain modular products and addition-only Pascal rows, with no table recurrence. */
	template<typename TableField>
	void check_table(atl::factorial_table<TableField> const &table) {
		std::uint64_t const prime = TableField::mod();
		auto const maximum = table.maximum_index();
		std::vector<std::uint64_t> row(maximum + 2, 0);
		row[0] = 1;
		std::uint64_t product = 1;
		for (std::size_t index = 0; index <= maximum; ++index) {
			if (index != 0) product = nf::multiply(product, index, prime);
			REQUIRE(table.factorial(index).value() == product);
			REQUIRE(table.inverse_factorial(index).value() == nf::power(product, prime - 2, prime));
			if (index != 0) REQUIRE(table.inverse_integer(index).value() == nf::power(index, prime - 2, prime));
			for (std::size_t column = 0; column <= index; ++column) REQUIRE(table.binomial(index, column).value() == row[column]);
			REQUIRE(table.binomial(index, index + 1).value() == 0u);
			// The API takes size_t: a converted negative k is greater than n and yields zero.
			REQUIRE(table.binomial(index, std::size_t(-1)).value() == 0u);
			for (std::size_t column = index + 1; column > 0; --column) row[column] = nf::add(row[column], row[column - 1], prime);
		}
	}

	template<typename BatchField>
	std::vector<BatchField> individual_inverses(std::vector<BatchField> const &values) {
		std::vector<BatchField> result;
		for (auto const &value : values) result.emplace_back(nf::power(value.value(), BatchField::mod() - 2, BatchField::mod()));
		return result;
	}

	template<typename BatchField>
	void sweep_batch_ranges(std::vector<BatchField> const &values) {
		auto const expected = individual_inverses(values);
		std::span<BatchField const> const span(values);
		std::forward_list<BatchField> const linked(values.begin(), values.end());
		atl_test::input_only<BatchField> const single_pass(values);
		auto const view = values | std::views::transform([](BatchField value) { return value; });
		nf::sweep_vector([&] { return atl::batch_inverse(values); }, expected);
		nf::sweep_vector([&] { return atl::batch_inverse(span); }, expected);
		nf::sweep_vector([&] { return atl::batch_inverse(linked); }, expected);
		nf::sweep_vector([&] { return atl::batch_inverse(single_pass); }, expected);
		nf::sweep_vector([&] { return atl::batch_inverse(view); }, expected);
	}
}

TEMPLATE_TEST_CASE("factorial table fuzz: random extension histories against products and Pascal", "[nt][fuzz][factorial_table]",
				   atl::mod_int32<2>, atl::mod_int32<17>, atl::mod_int32<257>, atl::mod_int32<998244353>,
				   atl::mod_int64<18446744073709551557ull>) {
	using TableField = TestType;
	ff::sequence([](auto &random, auto step) {
		auto const limit = std::size_t((std::min)(std::uint64_t(24), std::uint64_t(TableField::mod() - 1)));
		auto maximum = std::size_t(step % 8 == 0 ? 0u : random() % (limit + 1));
		atl::factorial_table<TableField> table(maximum);
		for (unsigned extension = 0; extension < 4; ++extension) {
			auto const saved = table.factorial(maximum);
			auto const target = std::size_t(random() % (limit + 1));
			table.extend(target);
			REQUIRE(table.factorial(maximum) == saved);
			maximum = (std::max)(maximum, target);
			REQUIRE(table.maximum_index() == maximum);
		}
		check_table(table);
		atl::factorial_table<TableField> const fresh(maximum);
		for (std::size_t index = 0; index <= maximum; ++index) {
			REQUIRE(table.factorial(index) == fresh.factorial(index));
			REQUIRE(table.inverse_factorial(index) == fresh.inverse_factorial(index));
			if (index != 0) REQUIRE(table.inverse_integer(index) == fresh.inverse_integer(index));
		}
	});
}

TEMPLATE_TEST_CASE("factorial table fuzz: batch inverses preserve order across const range types", "[nt][fuzz][batch_inverse]",
				   atl::mod_int32<2>, atl::mod_int32<17>, atl::mod_int32<998244353>,
				   atl::mod_int64<4294967311ull>, atl::mod_int64<18446744073709551557ull>) {
	using BatchField = TestType;
	ff::sequence([](auto &random, auto step) {
		std::uint64_t const prime = BatchField::mod();
		auto const length = std::size_t(step % 8 == 0 ? (step / 8) % 2 : random() % 24);
		std::vector<BatchField> values;
		for (std::size_t index = 0; index < length; ++index) {
			auto input = 1 + random() % (prime - 1);
			if (step % 4 == 0) input = 1;
			if (step % 4 == 1) input = prime - 1;
			values.emplace_back(input);
		}
		auto const before = values;
		auto const expected = individual_inverses(values);
		std::span<BatchField const> const span(values);
		std::forward_list<BatchField> const linked(values.begin(), values.end());
		atl_test::input_only<BatchField> const single_pass(values);
		auto const view = values | std::views::transform([](BatchField value) { return value; });
		auto const vector_result = atl::batch_inverse(values);
		auto const span_result = atl::batch_inverse(span);
		auto const linked_result = atl::batch_inverse(linked);
		auto const input_result = atl::batch_inverse(single_pass);
		auto const view_result = atl::batch_inverse(view);
		REQUIRE(vector_result == expected);
		REQUIRE(span_result == expected);
		REQUIRE(linked_result == expected);
		REQUIRE(input_result == expected);
		REQUIRE(view_result == expected);
		REQUIRE(values == before);
		for (std::size_t index = 0; index < values.size(); ++index) REQUIRE(nf::multiply(values[index].value(), vector_result[index].value(), prime) == 1u);
	});
}

TEST_CASE("factorial table fuzz: construction, extension and copy allocation failures", "[nt][fuzz][factorial_table][allocation]") {
	using AllocationField = atl::mod_int32<257>;
	using AllocationTable = atl::factorial_table<AllocationField>;
	AllocationTable const source(47);
	for (unsigned mode = 0; mode < 4; ++mode) {
		auto const perform = [&](auto &state) {
			if (mode == 0) {
				AllocationTable next(47);
				state.swap(next);
			} else if (mode == 1)
				state.extend(47);
			else if (mode == 2) {
				AllocationTable next(source);
				state.swap(next);
			} else
				state = source;
		};
		ff::allocation_sweep([] { return AllocationTable(3); }, perform, [&](auto &state, bool failed) {
			REQUIRE(state.maximum_index() == (failed ? 3u : 47u));
			check_table(state);
			check_table(source);
			perform(state);
			REQUIRE(state.maximum_index() == 47u);
			check_table(state); });
	}
	// Moves allocate the source's replacement entry-zero storage before transferring anything.
	for (bool assignment : {false, true}) {
		struct move_state {
			AllocationTable donor{47};
			AllocationTable receiver{3};
		};

		auto const perform = [&](auto &state) {
			if (assignment)
				state.receiver = std::move(state.donor);
			else {
				AllocationTable next(std::move(state.donor));
				state.receiver.swap(next);
			}
		};
		ff::allocation_sweep([] { return move_state{}; }, perform, [&](auto &state, bool failed) {
			REQUIRE(state.donor.maximum_index() == (failed ? 47u : 0u));
			REQUIRE(state.receiver.maximum_index() == (failed ? 3u : 47u));
			check_table(state.donor);
			check_table(state.receiver);
			state.donor.extend(47);
			perform(state);
			check_table(state.receiver);
			REQUIRE(state.donor.factorial(0).value() == 1u);
			state.donor.extend(7);
			check_table(state.donor); });
	}
}

TEST_CASE("factorial table fuzz: batch allocation failures, empty inputs and zero preconditions", "[nt][fuzz][batch_inverse][allocation]") {
	using AllocationField = atl::mod_int32<17>;
	sweep_batch_ranges(std::vector<AllocationField>{});
	sweep_batch_ranges(std::vector<AllocationField>{1, 16, 3, 3, 5, 9, 2, 4, 8});
	using WideAllocationField = atl::mod_int64<18446744073709551557ull>;
	sweep_batch_ranges(std::vector<WideAllocationField>{1, -1, 2, -2, 123456789});
	audit_ranges::split_range<AllocationField> const split{AllocationField(3)};
	auto const actual = atl::batch_inverse(split);
	REQUIRE(actual == std::vector<AllocationField>{AllocationField(6)});
	for (std::size_t zero_index = 0; zero_index < 4; ++zero_index) {
		std::vector<AllocationField> values(4, AllocationField(1));
		values[zero_index] = 0;
		CHECK(atl_test::aborts([&] { (void)atl::batch_inverse(values); }));
		CHECK(atl_test::aborts([&] { (void)atl::batch_inverse(atl_test::input_only<AllocationField>(values)); }));
	}
}
