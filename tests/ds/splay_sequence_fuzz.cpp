#include <atl/ds/splay_sequence.hpp>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
#include <ranges>
#include <string>
#include <vector>
#include "../sequence_fuzz_support.hpp"

namespace {
	template<typename Layout>
	void run_layout() {
		using namespace atl_test::sequence_fuzz;
		SECTION("plain integers") { mutable_run<atl::splay_sequence<int, void, void, void, void, false, Layout>, plain<int>>(); }
		SECTION("plain allocating strings") { mutable_run<atl::reversible_splay_sequence<std::string, void, void, void, void, Layout>, plain<std::string>>(); }
		SECTION("integer sum") { mutable_run<atl::reversible_splay_sequence<int, sum::operation, void, void, void, Layout>, sum>(); }
		SECTION("integer minimum") { mutable_run<atl::splay_sequence<int, minimum_op, void, void, void, false, Layout>, minimum>(); }
		SECTION("integer maximum") { mutable_run<atl::reversible_splay_sequence<int, maximum_op, void, void, void, Layout>, maximum>(); }
		SECTION("ordered string folds") { mutable_run<atl::reversible_splay_sequence<std::string, string_fold::operation, void, void, void, Layout>, string_fold>(); }
		SECTION("aliased integer assignment tags") { mutable_run<atl::reversible_splay_sequence<int, minimum_op, int, assign_int, assign_int, Layout>, assigned_minimum>(); }
		SECTION("aliased string assignment tags") { mutable_run<atl::reversible_splay_sequence<std::string, string_fold::operation, std::string, assign_string, compose_string, Layout>, assigned_string>(); }
		SECTION("affine sum minimum maximum") { mutable_run<atl::reversible_splay_sequence<statistics, statistics_op, affine, affine_mapping, affine_composition, Layout>, affine_statistics>(); }
	}

	template<typename Layout>
	void allocate_layout() {
		using namespace atl_test::sequence_fuzz;
		SECTION("plain integers") { mutable_allocations<atl::splay_sequence<int, void, void, void, void, false, Layout>, plain<int>>(); }
		SECTION("plain strings") { mutable_allocations<atl::reversible_splay_sequence<std::string, void, void, void, void, Layout>, plain<std::string>>(); }
		SECTION("integer folds") { mutable_allocations<atl::reversible_splay_sequence<int, sum::operation, void, void, void, Layout>, sum>(); }
		SECTION("allocating folds") { mutable_allocations<atl::reversible_splay_sequence<std::string, string_fold::operation, void, void, void, Layout>, string_fold>(); }
		SECTION("allocating tags") { mutable_allocations<atl::reversible_splay_sequence<std::string, string_fold::operation, std::string, assign_string, compose_string, Layout>, assigned_string>(); }
		SECTION("affine tags") { mutable_allocations<atl::reversible_splay_sequence<statistics, statistics_op, affine, affine_mapping, affine_composition, Layout>, affine_statistics>(); }
	}
}

TEST_CASE("splay_sequence: replayable public API differential fuzz", "[splay_sequence][fuzz]") {
	SECTION("interleaved layout") { run_layout<atl::splay_layout_interleaved>(); }
	SECTION("split layout") { run_layout<atl::splay_layout_split>(); }
}

TEST_CASE("splay_sequence: allocation failure sweeps", "[splay_sequence][allocations]") {
	SECTION("interleaved layout") { allocate_layout<atl::splay_layout_interleaved>(); }
	SECTION("split layout") { allocate_layout<atl::splay_layout_split>(); }
}

TEST_CASE("splay_sequence: reentrant mapping and traversal callbacks", "[splay_sequence][callbacks]") {
	using namespace atl_test::sequence_fuzz;
	SECTION("interleaved layout") { algebra_callbacks<atl::reversible_splay_sequence<statistics, observing_operation<affine_statistics>, affine, observing_mapping<affine_statistics>, affine_composition>, affine_statistics>(); }
	SECTION("split layout") { algebra_callbacks<atl::reversible_splay_sequence<statistics, observing_operation<affine_statistics>, affine, observing_mapping<affine_statistics>, affine_composition, atl::splay_layout_split>, affine_statistics>(); }
}

// MSVC cannot use the friend-injected private-member accessor these storage fixtures rely on.
#if !defined(_MSC_VER)
namespace atl_test::sequence_fuzz {
	struct interleaved_pool_tag {
		using sequence_type = atl::splay_sequence<int>;
		friend auto pool_of(interleaved_pool_tag, sequence_type const &);
	};

	struct split_pool_tag {
		using sequence_type = atl::splay_sequence<int, void, void, void, void, false, atl::splay_layout_split>;
		friend auto pool_of(split_pool_tag, sequence_type const &);
	};
	template struct pool_access<interleaved_pool_tag, &interleaved_pool_tag::sequence_type::pool_>;
	template struct pool_access<split_pool_tag, &split_pool_tag::sequence_type::pool_>;
}

TEST_CASE("splay_sequence: exactly full node pool allocation failures", "[splay_sequence][allocations]") {
	using namespace atl_test::sequence_fuzz;
	SECTION("interleaved") {
		full_pool_allocations<interleaved_pool_tag::sequence_type>([](auto const &values) { return pool_of(interleaved_pool_tag{}, values); });
	}
	SECTION("split links grow before payload failure") {
		full_pool_allocations<split_pool_tag::sequence_type>([](auto const &values) { return pool_of(split_pool_tag{}, values); });
	}
}
#endif
