#include "../audit_allocation_failure.hpp"
#include <atl/strings/string_hash.hpp>
#include <atl/strings/suffix_automaton.hpp>
#include <atl/strings/suffix_tree.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <utility>

TEST_CASE("strings audit: hash copy assignment preserves both tables on allocation failure", "[strings][audit]") {
	atl::string_hash const source(std::string_view("aaaaaaaaaaaaaaaa"), 3);
	for (std::ptrdiff_t failure = 0; failure < 2; ++failure) {
		atl::string_hash destination(std::string_view("aa"), 2);
		auto const old_hash = destination.full_hash();
		REQUIRE(audit_allocations::fails_after(failure, [&] { destination = source; }));
		REQUIRE(destination.size() == 2);
		REQUIRE(destination.base() == 2);
		REQUIRE(destination.full_hash() == old_hash);
		REQUIRE(destination.substring_hash(0, 1) == destination.substring_hash(1, 2));
		destination.push_back('a');
		REQUIRE(destination.full_hash() == atl::hash_of(std::string_view("aaa"), 2));
	}
	atl::string_hash destination(2);
	destination = source;
	REQUIRE(destination.full_hash() == source.full_hash());
	REQUIRE(destination.base() == source.base());
}

TEST_CASE("strings audit: hash moves allocate nothing and leave reusable empty sources", "[strings][audit]") {
	STATIC_REQUIRE(std::is_nothrow_move_constructible_v<atl::string_hash>);
	STATIC_REQUIRE(std::is_nothrow_move_assignable_v<atl::string_hash>);
	atl::string_hash source(std::string_view("aaa"), 3);
	REQUIRE(!audit_allocations::fails_after(0, [&] {
		atl::string_hash moved(std::move(source));
		REQUIRE(moved.size() == 3);
	}));
	REQUIRE(source.size() == 0);
	REQUIRE(source.full_hash() == 0);
	REQUIRE(source.equal(0, 0, 0, 0));
	REQUIRE(source.lcp(0, 0) == 0);
	source.push_back('a');
	REQUIRE(source.full_hash() == atl::hash_of(std::string_view("a"), 3));
	atl::string_hash target(2);
	REQUIRE(!audit_allocations::fails_after(0, [&] { target = std::move(source); }));
	REQUIRE(target.size() == 1);
	REQUIRE(source.size() == 0);
	source.reserve(5);
	source.push_back('b');
	REQUIRE(source.full_hash() == atl::hash_of(std::string_view("b"), 3));
	auto *same = &target;
	target = std::move(*same);
	REQUIRE(target.size() == 0);
	REQUIRE(target.full_hash() == 0);
	target.push_back('c');
	REQUIRE(target.full_hash() == atl::hash_of(std::string_view("c"), 3));
}

TEST_CASE("strings audit: suffix copy assignment survives every allocation failure", "[strings][audit]") {
	atl::suffix_automaton<3> automaton_source;
	automaton_source.insert(std::array{1, 2, 1});
	automaton_source.extend(2);
	atl::suffix_tree<3> tree_source;
	tree_source.insert(std::array{1, 2, 1});
	tree_source.extend(2);
	for (bool const use_tree : {false, true}) {
		bool copied = false;
		for (std::ptrdiff_t failure = 0; failure < 32 && !copied; ++failure) {
			if (use_tree) {
				atl::suffix_tree<3> target;
				target.insert(std::array{0});
				bool const failed = audit_allocations::fails_after(failure, [&] { target = tree_source; });
				if (failed) {
					REQUIRE(target.word_count() == 1);
					REQUIRE(target.size() == 1);
					REQUIRE(target.walk(0, 0).has_value());
					target.insert(std::array{0, 0});
					REQUIRE(target.word_count() == 2);
				} else {
					copied = true;
					REQUIRE(target.size() == 4);
					REQUIRE(target.finish_word() == 1);
				}
			} else {
				atl::suffix_automaton<3> target;
				target.insert(std::array{0});
				bool const failed = audit_allocations::fails_after(failure, [&] { target = automaton_source; });
				if (failed) {
					REQUIRE(target.state_count() == 2);
					REQUIRE(target.contains(std::array{0}));
					REQUIRE(!target.contains(std::array{1}));
					target.extend(0);
					target.finish_word();
					REQUIRE(target.terminals().size() == 2);
				} else {
					copied = true;
					REQUIRE(target.state_count() == automaton_source.state_count());
					REQUIRE(target.length(target.last()) == 1);
				}
			}
		}
		REQUIRE(copied);
	}
}
