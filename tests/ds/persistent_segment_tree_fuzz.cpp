#include <atl/ds/persistent_segment_tree.hpp>
#include "../persistent_fuzz_support.hpp"
#include "../segment_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::persistent_fuzz;

	struct integers {
		using value_type = int;
		using operation = std::plus<int>;

		static int identity() { return 0; }

		static int value(std::uint64_t x) { return persistent_fuzz::value<int>(x); }
	};

	struct explicit_plus {
		explicit_default operator()(explicit_default a, explicit_default b) const { return explicit_default(a.value + b.value); }
	};

	struct explicit_elements {
		using value_type = explicit_default;
		using operation = explicit_plus;

		static value_type identity() { return value_type{}; }

		static value_type value(std::uint64_t x) { return persistent_fuzz::value<value_type>(x); }
	};

	template<typename A>
	void histories() {
		using S = atl::persistent_segment_tree<typename A::value_type, typename A::operation>;
		auto make = [](auto &&r) { return S(std::forward<decltype(r)>(r), A::identity()); };
		tree_history<false, A>(make);
		for (std::size_t n : {0u, 1u, 2u, 17u, 33u}) {
			S tree(n, A::identity());
			tree_check<A>(tree, std::vector<typename A::value_type>(n, A::identity()));
			tree.reserve(0);
			tree.reserve(3);
			tree_check<A>(tree, std::vector<typename A::value_type>(n, A::identity()));
		}
	}
}

TEST_CASE("persistent segment tree differential branching and noncommutative folds", "[persistent_segment_tree][fuzz]") {
	histories<integers>();
	histories<segment_fuzz::strings>();
	histories<explicit_elements>();
}

TEST_CASE("persistent segment tree allocations preserve and continue old versions", "[persistent_segment_tree][fuzz]") {
	using S = atl::persistent_segment_tree<int, std::plus<int>>;
	tree_allocations<false, integers>([](auto &&r) { return S(std::forward<decltype(r)>(r), 0); }, [](std::size_t n) { return S(n, 0); });
	using Text = atl::persistent_segment_tree<std::string, std::plus<std::string>>;
	tree_allocations<false, segment_fuzz::strings>([](auto &&r) { return Text(std::forward<decltype(r)>(r), std::string{}); }, [](std::size_t n) { return Text(n, std::string{}); });
}

TEST_CASE("persistent segment tree lockstep descent checks both version folds", "[persistent_segment_tree][fuzz]") {
	std::vector<int> a(33), b(33);
	atl::persistent_segment_tree<int, std::plus<int>> left(a, 0);
	auto right = left;
	fuzz::sequence([&](auto &random, std::uint64_t) {
		auto i = pick(random, a.size());
		a[i] = static_cast<int>(random() % 101);
		b[i] = static_cast<int>(random() % 101);
		left = left.set(i, a[i]);
		right = right.set(i, b[i]);
		auto target = pick(random, a.size());
		std::size_t lo = 0, hi = a.size();
		auto choose = fuzz::reentrant_callback([&] { return std::pair(left.fold(), right.fold()); }, [&](int x, int y) {
			auto mid = lo + (hi - lo) / 2;
			int ax = 0, by = 0;
			for (auto j = lo; j < mid; ++j) { ax += a[j]; by += b[j]; }
			REQUIRE(x == ax);
			REQUIRE(y == by);
			bool go_left = target < mid;
			if (go_left) hi = mid;
			else lo = mid;
			return go_left; });
		REQUIRE(decltype(left)::descend(left, right, choose) == target);
	},
				   100);
	atl::persistent_segment_tree<int, std::plus<int>> singleton(std::vector{7}, 0);
	REQUIRE(decltype(left)::descend(singleton, singleton, [](int, int) { FAIL("singleton descent invoked choose"); return false; }) == 0);
}

TEST_CASE("persistent segment tree fold callable may observe existing versions", "[persistent_segment_tree][fuzz]") {
	std::function<std::pair<std::size_t, int>()> observe = [] { return std::pair(std::size_t(0), 0); };
	std::function<int(int, int)> op = fuzz::reentrant_callback([&] { return observe(); }, std::plus<int>{});
	atl::persistent_segment_tree<int, decltype(op)> tree(std::vector{1, 2, 3, 4, 5}, 0, op);
	auto old = tree;
	observe = [&] { return std::pair(old.size(), old.at(2)); };
	auto next = tree.set(0, tree.at(4)).update(2, [](int x) { return x + 7; }).copy_range(old, 3, 5);
	REQUIRE(next.fold(1, 4) == 16);
	REQUIRE(old.fold() == 15);
}

TEST_CASE("persistent segment tree empty ranges and moved-from identity", "[persistent_segment_tree][fuzz]") {
	using S = atl::persistent_segment_tree<long long, segment_fuzz::minimum_op>;
	auto const identity = (std::numeric_limits<long long>::max)();
	S source(std::vector{7LL, 3LL}, identity);
	S moved(std::move(source));
	fuzz::moved_from(source, [&](S const &s) { REQUIRE(s.fold() == identity); REQUIRE(s.fold(0, 0) == identity); });
	S other(0, identity);
	REQUIRE(source.copy_range(other, 0, 0).fold() == identity);
	auto empty = std::move(source).copy_range(source, 0, 0);
	REQUIRE(empty.empty());
	REQUIRE(empty.fold() == identity);
	source = moved;
	source = std::move(*std::addressof(source));
	fuzz::moved_from(source, [&](S const &s) { REQUIRE(s.fold() == identity); });
	REQUIRE(moved.fold() == 3);
}

TEST_CASE("persistent segment tree boundary paths and reads need no node allocation", "[persistent_segment_tree][fuzz]") {
	using S = atl::persistent_segment_tree<int, std::plus<int>>;
	for (std::size_t n : {127u, 128u, 129u, 1025u}) {
		std::vector<int> expected(n, 1);
		S original(expected, 0);
		auto next = original.set(0, 3).set(n / 2, 5).set(n - 1, 7);
		auto copied = next.copy_range(original, 1, n - 1);
		REQUIRE(original.fold() == static_cast<int>(n));
		REQUIRE(next.fold() == static_cast<int>(n) + 12);
		REQUIRE(copied.fold() == static_cast<int>(n) + 8);
		auto const nodes = next.arena_size();
		int sum = 0;
		std::size_t leaf = 0;
		bool failed = audit_allocations::fails_after(0, [&] {
			for (std::size_t i = 0; i < n; ++i) sum += next.at(i);
			sum += next.fold(1, n - 1);
			leaf = S::descend(original, next, [](int, int) { return false; });
		});
		REQUIRE_FALSE(failed);
		REQUIRE(sum == static_cast<int>(2 * n) + 14);
		REQUIRE(leaf == n - 1);
		REQUIRE(next.arena_size() == nodes);
	}
}
