#include <atl/ds/persistent_lazy_segment_tree.hpp>
#include "../persistent_fuzz_support.hpp"
#include "../segment_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::persistent_fuzz;

	struct explicit_min {
		explicit_default operator()(explicit_default a, explicit_default b) const { return explicit_default((std::min)(a.value, b.value)); }
	};

	struct explicit_add {
		explicit_default operator()(int f, explicit_default x) const {
			return x.value == (std::numeric_limits<int>::max)() ? x : explicit_default(x.value + f);
		}
	};

	struct explicit_elements {
		using value_type = explicit_default;
		using tag_type = int;
		using operation = explicit_min;
		using mapping = explicit_add;
		using composition = std::plus<int>;

		static value_type identity() { return value_type((std::numeric_limits<int>::max)()); }

		static int tag_identity() { return 0; }

		static value_type value(std::uint64_t x) { return persistent_fuzz::value<value_type>(x); }

		static int tag(std::mt19937_64 &random) { return static_cast<int>(random() % 11) - 5; }
	};

	struct int_min {
		int operator()(int a, int b) const { return (std::min)(a, b); }
	};

	struct int_add {
		int operator()(int f, int x) const { return x == (std::numeric_limits<int>::max)() ? x : x + f; }
	};

	struct integers {
		using value_type = int;
		using tag_type = int;
		using operation = int_min;
		using mapping = int_add;
		using composition = std::plus<int>;

		static int identity() { return (std::numeric_limits<int>::max)(); }

		static int tag_identity() { return 0; }

		static int value(std::uint64_t x) { return persistent_fuzz::value<int>(x); }

		static int tag(std::mt19937_64 &random) { return static_cast<int>(random() % 11) - 5; }
	};

	template<typename A, bool Commutative = false>
	using tree = atl::persistent_lazy_segment_tree<typename A::value_type, typename A::tag_type, typename A::operation, typename A::mapping, typename A::composition,
												   std::conditional_t<Commutative, atl::commutative_tags_t, void>>;

	template<typename A, bool Commutative = false>
	void histories() {
		using S = tree<A, Commutative>;
		auto make = [](auto &&r) {
			if constexpr (Commutative)
				return S(atl::commutative_tags, std::forward<decltype(r)>(r), A::identity(), A::tag_identity());
			else
				return S(std::forward<decltype(r)>(r), A::identity(), A::tag_identity());
		};
		tree_history<true, A>(make);
		for (std::size_t n : {0u, 1u, 2u, 17u, 33u}) {
			S filled(n, A::identity(), A::tag_identity());
			tree_check<A>(filled, std::vector<typename A::value_type>(n, A::identity()));
			filled.reserve(0);
			filled.reserve(3);
			if constexpr (Commutative) {
				S tagged(atl::commutative_tags, n, A::identity(), A::tag_identity());
				tree_check<A>(tagged, std::vector<typename A::value_type>(n, A::identity()));
			}
		}
	}

	template<typename A, bool Commutative = false>
	void allocations() {
		using S = tree<A, Commutative>;
		tree_allocations<true, A>([](auto &&r) {
			if constexpr (Commutative) return S(atl::commutative_tags, std::forward<decltype(r)>(r), A::identity(), A::tag_identity());
			else return S(std::forward<decltype(r)>(r), A::identity(), A::tag_identity()); }, [](std::size_t n) {
			if constexpr (Commutative) return S(atl::commutative_tags, n, A::identity(), A::tag_identity());
			else return S(n, A::identity(), A::tag_identity()); });
	}
}

TEST_CASE("persistent lazy tree affine and noncommutative branching histories", "[persistent_lazy_segment_tree][fuzz]") {
	histories<segment_fuzz::affine_statistics>();
	histories<segment_fuzz::strings>();
	histories<integers>();
	histories<explicit_elements>();
}

TEST_CASE("persistent lazy tree permanent commuting tags keep old versions", "[persistent_lazy_segment_tree][fuzz]") {
	histories<segment_fuzz::add_statistics, true>();
	histories<integers, true>();
	histories<explicit_elements, true>();
}

TEST_CASE("persistent lazy tree allocation failures continue existing histories", "[persistent_lazy_segment_tree][fuzz]") {
	allocations<segment_fuzz::affine_statistics>();
	allocations<segment_fuzz::add_statistics, true>();
}

TEST_CASE("persistent lazy tree string allocation failures continue existing histories", "[persistent_lazy_segment_tree][fuzz]") {
	allocations<segment_fuzz::strings>();
}

TEST_CASE("persistent lazy tree algebra callables read existing versions", "[persistent_lazy_segment_tree][fuzz]") {
	using namespace segment_fuzz;
	std::function<statistics()> observe = [] { return statistics{}; };
	auto snapshot = [&] { return observe(); };
	std::function<statistics(statistics const &, statistics const &)> op = fuzz::reentrant_callback(snapshot, statistics_op{});
	std::function<statistics(affine, statistics const &)> map = fuzz::reentrant_callback(snapshot, affine_map{});
	std::function<affine(affine, affine)> compose = fuzz::reentrant_callback(snapshot, affine_compose{});
	atl::persistent_lazy_segment_tree<statistics, affine, decltype(op), decltype(map), decltype(compose)> tree(std::vector{scalar(1), scalar(2), scalar(3), scalar(4)}, statistics{}, affine{}, op, map, compose);
	auto old = tree.apply(0, 4, {2, 3});
	observe = [&] { return old.fold(); };
	auto next = old.apply(1, 3, {-1, 5}).set(0, old.at(3)).copy_range(tree, 2, 4);
	REQUIRE(next.at(0) == scalar(11));
	REQUIRE(next.fold(1, 4).sum == 5);
	REQUIRE(next.fold(1, 4).width == 3);
	REQUIRE(next.fold().sum == 16);
	REQUIRE(next.fold().width == 4);
	REQUIRE(old.fold().sum == 32);
}

TEST_CASE("persistent lazy tree empty ranges and moved-from identity", "[persistent_lazy_segment_tree][fuzz]") {
	using S = tree<integers>;
	auto const identity = integers::identity();
	S source(std::vector{7, 3}, identity, 0);
	S moved(std::move(source));
	fuzz::moved_from(source, [&](S const &s) { REQUIRE(s.fold() == identity); REQUIRE(s.fold(0, 0) == identity); });
	S other(0, identity, 0);
	REQUIRE(source.apply(0, 0, 3).fold() == identity);
	REQUIRE(source.copy_range(other, 0, 0).fold() == identity);
	auto empty = std::move(source).apply(0, 0, 2);
	REQUIRE(empty.empty());
	REQUIRE(empty.fold() == identity);
	source = moved;
	empty = std::move(source).copy_range(other, 0, 0);
	REQUIRE(empty.fold() == 3);
	source = moved;
	source = std::move(*std::addressof(source));
	fuzz::moved_from(source, [&](S const &s) { REQUIRE(s.fold() == identity); });
	REQUIRE(moved.fold() == 3);
}

TEST_CASE("persistent lazy tree nested affine tags and cross-version pastes", "[persistent_lazy_segment_tree][fuzz]") {
	using A = segment_fuzz::affine_statistics;
	using S = tree<A>;
	std::vector<A::value_type> expected;
	for (std::size_t i = 0; i < 17; ++i) expected.push_back(A::value(i));
	S original(expected, A::identity(), A::tag_identity());
	auto left = original, right = original;
	auto right_model = expected;
	auto apply = [](S &s, auto &model, std::size_t l, std::size_t r, segment_fuzz::affine f) {
		s = std::move(s).apply(l, r, f);
		for (auto i = l; i < r; ++i) model[i] = A::mapping{}(f, model[i]);
	};
	apply(left, expected, 0, 17, {2, 3});
	apply(left, expected, 1, 16, {-1, 5});
	apply(left, expected, 3, 11, {0, 7});
	apply(right, right_model, 0, 17, {-1, -4});
	apply(right, right_model, 2, 15, {3, 1});
	auto saved = left;
	auto saved_model = expected;
	left = std::move(left).copy_range(right, 4, 13);
	for (std::size_t i = 4; i < 13; ++i) expected[i] = right_model[i];
	left = std::move(left).update(7, [](auto const &x) { return A::mapping{}({-2, 9}, x); });
	expected[7] = A::mapping{}({-2, 9}, expected[7]);
	left = left.set(16, left.at(0));
	expected[16] = expected[0];
	tree_check<A>(left, expected);
	tree_check<A>(saved, saved_model);
	tree_check<A>(right, right_model);
	std::vector<A::value_type> initial;
	for (std::size_t i = 0; i < 17; ++i) initial.push_back(A::value(i));
	tree_check<A>(original, initial);

	auto const nodes = left.arena_size();
	auto folded = A::identity();
	bool failed = audit_allocations::fails_after(0, [&] {
		for (std::size_t i = 0; i < 17; ++i) folded = A::operation{}(folded, left.at(i));
		folded = A::operation{}(folded, left.fold(1, 16));
	});
	REQUIRE_FALSE(failed);
	auto model_fold = A::identity();
	for (auto const &x : expected) model_fold = A::operation{}(model_fold, x);
	for (std::size_t i = 1; i < 16; ++i) model_fold = A::operation{}(model_fold, expected[i]);
	REQUIRE(folded == model_fold);
	REQUIRE(left.arena_size() == nodes);
}

namespace {
	struct counted {
		int x = 0;

		[[nodiscard]] counted increment() const { return {x + 1}; }
	};
}

TEST_CASE("persistent_lazy_segment_tree: point update through a member function pointer", "[persistent_lazy_segment_tree][regression]") {
	auto add = [](counted a, counted b) { return counted{a.x + b.x}; };
	auto scale = [](int f, counted a) { return counted{f * a.x}; };
	atl::persistent_lazy_segment_tree tree(std::size_t(3), counted{0}, 1, add, scale, std::multiplies<int>{});
	auto const updated = tree.update(1, &counted::increment);
	REQUIRE(updated.at(1).x == 1);
	REQUIRE(updated.fold(0, 3).x == 1);
	REQUIRE(tree.at(1).x == 0);
}
