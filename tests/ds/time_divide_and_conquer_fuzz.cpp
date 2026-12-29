#include <atl/ds/time_divide_and_conquer.hpp>
#include <array>
#include <concepts>
#include <deque>
#include <ranges>
#include <type_traits>
#include <vector>
#include "../ds_fuzz_support.hpp"

namespace {
	namespace support = atl_test::ds_fuzz;
	namespace fuzz = atl_test::fuzz;
	using counts = std::array<std::size_t, 8>;

	struct rollback_bag {
		std::vector<atl::uint32> values;

		std::size_t time() const noexcept { return values.size(); }

		void rollback(std::size_t token) { values.resize(token); }
	};

	counts snapshot(rollback_bag const &s) {
		counts result{};
		for (auto x : s.values) ++result[x];
		return result;
	}

	counts replay(std::vector<atl::item_lifetime> const &lifetimes, std::vector<atl::uint32> const &keys, std::size_t t) {
		counts result{};
		++result[7]; // nonempty initial state must also be restored
		for (std::size_t i = 0; i < lifetimes.size(); ++i)
			if (lifetimes[i].begin <= t && t < lifetimes[i].end) ++result[keys[i]];
		return result;
	}

	template<typename Lifetimes>
	void run(std::size_t times, Lifetimes const &input, std::vector<atl::item_lifetime> const &lifetimes,
			 std::vector<atl::uint32> const &keys, std::vector<bool> const &selected, unsigned mode) {
		rollback_bag s{{7}};
		std::vector<std::size_t> visited;
		std::vector<std::size_t> predicates;
		rollback_bag const *observed = &s;
		auto visitor = fuzz::reentrant_callback([&] { return snapshot(*observed); }, [&](rollback_bag &active, atl::uint32 t) {
			REQUIRE(snapshot(active) == replay(lifetimes, keys, t));
			visited.push_back(t); });
		auto visit = [&](rollback_bag &active, atl::uint32 t) { observed = &active; visitor(active, t); observed = &s; };
		auto predicate = fuzz::reentrant_callback([&] { return snapshot(s); }, [&](atl::uint32 t) {
			predicates.push_back(t);
			return selected[t]; });
		auto insert = [&](rollback_bag &active, atl::uint32 i) { active.values.push_back(keys[i]); };
		auto rollback = atl::by_rollback{&rollback_bag::time, &rollback_bag::rollback};
		if (mode == 0) atl::time_divide_and_conquer(s, times, input, insert, visit, predicate);
		if (mode == 1) atl::time_divide_and_conquer(s, times, input, insert, visit, predicate, rollback);
		if (mode == 2) atl::time_divide_and_conquer(s, times, input, insert, visit, predicate, atl::by_copy);
		if (mode == 3) atl::time_divide_and_conquer(s, times, input, insert, visit);
		if (mode == 4) atl::time_divide_and_conquer(s, times, input, insert, visit, rollback);
		if (mode == 5) atl::time_divide_and_conquer(s, times, input, insert, visit, atl::by_copy);
		std::vector<std::size_t> expected;
		for (std::size_t t = 0; t < times; ++t)
			if (mode >= 3 || selected[t]) expected.push_back(t);
		REQUIRE(visited == expected);
		REQUIRE(s.values == std::vector<atl::uint32>{7});
		if (mode < 3) {
			REQUIRE(predicates.size() == times);
			for (std::size_t t = 0; t < times; ++t) REQUIRE(predicates[t] == t);
		}
	}
}

TEST_CASE("time_divide_and_conquer: differential lifetimes and all restoration overloads", "[time_divide_and_conquer][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const times = step % 12 == 0 ? std::size_t(0) : std::size_t(1) + support::index(random, 90);
		std::vector<atl::item_lifetime> lifetimes;
		std::vector<atl::uint32> keys;
		for (int i = 0; i < 22; ++i) {
			auto a = support::index(random, times + 1), b = support::index(random, times + 1);
			if (b < a) std::swap(a, b);
			lifetimes.push_back({static_cast<atl::uint32>(a), static_cast<atl::uint32>(b)});
			keys.push_back(static_cast<atl::uint32>(random() % 7));
		}
		lifetimes.push_back({0, static_cast<atl::uint32>(times)});
		keys.push_back(0);
		lifetimes.push_back({0, 0});
		keys.push_back(1);
		lifetimes.push_back({static_cast<atl::uint32>(times), static_cast<atl::uint32>(times)});
		keys.push_back(2);
		std::vector<bool> selected(times, false);
		for (std::size_t t = 0; t < times; ++t) {
			if (step % 4 == 0) selected[t] = true;
			if (step % 4 == 1) selected[t] = random() % 2 != 0;
			if (step % 4 == 2) selected[t] = t == times / 2; // compressed sparse path
		}
		for (unsigned mode = 0; mode < 6; ++mode) run(times, lifetimes, lifetimes, keys, selected, mode);
		std::vector<std::pair<std::uint64_t, std::uint64_t>> pairs;
		for (auto x : lifetimes) pairs.emplace_back(x.begin, x.end);
		run(times, pairs, lifetimes, keys, selected, 0);
		// Default copy policy, with a structure having no rollback members.
		std::vector<atl::uint32> s{7};
		std::size_t visits = 0;
		atl::time_divide_and_conquer(s, times, pairs, [&](auto &active, atl::uint32 i) { active.push_back(keys[i]); }, [&](auto &active, atl::uint32 t) {
				REQUIRE(snapshot(rollback_bag{active}) == replay(lifetimes, keys, t));
				++visits; });
		REQUIRE(visits == times);
		REQUIRE(s == std::vector<atl::uint32>{7});
	},
				   45);
}

TEST_CASE("time_divide_and_conquer: event FIFO lifetimes versus replay", "[time_divide_and_conquer][fuzz]") {
	fuzz::sequence([](auto &random, auto) {
		std::vector<atl::item_event<atl::uint32>> events;
		std::array<std::deque<std::size_t>, 7> alive;
		std::vector<atl::item_lifetime> expected;
		std::vector<atl::uint32> keys;
		for (atl::uint32 t = 0; t < 64; ++t) {
			auto const key = static_cast<atl::uint32>(random() % 7);
			auto const kind = random() % 3;
			if (kind == 0 || (kind == 1 && alive[key].empty())) {
				events.push_back({atl::event_kind::add, key});
				alive[key].push_back(expected.size());
				expected.push_back({t, 64});
				keys.push_back(key);
			} else if (kind == 1) {
				events.push_back({atl::event_kind::remove, key});
				expected[alive[key].front()].end = t;
				alive[key].pop_front();
			} else
				events.push_back({atl::event_kind::query, key});
		}
		auto const lifetimes = atl::lifetimes_of(events);
		REQUIRE(lifetimes == expected);
		REQUIRE(atl::lifetimes_of(support::input_view<atl::item_event<atl::uint32>>(events)) == expected);
		std::vector<bool> selected(64);
		for (std::size_t t = 0; t < events.size(); ++t) selected[t] = events[t].kind == atl::event_kind::query;
		run(64, lifetimes, expected, keys, selected, 0);
	},
				   45);
	std::vector<atl::item_event<int>> const repeated{{atl::event_kind::add, 1}, {atl::event_kind::add, 1}, {atl::event_kind::remove, 1}, {atl::event_kind::add, 1}, {atl::event_kind::remove, 1}, {atl::event_kind::remove, 1}, {atl::event_kind::add, 1}};
	REQUIRE(atl::lifetimes_of(repeated) == std::vector<atl::item_lifetime>{{0, 2}, {1, 4}, {3, 5}, {6, 7}});
}

TEST_CASE("time_divide_and_conquer: allocation failures leave state usable", "[time_divide_and_conquer][allocations]") {
	std::vector<atl::item_lifetime> const lifetimes{{0, 64}, {1, 7}, {4, 33}, {8, 64}, {32, 32}, {31, 63}};
	std::vector<atl::uint32> const keys{0, 1, 2, 3, 4, 5};
	for (unsigned mode = 0; mode < 4; ++mode) {
		struct state {
			rollback_bag s{{7}};
			std::array<counts, 64> answers{};
			std::array<bool, 64> visited{};
		};

		fuzz::allocation_sweep(
			[] { return state{}; },
			[&](state &v) {
				auto insert = [&](auto &s, atl::uint32 i) { s.values.push_back(keys[i]); };
				auto visit = [&](auto &s, atl::uint32 t) { v.answers[t] = snapshot(s); v.visited[t] = true; };
				auto selected = [&](atl::uint32 t) { return mode < 2 || t == 32; };
				if (mode % 2 == 0)
					atl::time_divide_and_conquer(v.s, 64, lifetimes, insert, visit, selected);
				else
					atl::time_divide_and_conquer(v.s, 64, lifetimes, insert, visit, selected, atl::by_copy);
			},
			[&](state &v, bool failed) {
				for (std::size_t t = 0; t < 64; ++t) {
					if (v.visited[t]) REQUIRE(v.answers[t] == replay(lifetimes, keys, t));
					if (!failed) REQUIRE(v.visited[t] == (mode < 2 || t == 32));
				}
				if (!failed || mode % 2 == 1) REQUIRE(v.s.values == std::vector<atl::uint32>{7});
				// Exceptional rollback restoration is explicitly not promised. Use actual state
				// as the next run's baseline and prove both querying and rollback still work.
				auto const baseline = snapshot(v.s);
				auto const token = v.s.time();
				v.s.values.push_back(6);
				v.s.rollback(token);
				REQUIRE(snapshot(v.s) == baseline);
				atl::time_divide_and_conquer(v.s, 64, lifetimes, [&](auto &s, atl::uint32 i) { s.values.push_back(keys[i]); }, [&](auto &s, atl::uint32 t) {
						auto expected = replay(lifetimes, keys, t);
						--expected[7];
						for (std::size_t k = 0; k < expected.size(); ++k) expected[k] += baseline[k];
						REQUIRE(snapshot(s) == expected); });
				REQUIRE(snapshot(v.s) == baseline);
			});
	}
	std::vector<atl::item_event<int>> const events{{atl::event_kind::add, 1}, {atl::event_kind::add, 1}, {atl::event_kind::remove, 1}, {atl::event_kind::add, 2}};
	for (bool streaming : {false, true}) {
		fuzz::allocation_sweep([] { return std::vector<atl::item_lifetime>{}; },
							   [&](auto &out) { out = streaming ? atl::lifetimes_of(support::input_view<atl::item_event<int>>(events)) : atl::lifetimes_of(events); },
							   [&](auto &out, bool failed) {
								   if (failed)
									   REQUIRE(out.empty());
								   else
									   REQUIRE(out == std::vector<atl::item_lifetime>{{0, 2}, {1, 4}, {3, 4}});
								   REQUIRE(atl::lifetimes_of(events) == std::vector<atl::item_lifetime>{{0, 2}, {1, 4}, {3, 4}});
							   });
	}
}

TEST_CASE("time_divide_and_conquer: cheap maximum item-count and zero-time boundary", "[time_divide_and_conquer][fuzz]") {
	auto huge = std::views::iota(std::uint64_t(0), std::uint64_t((std::numeric_limits<atl::uint32>::max)()) - 1)
			  | std::views::transform([](auto) { return atl::item_lifetime{0, 0}; });
	rollback_bag s{{7}};
	bool called = false;
	atl::time_divide_and_conquer(s, 0, huge, [&](auto &, auto) { called = true; }, [&](auto &, auto) { called = true; }, [&](auto) { called = true; return true; }, atl::by_rollback{[&](auto &) { called = true; return 0; }, [&](auto &, int) { called = true; }});
	REQUIRE_FALSE(called);
	REQUIRE(s.values == std::vector<atl::uint32>{7});
}

TEST_CASE("time_divide_and_conquer: no selected times invoke only the predicate", "[time_divide_and_conquer][fuzz]") {
	for (std::size_t times : {std::size_t(0), std::size_t(1), std::size_t(64)}) {
		rollback_bag s{{7}};
		std::array<atl::item_lifetime, 1> const lifetimes{{{0, static_cast<atl::uint32>(times)}}};
		bool touched = false;
		std::size_t predicates = 0;
		auto predicate = fuzz::reentrant_callback([&] { return snapshot(s); }, [&](atl::uint32 t) {
			REQUIRE(t == predicates++);
			return false; });
		atl::time_divide_and_conquer(s, times, lifetimes, [&](auto &, auto) { touched = true; }, [&](auto &, auto) { touched = true; }, predicate, atl::by_rollback{[&](auto &active) { touched = true; return active.time(); }, [&](auto &active, auto token) { touched = true; active.rollback(token); }});
		REQUIRE(predicates == times);
		REQUIRE_FALSE(touched);
		REQUIRE(s.values == std::vector<atl::uint32>{7});
	}
}

TEST_CASE("time_divide_and_conquer: bool rollback tokens reach restore as bool", "[time_divide_and_conquer][regression]") {
	bool state = false;
	int restores = 0;
	auto mode = atl::by_rollback{[](bool &s) { return s; }, [&](bool &s, auto &&token) {
									 STATIC_REQUIRE(std::same_as<std::remove_cvref_t<decltype(token)>, bool>);
									 ++restores;
									 s = token; }};
	std::array life{atl::item_lifetime{0, 1}};
	// two times, not one: GCC -O3 misreports the constant one-leaf tree as out of bounds
	atl::time_divide_and_conquer(state, 2, life, [](bool &s, auto) { s = true; }, [](bool &s, atl::uint32 t) { REQUIRE(s == (t == 0)); }, mode);
	REQUIRE(!state);
	REQUIRE(restores > 0);
}

namespace {
	/** @brief A visit that cannot be moved: the explicit-mode overload must not move it again. */
	struct pinned_visit {
		int *calls;

		explicit pinned_visit(int *c) : calls(c) {}

		pinned_visit(pinned_visit &&) = delete;

		void operator()(int &s, atl::uint32 t) const {
			REQUIRE(s == (t == 0 ? 1 : 0));
			++*calls;
		}
	};
}

TEST_CASE("time_divide_and_conquer: explicit mode accepts immovable callbacks", "[time_divide_and_conquer][regression]") {
	int state = 0, calls = 0;
	std::array life{atl::item_lifetime{0, 1}};
	atl::time_divide_and_conquer(state, 2, life, [](int &s, auto) { ++s; }, pinned_visit(&calls), atl::by_copy);
	REQUIRE(state == 0);
	REQUIRE(calls == 2);
}

TEST_CASE("lifetimes_of: sized ranges with a library size type", "[time_divide_and_conquer][regression]") {
	auto const ids = std::views::iota(0ULL, 3ULL);
	auto const events = ids | std::views::transform([](unsigned long long i) {
							return atl::item_event<int>{i == 2 ? atl::event_kind::remove : atl::event_kind::add, 42};
						});
	auto const lifetimes = atl::lifetimes_of(events);
	REQUIRE(lifetimes.size() == 2);
	REQUIRE(lifetimes[0].begin == 0);
}
