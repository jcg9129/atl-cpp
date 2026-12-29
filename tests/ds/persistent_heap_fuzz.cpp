#include <atl/ds/persistent_heap.hpp>
#include <array>
#include <functional>
#include <limits>
#include <ranges>
#include <vector>
#include "../persistent_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::persistent_fuzz;

	template<typename T>
	struct reverse_order {
		bool operator()(T const &a, T const &b) const {
			if constexpr (std::same_as<T, explicit_default>)
				return a.value > b.value;
			else
				return a > b;
		}
	};

	template<typename S, typename T, typename Compare>
	void heap_check(S const &heap, std::vector<T> expected, Compare compare) {
		REQUIRE(heap.size() == expected.size());
		REQUIRE(heap.empty() == expected.empty());
		REQUIRE(heap.root().empty() == expected.empty());
		REQUIRE(heap.arena_size() > 0);
		typename S::node_view empty;
		REQUIRE(empty.empty());
		std::vector<T> actual;
		auto walk = [&](auto &&self, auto view) -> void {
			if (view.empty()) return;
			actual.push_back(view.value());
			for (auto child : {view.left(), view.right()}) {
				if (!child.empty()) REQUIRE_FALSE(compare(view.value(), child.value()));
				self(self, child);
			}
		};
		walk(walk, heap.root());
		std::ranges::sort(actual, compare);
		std::ranges::sort(expected, compare);
		REQUIRE(actual == expected);
		if (!expected.empty()) REQUIRE(heap.top() == expected.back());
	}

	template<typename T, typename Compare = std::less<>>
	void heap_history() {
		using S = atl::persistent_heap<T, Compare>;
		auto verify = [](S const &s, auto const &m) { heap_check(s, m, Compare{}); };
		auto make = [](auto &&r) { return S(std::forward<decltype(r)>(r)); };
		range_construction<T>(make, verify);
		auto input = model<T>(17);
		branching_history(S(input), S(input), input, [](S const &left, S &right, S const &other, S const &consuming_other, auto &expected, auto const &other_model, auto &random, std::uint64_t step) {
				auto operation = random() % 7;
				if (expected.empty()) operation = 0;
				if (expected.size() + other_model.size() > 96 && operation == 3) operation = 2;
				auto payload = value<T>(random());
				switch (operation) {
				case 0:
					expected.push_back(payload);
					return std::pair(left.push(payload), std::move(right).push(payload));
				case 1:
					expected.push_back(payload);
					return std::pair(left.emplace(payload), std::move(right).emplace(payload));
				case 2: {
					auto it = std::max_element(expected.begin(), expected.end(), Compare{});
					expected.erase(it);
					return std::pair(left.pop(), std::move(right).pop());
				}
				case 3:
					expected.insert(expected.end(), other_model.begin(), other_model.end());
					if (step % 5 == 0) return std::pair(left.meld(left), std::move(right).meld(right));
					return std::pair(left.meld(other), std::move(right).meld(consuming_other));
				case 4: {
					auto added = model<T>(pick(random, 5));
					expected.insert(expected.end(), added.begin(), added.end());
					if (step % 2 == 0) {
						test::input_only a(added), b(added);
						return std::pair(left.push_range(a), std::move(right).push_range(b));
					}
					auto donor = added;
					return std::pair(left.push_range(added), std::move(right).push_range(std::move(donor)));
				}
				case 5:
					expected.push_back(*std::max_element(expected.begin(), expected.end(), Compare{}));
					return std::pair(left.push(left.top()), std::move(right).push(right.top()));
				default:
					expected.push_back(*std::max_element(expected.begin(), expected.end(), Compare{}));
					return std::pair(left.emplace(left.top()), std::move(right).emplace(right.top()));
				} }, verify);
		S empty, full(input);
		verify(empty.meld(full), input);
		verify(full.meld(S{}), input);
		verify(std::move(empty).meld(full), input);
		full.reserve(0);
		full.reserve(8);
		verify(full, input);
	}

	template<typename T>
	void heap_allocations() {
		using S = atl::persistent_heap<T>;
		auto verify = [](S const &s, auto const &m) { heap_check(s, m, std::less<>{}); };
		range_allocations<T>([](auto &&r) { return S(std::forward<decltype(r)>(r)); }, verify);

		struct state {
			S source, backup, other;
			std::optional<S> output;
		};

		auto expected = model<T>(31);
		for (bool consumes : {false, true}) {
			for (unsigned operation = 0; operation < 13; ++operation) {
				INFO("heap allocation operation=" << operation << " consuming=" << consumes);
				auto edit = [&](auto &&active, S const &other) -> S {
					switch (operation) {
					case 0:
						return std::forward<decltype(active)>(active).push(active.top());
					case 1:
						return std::forward<decltype(active)>(active).emplace(active.top());
					case 2:
						return std::forward<decltype(active)>(active).pop();
					case 3:
						return std::forward<decltype(active)>(active).meld(other);
					case 4:
						return std::forward<decltype(active)>(active).meld(active);
					case 10: {
						test::input_only input(expected);
						return std::forward<decltype(active)>(active).push_range(input);
					}
					case 11: {
						auto donor = expected;
						return std::forward<decltype(active)>(active).push_range(std::move(donor));
					}
					case 12:
						return std::forward<decltype(active)>(active).push_range(std::span<T const>(std::addressof(active.top()), 1));
					default:
						return std::forward<decltype(active)>(active).push_range(expected);
					}
				};
				auto result_model = expected;
				if (operation < 2 || operation == 12)
					result_model.push_back(*std::max_element(expected.begin(), expected.end()));
				else if (operation == 2)
					result_model.erase(std::max_element(result_model.begin(), result_model.end()));
				else
					result_model.insert(result_model.end(), expected.begin(), expected.end());
				fuzz::allocation_sweep([&] {
					S source(expected);
					return state{source, source, source, std::nullopt}; }, [&](auto &s) {
					if (operation == 6) s.source.reserve(512);
					else if (operation == 7) s.output.emplace();
					else if (operation == 8) s.source = s.other;
					else if (operation == 9) s.output.emplace(s.source);
					else if (consumes) s.output.emplace(edit(std::move(s.source), s.other));
					else s.output.emplace(edit(std::as_const(s.source), s.other)); }, [&](auto &s, bool failed) {
					verify(s.backup, expected);
					verify(s.other, expected);
					if (!consumes || (operation >= 6 && operation <= 9)) verify(s.source, expected);
					if (!failed && (operation < 6 || operation >= 10)) verify(*s.output, result_model);
					if (!failed && operation == 7) verify(*s.output, std::vector<T>{});
					if (!failed && operation == 9) verify(*s.output, expected);
					if (failed) {
						// Continue in the same pool from a pre-operation version, including
						// after a consuming call has discarded its handle.
						if (operation < 6 || operation >= 10) verify(edit(std::as_const(s.backup), s.other), result_model);
						else if (operation == 6) s.backup.reserve(512);
						auto different = expected;
						different.push_back(value<T>(999));
						verify(s.backup.push(value<T>(999)), different);
						verify(s.backup, expected);
					} });
			}
		}
	}

	template<typename T, typename Compare>
	void forest_check(atl::persistent_heap_forest<T, Compare> const &forest, atl::uint32 root, std::vector<T> expected, Compare compare) {
		std::vector<T> actual;
		auto walk = [&](auto &&self, atl::uint32 id) -> void {
			if (forest.empty(id)) return;
			actual.push_back(forest.top(id));
			for (auto child : {forest.left(id), forest.right(id)}) {
				if (!forest.empty(child)) REQUIRE_FALSE(compare(forest.top(id), forest.top(child)));
				self(self, child);
			}
		};
		walk(walk, root);
		std::ranges::sort(actual, compare);
		std::ranges::sort(expected, compare);
		REQUIRE(actual == expected);
		REQUIRE(forest.empty(root) == expected.empty());
	}

	template<typename T, typename Compare = std::less<>>
	void forest_history() {
		using S = atl::persistent_heap_forest<T, Compare>;
		S forest;
		std::vector<atl::uint32> versions{S::empty_heap};
		std::vector<std::vector<T>> models(1);
		auto verify = [&](std::size_t i) { forest_check(forest, versions[i], models[i], Compare{}); };
		fuzz::sequence([&](auto &random, std::uint64_t step) {
			auto p = pick(random, versions.size()), q = step % 5 == 0 ? p : pick(random, versions.size());
			auto next = models[p];
			auto op = random() % 6;
			if (next.empty()) op = 0;
			if (next.size() + models[q].size() > 96 && op == 3) op = 2;
			atl::uint32 id;
			if (op < 2) {
				auto x = value<T>(random());
				next.push_back(x);
				id = op == 0 ? forest.push(versions[p], x) : forest.emplace(versions[p], x);
			} else if (op == 2) {
				next.erase(std::max_element(next.begin(), next.end(), Compare{}));
				id = forest.pop(versions[p]);
			} else if (op == 3) {
				next.insert(next.end(), models[q].begin(), models[q].end());
				id = forest.meld(versions[p], versions[q]);
			} else if (op == 4) {
				auto added = model<T>(3);
				next.insert(next.end(), added.begin(), added.end());
				test::input_only input(added);
				id = forest.push_range(versions[p], input);
			} else {
				next.push_back(*std::max_element(next.begin(), next.end(), Compare{}));
				id = forest.emplace(versions[p], forest.top(versions[p]));
			}
			versions.push_back(id);
			models.push_back(std::move(next));
			verify(p);
			verify(versions.size() - 1);
			verify(pick(random, versions.size()));
			if (step % 64 == 0)
				for (std::size_t i = 0; i < versions.size(); ++i) verify(i);
			if (step % 37 == 0) {
				S copy(forest), assigned;
				assigned = copy;
				assigned = *std::addressof(assigned);
				S moved(std::move(copy));
				fuzz::moved_from(copy, [](auto const &s) { REQUIRE(s.empty(S::empty_heap)); }, [](auto const &s) { REQUIRE(s.arena_size() == 0); });
				copy = std::move(assigned);
				using std::swap;
				swap(copy, moved);
				forest_check(copy, id, models.back(), Compare{});
				forest_check(moved, id, models.back(), Compare{});
				S distinct;
				auto distinct_id = distinct.push(0, value<T>(999));
				swap(copy, distinct);
				forest_check(copy, distinct_id, std::vector<T>{value<T>(999)}, Compare{});
				forest_check(distinct, id, models.back(), Compare{});
				swap(distinct, distinct);
				forest_check(distinct, id, models.back(), Compare{});
				copy = std::move(*std::addressof(copy));
				REQUIRE(copy.empty(S::empty_heap));
				auto fresh = copy.push(S::empty_heap, value<T>(8));
				forest_check(copy, fresh, std::vector<T>{value<T>(8)}, Compare{});
			}
		},
					   140);
		forest.reserve(0);
		forest.reserve(20);
		for (std::size_t i = 0; i < versions.size(); ++i) verify(i);
	}
}

TEST_CASE("persistent heap differential branching histories", "[persistent_heap][fuzz]") {
	heap_history<int>();
	heap_history<std::string, reverse_order<std::string>>();
	heap_history<explicit_default, reverse_order<explicit_default>>();
}

TEST_CASE("persistent heap forest differential branching histories", "[persistent_heap][fuzz]") {
	forest_history<int>();
	forest_history<std::string, reverse_order<std::string>>();
	forest_history<explicit_default, reverse_order<explicit_default>>();
}

TEST_CASE("persistent heap allocation failure continues existing histories", "[persistent_heap][fuzz]") {
	heap_allocations<int>();
	heap_allocations<std::string>();
}

TEST_CASE("persistent heap comparator observes old versions", "[persistent_heap][fuzz]") {
	std::function<std::pair<std::size_t, int>()> observe = [] { return std::pair(std::size_t(0), 0); };
	auto compare = fuzz::reentrant_callback([&] { return observe(); }, std::less<>{});
	atl::persistent_heap<int, decltype(compare)> heap(std::vector{1, 4, 2, 3}, compare);
	auto old = heap;
	observe = [&] { return std::pair(old.size(), old.top()); };
	auto next = heap.push(7).meld(old).pop();
	heap_check(next, std::vector{1, 4, 2, 3, 1, 4, 2, 3}, std::less<>{});
}

TEST_CASE("persistent heaps share logical sizes near the 32-bit limit", "[persistent_heap][fuzz]") {
	atl::persistent_heap<int> heap;
	heap = heap.push(7);
	for (unsigned i = 0; i < 31; ++i) heap = heap.meld(heap);
	REQUIRE(heap.size() == (std::size_t(1) << 31));
	REQUIRE(heap.top() == 7);
	auto next = heap.pop();
	REQUIRE(next.size() == heap.size() - 1);
	REQUIRE(next.top() == 7);
	atl::persistent_heap_forest<int> forest;
	auto id = forest.push(0, 9);
	for (unsigned i = 0; i < 40; ++i) id = forest.meld(id, id);
	REQUIRE(forest.top(forest.pop(id)) == 9);
	REQUIRE(forest.arena_size() < 10000);
}

namespace {
	struct configured_order {
		std::vector<int> configuration;

		bool operator()(int a, int b) const { return configuration.empty() ? a < b : a > b; }
	};
}

TEST_CASE("persistent heap forest copy assignment preserves old ids on bad_alloc", "[persistent_heap][fuzz][regression]") {
	using S = atl::persistent_heap_forest<int, configured_order>;

	struct state {
		S source, destination;
		atl::uint32 old_id, source_id;
	};

	fuzz::allocation_sweep([] {
		S source(configured_order{std::vector<int>(100, 1)}), destination;
		auto source_id = source.push_range(0, std::vector{8, 7, 6, 5});
		auto old_id = destination.push(0, 123);
		return state{std::move(source), std::move(destination), old_id, source_id}; }, [](auto &s) { s.destination = s.source; }, [](auto &s, bool failed) {
		REQUIRE(s.source.top(s.source_id) == 5);
		if (failed) {
			REQUIRE(s.destination.top(s.old_id) == 123);
			auto next = s.destination.push(s.old_id, 456);
			REQUIRE(s.destination.top(next) == 456);
			s.destination = s.source;
		}
		REQUIRE(s.destination.top(s.source_id) == 5); });
}

TEST_CASE("persistent heap forest allocation failures keep every old id usable", "[persistent_heap][fuzz]") {
	using S = atl::persistent_heap_forest<int>;

	struct state {
		S forest;
		atl::uint32 a, b;
		std::optional<atl::uint32> output;
		std::optional<S> copy;
	};

	auto expected = model<int>(31);
	for (unsigned op = 0; op < 9; ++op) {
		INFO("forest allocation operation=" << op);
		auto result_model = expected;
		if (op < 2)
			result_model.push_back(*std::max_element(expected.begin(), expected.end()));
		else if (op == 2)
			result_model.erase(std::max_element(result_model.begin(), result_model.end()));
		else
			result_model.insert(result_model.end(), expected.begin(), expected.end());
		auto edit = [&](state &s) {
			if (op == 0) return s.forest.push(s.a, s.forest.top(s.a));
			if (op == 1) return s.forest.emplace(s.a, s.forest.top(s.a));
			if (op == 2) return s.forest.pop(s.a);
			if (op == 3) return s.forest.meld(s.a, s.b);
			if (op == 4) return s.forest.meld(s.a, s.a);
			test::input_only input(expected);
			return s.forest.push_range(s.a, input);
		};
		fuzz::allocation_sweep([&] {
			S forest;
			auto a = forest.push_range(0, expected);
			return state{std::move(forest), a, a, std::nullopt, std::nullopt}; }, [&](auto &s) {
			if (op == 6) s.forest.reserve(512);
			else if (op == 7) s.copy.emplace(s.forest);
			else if (op == 8) s.copy.emplace();
			else s.output = edit(s); }, [&](auto &s, bool failed) {
			forest_check(s.forest, s.a, expected, std::less<>{});
			forest_check(s.forest, s.b, expected, std::less<>{});
			if (!failed && op < 6) forest_check(s.forest, *s.output, result_model, std::less<>{});
			if (!failed && op == 7) forest_check(*s.copy, s.a, expected, std::less<>{});
			if (failed) {
				if (op < 6) forest_check(s.forest, edit(s), result_model, std::less<>{});
				else if (op == 6) s.forest.reserve(512);
				auto different = expected;
				different.push_back(999);
				forest_check(s.forest, s.forest.push(s.a, 999), different, std::less<>{});
				forest_check(s.forest, s.a, expected, std::less<>{});
			} });
	}
}

TEST_CASE("persistent heap push_range can borrow a stored value during arena growth", "[persistent_heap][fuzz][regression]") {
	// reserve(operations) deliberately places capacity past current size. Repeated
	// insertions eventually cross it, independently of the vector's growth factor.
	atl::persistent_heap<std::string> heap;
	heap = heap.push(std::string(100, 'x'));
	std::vector<std::string> expected(1, std::string(100, 'x'));
	for (unsigned i = 0; i < 40; ++i) {
		auto old = heap;
		std::span<std::string const> own_value(std::addressof(heap.top()), 1);
		heap = heap.push_range(own_value);
		expected.push_back(expected.front());
		heap_check(heap, expected, std::less<>{});
		heap_check(old, std::vector<std::string>(expected.size() - 1, expected.front()), std::less<>{});
	}
}

namespace {
	struct checked_value {
		inline static std::vector<checked_value const *> live;
		int value = 0;

		checked_value() { live.push_back(this); }

		explicit checked_value(int x) : value(x) { live.push_back(this); }

		checked_value(checked_value const &other) {
			// Check lifetime before accessing other: this detects stale input ranges
			// deterministically even when freed storage happens to retain its bytes.
			REQUIRE(std::ranges::find(live, std::addressof(other)) != live.end());
			value = other.value;
			live.push_back(this);
		}

		checked_value &operator=(checked_value const &) = default;

		~checked_value() { std::erase(live, this); }

		friend bool operator<(checked_value const &a, checked_value const &b) { return a.value < b.value; }
	};
}

TEST_CASE("persistent heap borrowed ranges are copied before invalidation", "[persistent_heap][fuzz][regression]") {
	for (bool consumes : {false, true}) {
		atl::persistent_heap<checked_value> heap;
		heap = heap.push(checked_value(7));
		for (unsigned i = 0; i < 12; ++i) {
			std::span<checked_value const> borrowed(std::addressof(heap.top()), 1);
			if (consumes)
				heap = std::move(heap).push_range(borrowed);
			else
				heap = heap.push_range(borrowed);
			REQUIRE(heap.size() == i + 2);
			REQUIRE(heap.top().value == 7);
		}
	}
	atl::persistent_heap_forest<checked_value> forest;
	auto id = forest.push(0, checked_value(9));
	for (unsigned i = 0; i < 12; ++i) {
		id = forest.push_range(id, std::span<checked_value const>(std::addressof(forest.top(id)), 1));
		REQUIRE(forest.top(id).value == 9);
	}
}

TEST_CASE("persistent heap moves retain comparator in reusable source", "[persistent_heap][fuzz]") {
	using S = atl::persistent_heap<int, std::greater<int>>;
	S source(std::vector{7, 3});
	S moved(std::move(source));
	fuzz::moved_from(source, [](S const &s) { REQUIRE(s.root().empty()); });
	heap_check(source.push(7).push(3), std::vector{7, 3}, std::greater<int>{});
	source = moved;
	source = std::move(*std::addressof(source));
	fuzz::moved_from(source, [](S const &s) { REQUIRE(s.root().empty()); });
	source.reserve(0);
	heap_check(source.emplace(7).emplace(3), std::vector{7, 3}, std::greater<int>{});
	heap_check(moved, std::vector{7, 3}, std::greater<int>{});
}

TEST_CASE("persistent heap sized bulk inserts use reserved capacity directly", "[persistent_heap][fuzz]") {
	for (bool consumes : {false, true}) {
		atl::persistent_heap<int> heap(std::vector{1, 7, 3});
		heap.reserve(64);
		auto old = heap;
		std::optional<atl::persistent_heap<int>> result;
		std::span<int const> borrowed(std::addressof(heap.top()), 1);
		bool failed = audit_allocations::fails_after(0, [&] {
			if (consumes)
				result.emplace(std::move(heap).push_range(borrowed));
			else
				result.emplace(heap.push_range(borrowed));
		});
		REQUIRE_FALSE(failed);
		heap_check(*result, std::vector{1, 7, 3, 7}, std::less<>{});
		heap_check(old, std::vector{1, 7, 3}, std::less<>{});
	}
}

TEST_CASE("persistent heap unsized ranges can repeatedly borrow the same stored value", "[persistent_heap][fuzz][regression]") {
	for (bool consumes : {false, true}) {
		atl::persistent_heap<checked_value> heap;
		heap = heap.push(checked_value(7));
		for (unsigned i = 0; i < 10; ++i) {
			auto const *stored = std::addressof(heap.top());
			auto borrowed = std::views::iota(0, 3) | std::views::transform([&](int) -> checked_value const & { return *stored; })
						  | std::views::filter([](auto const &) { return true; });
			static_assert(!std::ranges::sized_range<decltype(borrowed)>);
			if (consumes)
				heap = std::move(heap).push_range(borrowed);
			else
				heap = heap.push_range(borrowed);
			REQUIRE(heap.size() == 1 + 3 * (i + 1));
			REQUIRE(heap.top().value == 7);
		}
	}
	std::vector<std::string> input = model<std::string>(17);
	test::input_only unsized(input);
	heap_check(atl::persistent_heap<std::string>(unsized), input, std::less<>{});
}

TEST_CASE("persistent heap bool elements build through both heapify paths", "[persistent_heap][regression]") {
	std::array<bool, 3> const input{false, true, false};
	auto unsized = input | std::views::filter([](bool) { return true; });
	auto drain = [](atl::persistent_heap<bool> h) {
		std::vector<bool> order;
		while (!h.empty()) {
			order.push_back(h.top());
			h = h.pop();
		}
		return order;
	};
	atl::persistent_heap<bool> const built(input);
	REQUIRE(drain(built) == std::vector<bool>{true, false, false});
	// A non-empty pool and an unsized range take the snapshot path.
	auto const grown = built.push_range(unsized);
	REQUIRE(drain(grown) == std::vector<bool>{true, true, false, false, false, false});
	REQUIRE(drain(built) == std::vector<bool>{true, false, false});

	atl::persistent_heap_forest<bool> forest;
	auto const first = forest.push_range(forest.empty_heap, input);
	auto const second = forest.push_range(first, unsized);
	REQUIRE(forest.top(first));
	REQUIRE(forest.top(second));
}
