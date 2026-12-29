#include <atl/ds/meldable_heap_forest.hpp>
#include <functional>
#include <map>
#include <set>
#include "../container_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::container_fuzz;

	static_assert(!std::is_copy_assignable_v<atl::meldable_heap_forest<std::unique_ptr<int>, indirect_order>>);

	template<typename H>
	auto contents(H heap) {
		std::vector<std::vector<typename H::value_type>> result(heap.heap_count());
		for (std::size_t i = 0; i < heap.heap_count(); ++i) {
			auto const id = static_cast<atl::uint32>(i);
			auto const count = heap.size(id);
			for (std::size_t j = 0; j < count; ++j) {
				REQUIRE(!heap.empty(id));
				auto const top = heap.top(id);
				REQUIRE(heap.pop(id) == top);
				result[i].push_back(top);
				REQUIRE(heap.size(id) == count - j - 1);
			}
			REQUIRE(heap.empty(id));
		}
		return result;
	}

	template<typename H, typename Models>
	void check(H const &heap, Models const &model, order compare) {
		REQUIRE(heap.heap_count() == model.size());
		auto all = contents(heap);
		for (std::size_t i = 0; i < model.size(); ++i) {
			auto const id = static_cast<atl::uint32>(i);
			REQUIRE(heap.size(id) == model[i].size());
			REQUIRE(heap.empty(id) == model[i].empty());
			std::vector<typename H::value_type> expected;
			for (auto const &[handle, value] : model[i]) {
				REQUIRE(heap.value(handle) == value);
				expected.push_back(value);
			}
			std::ranges::sort(expected, [&](auto const &a, auto const &b) { return compare(b, a); });
			REQUIRE(all[i] == expected);
			if (!expected.empty()) REQUIRE(heap.top(id) == expected.front());
		}
	}

	template<typename T>
	void timeline(bool reverse) {
		using H = atl::addressable_meldable_heap_forest<T, order>;
		H heap(3, order{reverse});
		std::vector<std::map<atl::uint32, T>> model(3);
		fuzz::sequence([&](auto &random, auto) {
			auto const index = pick(random, model.size());
			auto const id = static_cast<atl::uint32>(index);
			auto &m = model[index];
			auto v = value<T>(random());
			if (m.size() > 32) {
				heap.release(id);
				m.clear();
			}
			switch (pick(random, 15)) {
			case 0:
				m.emplace(heap.push(id, v), v);
				break;
			case 1:
				m.emplace(heap.emplace(id, v), v);
				break;
			case 2:
				if (!m.empty()) {
					auto saved = heap.top(id);
					m.emplace(heap.push(id, heap.top(id)), saved);
				}
				break;
			case 3:
				if (!m.empty()) {
					auto saved = heap.top(id);
					m.emplace(heap.emplace(id, heap.top(id)), saved);
				}
				break;
			case 4:
				if (!m.empty()) {
					auto const saved = heap.top(id);
					REQUIRE(heap.pop(id) == saved);
					// Pop returns no handle and ties are unspecified. Check the entire
					// remaining heap before rebuilding its ambiguous handle map.
					auto found = std::ranges::find_if(m, [&](auto const &e) { return e.second == saved; });
					REQUIRE(found != m.end());
					m.erase(found);
					std::vector<T> expected;
					for (auto const &[handle, key] : m) {
						(void)handle;
						expected.push_back(key);
					}
					std::ranges::sort(expected, [&](auto const &a, auto const &b) { return order{reverse}(b, a); });
					REQUIRE(contents(heap)[index] == expected);
					heap.release(id);
					auto remaining = m;
					m.clear();
					for (auto const &[unused, key] : remaining) {
						(void)unused;
						m.emplace(heap.push(id, key), key);
					}
				}
				break;
			case 5:
				if (!m.empty()) {
					auto it = m.begin();
					std::advance(it, static_cast<std::ptrdiff_t>(pick(random, m.size())));
					REQUIRE(heap.erase(id, it->first) == it->second);
					m.erase(it);
				}
				break;
			case 6:
				if (!m.empty()) {
					auto it = m.begin();
					std::advance(it, static_cast<std::ptrdiff_t>(pick(random, m.size())));
					if (order{reverse}(it->second, v)) {
						heap.promote(id, it->first, v);
						it->second = v;
					} else
						heap.promote(id, it->first, heap.value(it->first));
				}
				break;
			case 7: {
				auto const from = pick(random, model.size());
				heap.meld(id, static_cast<atl::uint32>(from));
				if (from != index) {
					m.merge(model[from]);
					REQUIRE(model[from].empty());
				}
				break;
			}
			case 8:
				heap.release(id);
				m.clear();
				break;
			case 9:
				heap.reserve(128);
				break;
			case 10:
				if (model.size() < 6) {
					REQUIRE(heap.add_heap() == model.size());
					model.emplace_back();
				}
				break;
			case 11: {
				H copy(heap);
				check(copy, model, order{reverse});
				copy = *std::addressof(copy);
				check(copy, model, order{reverse});
				H assigned(1);
				assigned = heap;
				check(assigned, model, order{reverse});
				break;
			}
			case 12: {
				H moved(std::move(heap));
				fuzz::moved_from(heap, [](auto const &source) { REQUIRE(source.heap_count() == 0); }, [](auto const &) {});
				REQUIRE(heap.add_heap() == 0);
				heap.push(0, v);
				heap = std::move(moved);
				fuzz::moved_from(moved, [](auto const &source) { REQUIRE(source.heap_count() == 0); }, [](auto const &) {});
				break;
			}
			case 13: {
				H other(1, order{!reverse});
				other.push(0, v);
				std::swap(heap, other);
				REQUIRE(heap.pop(0) == v);
				std::swap(heap, other);
				std::swap(heap, heap);
				break;
			}
			case 14:
				heap = std::move(*std::addressof(heap));
				model.assign(1, {});
				fuzz::moved_from(heap, [](auto const &source) { REQUIRE(source.heap_count() == 0); }, [](auto const &) {});
				heap.add_heap();
				break;
			}
			check(heap, model, order{reverse});
		});
	}
}

TEST_CASE("meldable forest addressable differential timelines", "[meldable_heap_forest_fuzz]") {
	timeline<int>(false);
	timeline<int>(true);
	timeline<std::string>(false);
	timeline<explicit_default>(true);
}

TEST_CASE("meldable forest lazy shifts and melds differential", "[meldable_heap_forest_fuzz]") {
	using H = atl::meldable_heap_forest<std::int64_t, std::greater<>, std::int64_t>;
	H heap(4, std::greater<>{}, 0, atl::shift_by_addition{}, atl::compose_by_addition{});
	H defaults(4);
	REQUIRE(defaults.heap_count() == 4);
	std::array<std::multiset<std::int64_t>, 4> model;
	fuzz::sequence([&](auto &random, auto) {
		auto const i = pick(random, 4), j = pick(random, 4);
		auto const id = static_cast<atl::uint32>(i);
		auto v = static_cast<std::int64_t>(random() % 101) - 50;
		if (model[i].size() > 40) {
			heap.release(id);
			model[i].clear();
		}
		switch (pick(random, 8)) {
		case 0:
			heap.push(id, v);
			model[i].insert(v);
			break;
		case 1:
			heap.emplace(id, v);
			model[i].insert(v);
			break;
		case 2:
			if (!model[i].empty()) {
				REQUIRE(heap.pop(id) == *model[i].begin());
				model[i].erase(model[i].begin());
			}
			break;
		case 3:
			heap.meld(id, static_cast<atl::uint32>(j));
			if (i != j) model[i].merge(model[j]);
			break;
		case 4:
			heap.release(id);
			model[i].clear();
			break;
		case 5:
		case 6: {
			if (!model[i].empty() && heap.top(id) >= -1000 && heap.top(id) <= 1000) {
				v = heap.top(id);
				heap.add_to_all(id, heap.top(id));
			} else
				heap.add_to_all(id, v);
			std::multiset<std::int64_t> shifted;
			for (auto x : model[i]) shifted.insert(x + v);
			model[i] = std::move(shifted);
			break;
		}
		case 7: {
			H copy(heap);
			H moved(std::move(copy));
			fuzz::moved_from(copy, [](auto const &h) { REQUIRE(h.heap_count() == 0); }, [](auto const &) {});
			copy = heap;
			heap = std::move(copy);
			REQUIRE(contents(moved) == contents(heap));
			break;
		}
		}
		auto all = contents(heap);
		for (std::size_t k = 0; k < 4; ++k) {
			REQUIRE(heap.size(static_cast<atl::uint32>(k)) == model[k].size());
			REQUIRE(all[k] == std::vector<std::int64_t>(model[k].begin(), model[k].end()));
		}
	},
				   600);
}

TEST_CASE("meldable forest move-only elements and reentrant comparator", "[meldable_heap_forest_fuzz]") {
	atl::meldable_heap_forest<std::unique_ptr<int>, indirect_order> owned(2);
	for (int i = 0; i < 20; ++i) owned.emplace(static_cast<atl::uint32>(i % 2), std::make_unique<int>(i));
	owned.meld(0, 1);
	for (int i = 19; i >= 0; --i) {
		REQUIRE(*owned.top(0) == i);
		REQUIRE(*owned.pop(0) == i);
	}
	using H = atl::meldable_heap_forest<int, std::function<bool(int, int)>>;
	H *observed = nullptr;
	auto compare = fuzz::reentrant_callback([&] { return observed ? std::pair(observed->size(0), observed->heap_count()) : std::pair(std::size_t(0), std::size_t(0)); }, std::less<>{});
	H heap(2, compare);
	observed = &heap;
	for (int i = 0; i < 20; ++i) heap.push(static_cast<atl::uint32>(i % 2), i);
	heap.meld(0, 1);
	for (int i = 19; i >= 0; --i) REQUIRE(heap.pop(0) == i);
}

TEST_CASE("meldable forest allocation sweeps and copy assignment regression", "[meldable_heap_forest_fuzz]") {
	using H = atl::addressable_meldable_heap_forest<int>;
	for (int operation = 0; operation < 7; ++operation) {
		INFO("operation=" << operation);
		fuzz::allocation_sweep([] { H a(1); a.push(0, -1); H b(5); for (int i = 0; i < 32; ++i) b.push(static_cast<atl::uint32>(i % 5), i); return std::pair(std::move(a), std::move(b)); }, [&](auto &s) {
			switch (operation) {
			case 0: s.first = s.second; break;
			case 1: { H copy(s.second); s.first = std::move(copy); break; }
			case 2: s.first.reserve(128); break;
			case 3: s.first.add_heap(); break;
			case 4: s.first.push(0, 42); break;
			case 5: s.first.emplace(0, 42); break;
			case 6: { H constructed(64); s.first = std::move(constructed); break; }
			} }, [&](auto &s, bool failed) {
			if (failed && operation <= 1) { REQUIRE(s.first.heap_count() == 1); REQUIRE(s.first.size(0) == 1); REQUIRE(s.first.top(0) == -1); }
			auto model = contents(s.first); REQUIRE(model.size() == s.first.heap_count());
			s.first.push(0, 100); model[0].insert(model[0].begin(), 100); REQUIRE(contents(s.first) == model);
			REQUIRE(s.first.pop(0) == 100); model[0].erase(model[0].begin()); REQUIRE(contents(s.first) == model);
			s.first.release(0); REQUIRE(s.first.empty(0));
			REQUIRE(s.second.heap_count() == 5); REQUIRE(s.second.size(0) == 7); });
	}
}

TEST_CASE("meldable forest allocating elements and recycled slots", "[meldable_heap_forest_fuzz]") {
	using H = atl::addressable_meldable_heap_forest<std::string>;
	for (int operation = 0; operation < 5; ++operation) {
		fuzz::allocation_sweep([] { H h(2); auto handle = h.push(0, std::string(100, 'a')); return std::pair(std::move(h), handle); }, [&](auto &s) {
			auto &[h, handle] = s;
			if (operation == 0) h.push(0, h.top(0));
			if (operation == 1) h.emplace(0, h.top(0));
			if (operation == 2) { h.release(0); h.emplace(0, 100, 'z'); }
			if (operation == 3) h.promote(0, handle, std::string(100, 'z'));
			if (operation == 4) { H copy(h); h = std::move(copy); } }, [](auto &s, bool) { auto model = contents(s.first); s.first.push(1, std::string(100, 'r')); model[1].push_back(std::string(100, 'r')); REQUIRE(contents(s.first) == model); s.first.meld(0, 1); model[0].push_back(model[1][0]); std::ranges::sort(model[0], std::greater<>{}); REQUIRE(contents(s.first)[0] == model[0]); });
	}
}

TEST_CASE("meldable forest lazy allocation operations", "[meldable_heap_forest_fuzz]") {
	using H = atl::meldable_heap_forest<int, std::less<>, int>;
	for (int operation = 0; operation < 6; ++operation) {
		fuzz::allocation_sweep([] { H a(1, std::less<>{}, 0); a.push(0, -1); H b(5, std::less<>{}, 0); for (int i = 0; i < 32; ++i) b.emplace(0, i); b.add_to_all(0, 3); return std::pair(std::move(a), std::move(b)); }, [&](auto &s) {
			switch (operation) {
			case 0: s.first = s.second; break;
			case 1: { H copy(s.second); s.first = std::move(copy); break; }
			case 2: s.first.reserve(128); break;
			case 3: s.first.add_heap(); break;
			case 4: s.first.emplace(0, s.first.top(0)); break;
			case 5: s.first = H(128, std::less<>{}, 0, atl::shift_by_addition{}, atl::compose_by_addition{}); break;
			} }, [&](auto &s, bool failed) {
			if (failed && operation <= 1) { REQUIRE(s.first.heap_count() == 1); REQUIRE(s.first.top(0) == -1); }
			auto model = contents(s.first);
			s.first.add_to_all(0, 1); for (auto &v : model[0]) ++v; REQUIRE(contents(s.first) == model);
			s.first.push(0, 100); model[0].insert(model[0].begin(), 100); REQUIRE(contents(s.first) == model);
			s.first.release(0); REQUIRE(s.first.empty(0)); });
	}
}

namespace {
	/** @brief An aggregate mapping with configuration: the short constructor must value-initialize it. */
	struct configured_shift {
		bool doubles;

		constexpr int operator()(int shift, int value) const { return value + shift * (doubles ? 2 : 1); }
	};
}

TEST_CASE("meldable forest short constructor value-initializes its callables", "[meldable_heap_forest_fuzz][regression]") {
	// Constant evaluation rejects a read of an indeterminate member.
	constexpr int top = [] {
		atl::meldable_heap_forest<int, std::less<>, int, configured_shift> forest(1);
		forest.push(0, 10);
		forest.add_to_all(0, 3);
		return forest.top(0);
	}();
	STATIC_REQUIRE(top == 13);
}
