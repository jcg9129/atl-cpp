#include <atl/ds/radix_heap.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <vector>
#include "../container_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::container_fuzz;

	static_assert(!std::is_copy_assignable_v<atl::radix_heap<unsigned, std::unique_ptr<int>>>);

	template<typename H>
	auto contents(H heap) {
		std::vector<typename H::entry_type> result;
		auto const count = heap.size();
		for (std::size_t i = 0; i < count; ++i) {
			REQUIRE(!heap.empty());
			auto const top_key = heap.top().first;
			auto entry = heap.pop();
			REQUIRE(entry.first == top_key);
			if (!result.empty()) REQUIRE(result.back().first <= entry.first);
			result.push_back(std::move(entry));
			REQUIRE(heap.size() == count - i - 1);
		}
		REQUIRE(heap.empty());
		std::ranges::sort(result);
		return result;
	}

	template<typename H, typename M>
	void check(H const &heap, M const &model) {
		REQUIRE(heap.size() == model.size());
		REQUIRE(heap.empty() == model.empty());
		if (!model.empty()) REQUIRE(heap.top().first == model.begin()->first);
		REQUIRE(contents(heap) == std::vector<typename H::entry_type>(model.begin(), model.end()));
	}

	template<typename Key, typename T>
	void timeline() {
		using H = atl::radix_heap<Key, T>;
		H heap;
		std::multiset<typename H::entry_type> model;
		Key lower = Key(0), highest = Key(0);
		fuzz::sequence([&](auto &random, auto) {
			if (model.size() > 48 || lower > Key(10000)) {
				heap.clear();
				model.clear();
				lower = highest = Key(0);
			}
			auto const key = static_cast<Key>(lower + static_cast<Key>(random() % 129));
			auto v = value<T>(random());
			switch (pick(random, 12)) {
			case 0:
			case 1:
			case 2:
				heap.push(key, v);
				model.emplace(key, v);
				highest = (std::max)(highest, key);
				break;
			case 3:
				if (!model.empty()) {
					auto const entry = heap.pop();
					REQUIRE(entry.first == model.begin()->first);
					auto found = model.find(entry);
					REQUIRE(found != model.end());
					model.erase(found);
					lower = entry.first;
				}
				break;
			case 4:
				if (!model.empty()) {
					auto const entry = heap.top();
					heap.push(entry.first, heap.top().second);
					model.insert(entry);
				}
				break;
			case 5:
				heap.clear();
				model.clear();
				lower = highest = Key(0);
				break;
			case 6:
				heap.reset(pick(random, 50));
				model.clear();
				lower = highest = Key(0);
				break;
			case 7: {
				H copy(heap);
				check(copy, model);
				copy = *std::addressof(copy);
				check(copy, model);
				H assigned;
				assigned.push(Key(0), v);
				assigned = heap;
				check(assigned, model);
				break;
			}
			case 8: {
				H moved(std::move(heap));
				fuzz::moved_from(heap, [](auto const &h) { REQUIRE(h.empty()); });
				heap.push(Key(0), v);
				heap = std::move(moved);
				fuzz::moved_from(moved, [](auto const &h) { REQUIRE(h.empty()); });
				moved.push(Key(0), v);
				REQUIRE(moved.pop().first == Key(0));
				break;
			}
			case 9: {
				H other;
				other.push(Key(0), v);
				std::swap(heap, other);
				REQUIRE(heap.pop().first == Key(0));
				std::swap(heap, other);
				std::swap(heap, heap);
				break;
			}
			case 10:
				heap = std::move(*std::addressof(heap));
				fuzz::moved_from(heap, [](auto const &h) { REQUIRE(h.empty()); });
				model.clear();
				lower = highest = Key(0);
				break;
			case 11: {
				// Record exactly which rejected entries pop_valid visits: it can also
				// reject non-minima during redistribution, and can revisit survivors.
				auto accepts = fuzz::reentrant_callback([&] { return std::pair(heap.size(), heap.empty()); }, [&](auto const &entry) {
					bool const keep = static_cast<std::int64_t>(entry.first) % 3 != 0;
					if (!keep) { auto found = model.find(entry); REQUIRE(found != model.end()); model.erase(found); }
					return keep; });
				auto result = heap.pop_valid(accepts);
				if (result) {
					REQUIRE(!model.empty());
					REQUIRE(result->first == model.begin()->first);
					auto found = model.find(*result);
					REQUIRE(found != model.end());
					model.erase(found);
				} else
					REQUIRE(model.empty());
				lower = highest; // conservative bound after filtered discards
				break;
			}
			}
			check(heap, model);
		});
	}
}

TEST_CASE("radix heap monotone differential timelines", "[radix_heap_fuzz]") {
	timeline<std::uint32_t, int>();
	timeline<std::int64_t, std::string>();
	timeline<double, explicit_default>();
}

TEST_CASE("radix heap domain boundaries and move-only payloads", "[radix_heap_fuzz]") {
	auto run = []<typename K>() {
		atl::radix_heap<K, std::unique_ptr<int>> heap;
		std::vector<K> keys{(std::numeric_limits<K>::lowest)(), K(0), K(1), (std::numeric_limits<K>::max)()};
		if constexpr (std::floating_point<K>) {
			keys.push_back(-std::numeric_limits<K>::infinity());
			keys.push_back(std::numeric_limits<K>::infinity());
			keys.push_back(K(-0.0));
		}
		for (auto key : keys) heap.push(key, std::make_unique<int>(7));
		std::ranges::sort(keys);
		for (auto key : keys) {
			REQUIRE(heap.top().first == key);
			auto e = heap.pop_valid([](auto const &) { return true; });
			REQUIRE(e);
			REQUIRE(e->first == key);
			REQUIRE(*e->second == 7);
		}
		REQUIRE(heap.empty());
		heap.clear();
		heap.push(K(0), std::make_unique<int>(9));
		auto moved = std::move(heap);
		fuzz::moved_from(heap, [](auto const &h) { REQUIRE(h.empty()); });
		heap.push((std::numeric_limits<K>::lowest)(), std::make_unique<int>(3));
		REQUIRE(*heap.pop().second == 3);
		auto extracted = moved.pop_valid([](auto const &) { return true; });
		REQUIRE(extracted);
		REQUIRE(*extracted->second == 9);
	};
	run.template operator()<std::uint8_t>();
	run.template operator()<std::int8_t>();
	run.template operator()<std::uint64_t>();
	run.template operator()<float>();
	run.template operator()<double>();
}

TEST_CASE("radix heap allocation sweeps and redistribution regression", "[radix_heap_fuzz]") {
	using H = atl::radix_heap<unsigned, int>;
	for (int operation = 0; operation < 7; ++operation) {
		INFO("operation=" << operation);
		fuzz::allocation_sweep([] {
			H a; a.push(0, -1);
			H b; for (unsigned key : {8u, 9u, 10u, 12u, 15u, 16u, 31u, 64u}) b.push(key, static_cast<int>(key));
			return std::pair(std::move(a), std::move(b)); }, [&](auto &s) {
			switch (operation) {
			case 0: s.first = s.second; break;
			case 1: { H copy(s.second); s.first = std::move(copy); break; }
			case 2: s.first.push(32, 32); break;
			case 3: s.second.pop(); break;
			case 4: s.second.pop_valid([](auto const &) { return true; }); break;
			case 5: s.second.pop_valid([](auto const &e) { return e.second % 3 != 0; }); break;
			case 6: s.second.pop_valid([](auto const &) { return false; }); break;
			} }, [&](auto &s, bool failed) {
			if (failed && operation <= 1) { REQUIRE(s.first.size() == 1); REQUIRE(s.first.top() == std::pair(0u, -1)); }
			for (auto *heap : {&s.first, &s.second}) {
				auto entries = contents(*heap);
				std::multiset<H::entry_type> model(entries.begin(), entries.end()); check(*heap, model);
				heap->push(1000, 1000); model.emplace(1000, 1000); check(*heap, model);
				auto entry = heap->pop(); auto found = model.find(entry); REQUIRE(found != model.end()); model.erase(found); check(*heap, model);
				heap->clear(); heap->push(0, 42); REQUIRE(heap->pop() == std::pair(0u, 42));
			} });
	}
}

TEST_CASE("radix heap allocating payload operations recover", "[radix_heap_fuzz]") {
	using H = atl::radix_heap<unsigned, std::string>;
	for (int operation = 0; operation < 4; ++operation) {
		fuzz::allocation_sweep([] { H h; h.push(8, std::string(100, 'a')); h.push(9, std::string(100, 'b')); return h; }, [&](auto &h) {
			if (operation == 0) h.push(8, h.top().second);
			if (operation == 1) { H copy(h); h = std::move(copy); }
			if (operation == 2) h.pop();
			if (operation == 3) h.pop_valid([](auto const &) { return true; }); }, [](auto &h, bool) { auto entries = contents(h); std::multiset<H::entry_type> model(entries.begin(), entries.end()); check(h, model); h.push(100, std::string(100, 'z')); model.emplace(100, std::string(100, 'z')); check(h, model); });
	}
}

TEST_CASE("radix heap failed redistribution keeps every accepted entry", "[radix_heap_fuzz][regression]") {
	using H = atl::radix_heap<unsigned, int>;
	for (int mode = 0; mode < 3; ++mode) {
		INFO("mode=" << mode);
		fuzz::allocation_sweep([] { H h; h.push(8, 8); h.push(9, 9); h.push(10, 10); return h; }, [&](auto &h) {
			if (mode == 0) (void)h.pop();
			else if (mode == 1) (void)h.pop_valid([](auto const &) { return true; });
			else (void)h.pop_valid([](auto const &e) { return e.first != 9; }); }, [&](auto &h, bool failed) {
			auto entries = contents(h);
			std::sort(entries.begin(), entries.end());
			if (!failed) {
				REQUIRE(h.size() == (mode == 2 ? 1u : 2u)); // mode 2 also discards the rejected key 9
			} else if (mode < 2) {
				// The queue is unchanged, including its insertion bound.
				REQUIRE(entries == std::vector<H::entry_type>{{8, 8}, {9, 9}, {10, 10}});
			} else {
				// Only the rejected entry may already be gone.
				REQUIRE(std::ranges::binary_search(entries, H::entry_type{8, 8}));
				REQUIRE(std::ranges::binary_search(entries, H::entry_type{10, 10}));
			}
			REQUIRE(entries.size() == h.size());
			std::multiset<H::entry_type> model(entries.begin(), entries.end());
			check(h, model);
			h.push(20, 20);
			model.emplace(20, 20);
			check(h, model);
			while (!h.empty()) {
				auto entry = h.pop();
				REQUIRE(entry == *model.begin());
				model.erase(model.begin());
			} });
	}
}
