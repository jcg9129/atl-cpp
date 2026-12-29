#include <atl/ds/indexed_d_ary_heap.hpp>
#include <cstdint>
#include <map>
#include "../container_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::container_fuzz;

	static_assert(!std::is_copy_assignable_v<atl::indexed_d_ary_heap<std::unique_ptr<int>, 4, indirect_order>>);

	template<typename H>
	auto model_of(H const &heap) {
		std::map<atl::uint32, typename H::key_type> model;
		for (auto const &[key, id] : drain(heap)) REQUIRE(model.emplace(id, key).second);
		return model;
	}

	template<typename H, typename M>
	void check(H const &heap, M const &model, std::size_t domain) {
		REQUIRE(heap.size() == model.size());
		REQUIRE(heap.empty() == model.empty());
		for (std::size_t i = 0; i < domain; ++i) {
			auto const id = static_cast<atl::uint32>(i);
			REQUIRE(heap.contains(id) == model.contains(id));
			if (model.contains(id)) REQUIRE(heap.key(id) == model.at(id));
		}
		auto entries = drain(heap);
		M seen;
		for (std::size_t i = 0; i < entries.size(); ++i) {
			auto const &[key, id] = entries[i];
			REQUIRE(seen.emplace(id, key).second);
			if (i) REQUIRE(!heap.key_comp()(key, entries[i - 1].first));
		}
		REQUIRE(seen == model);
	}

	template<typename T, std::size_t Arity>
	void timeline(bool reverse) {
		using H = atl::indexed_d_ary_heap<T, Arity, order>;
		H heap(32, order{reverse}), other(32, order{!reverse});
		std::map<atl::uint32, T> model;
		std::size_t domain = 32;
		fuzz::sequence([&](auto &random, auto) {
			auto const id = static_cast<atl::uint32>(pick(random, domain));
			auto key = value<T>(random());
			switch (pick(random, 12)) {
			case 0:
			case 1:
			case 2:
				heap.push(key, id);
				if (!model.contains(id) || heap.key_comp()(key, model.at(id))) model.insert_or_assign(id, key);
				break;
			case 3:
				if (!model.empty()) {
					auto const entry = heap.top();
					REQUIRE(entry.first == model.at(entry.second));
					REQUIRE(heap.pop() == entry);
					model.erase(entry.second);
				}
				break;
			case 4:
				if (!model.empty()) {
					auto saved = heap.top().first;
					heap.push(heap.top().first, id);
					if (!model.contains(id) || heap.key_comp()(saved, model.at(id))) model.insert_or_assign(id, saved);
				}
				break;
			case 5:
				heap.clear();
				model.clear();
				break;
			case 6:
				domain = 1 + pick(random, 48);
				heap.reset(domain);
				model.clear();
				break;
			case 7: {
				H copy(heap);
				check(copy, model, domain);
				copy = *std::addressof(copy);
				check(copy, model, domain);
				other = heap;
				check(other, model, domain);
				break;
			}
			case 8: {
				H moved(std::move(heap));
				fuzz::moved_from(heap, [](auto const &h) { REQUIRE(h.empty()); });
				heap.reset(domain);
				heap.push(value<T>(1), 0);
				heap = std::move(moved);
				fuzz::moved_from(moved, [](auto const &h) { REQUIRE(h.empty()); });
				break;
			}
			case 9: {
				other.reset(domain);
				other.push(key, id);
				auto old = model_of(other);
				std::swap(heap, other);
				check(other, model, domain);
				model = std::move(old);
				break;
			}
			case 10:
				heap = std::move(*std::addressof(heap));
				model.clear();
				fuzz::moved_from(heap, [](auto const &h) { REQUIRE(h.empty()); });
				heap.reset(domain);
				break;
			case 11: {
				auto comp = H(heap).key_comp();
				REQUIRE(comp.reverse == heap.key_comp().reverse);
				std::swap(heap, heap);
				break;
			}
			}
			check(heap, model, domain);
		});
	}
}

TEST_CASE("indexed heap differential timelines", "[indexed_d_ary_heap_fuzz]") {
	timeline<int, 2>(false);
	timeline<int, 4>(true);
	timeline<std::string, 4>(false);
	timeline<explicit_default, 8>(true);
}

TEST_CASE("indexed heap move-only keys and reentrant comparator", "[indexed_d_ary_heap_fuzz]") {
	atl::indexed_d_ary_heap<std::unique_ptr<int>, 4, indirect_order> owned(16);
	for (atl::uint32 id = 0; id < 16; ++id) owned.push(std::make_unique<int>(16 - static_cast<int>(id)), id);
	owned.push(std::make_unique<int>(0), 0);
	for (int expected = 0; expected < 16; ++expected) {
		REQUIRE(*owned.top().first == expected);
		REQUIRE(*owned.pop().first == expected);
	}
	REQUIRE(owned.empty());

	using H = atl::indexed_d_ary_heap<int, 4, std::function<bool(int, int)>>;
	H *observed = nullptr;
	auto callback = fuzz::reentrant_callback([&] { return observed ? std::pair(observed->size(), observed->empty()) : std::pair(std::size_t(0), true); }, std::less<>{});
	H heap(32, callback);
	observed = &heap;
	for (atl::uint32 id = 0; id < 32; ++id) heap.push(32 - static_cast<int>(id), id);
	for (int expected = 1; expected <= 32; ++expected) REQUIRE(heap.pop().first == expected);
}

TEST_CASE("indexed heap allocation sweeps including transactional copy regression", "[indexed_d_ary_heap_fuzz]") {
	using H = atl::indexed_d_ary_heap<int>;
	for (int operation = 0; operation < 6; ++operation) {
		INFO("operation=" << operation);
		fuzz::allocation_sweep([] {
			H destination(2); destination.push(-1, 0);
			H source(40); for (atl::uint32 i = 0; i < 32; ++i) source.push(static_cast<int>(i), i);
			return std::pair(std::move(destination), std::move(source)); }, [&](auto &state) {
			switch (operation) {
			case 0: state.first = state.second; break;
			case 1: { H copy(state.second); state.first = std::move(copy); break; }
			case 2: state.first.push(-2, 1); break;
			case 3: state.first.reset(128); break;
			case 4: state.first.reset(2); break;
			case 5: { H constructed(128); state.first = std::move(constructed); break; }
			} }, [&](auto &state, bool failed) {
			auto &heap = state.first;
			if (failed && operation <= 1) { REQUIRE(heap.size() == 1); REQUIRE(heap.top() == std::pair(-1, atl::uint32(0))); }
			auto model = model_of(heap);
			// reset may change/lose its domain on allocation failure, so use only
			// known valid ids until a successful reset establishes the next domain.
			for (auto const &[id, key] : model) { REQUIRE(heap.contains(id)); REQUIRE(heap.key(id) == key); }
			heap.reset(40); model.clear();
			heap.push(-4, 3); model.emplace(3, -4); check(heap, model, 40);
			heap.push(-5, 3); model[3] = -5; check(heap, model, 40);
			REQUIRE(heap.pop() == std::pair(-5, atl::uint32(3))); REQUIRE(heap.empty());
			check(state.second, model_of(state.second), 40); });
	}
}

TEST_CASE("indexed heap allocating keys survive failed pushes and copies", "[indexed_d_ary_heap_fuzz]") {
	using H = atl::indexed_d_ary_heap<std::string>;
	for (int operation = 0; operation < 3; ++operation) {
		fuzz::allocation_sweep([] { H h(8); h.push(std::string(100, 'x'), 0); return h; }, [&](auto &h) {
			if (operation == 0) h.push(h.key(0), 1);
			if (operation == 1) { H copy(h); h = std::move(copy); }
			if (operation == 2) h.push(std::string(100, 'a'), 0); }, [](auto &h, bool) { auto model = model_of(h); check(h, model, 8); h.push(std::string(100, 'b'), 2); model[2] = std::string(100, 'b'); check(h, model, 8); });
	}
}

TEST_CASE("indexed heap dense update and extraction timelines", "[indexed_d_ary_heap_fuzz]") {
	using H = atl::indexed_d_ary_heap<int, 4, order>;
	H heap(64, order{true});
	std::map<atl::uint32, int> model;
	for (atl::uint32 id = 0; id < 64; ++id) {
		heap.push(static_cast<int>(id), id);
		model.emplace(id, static_cast<int>(id));
	}
	fuzz::sequence([&](auto &random, auto) {
		auto const id = static_cast<atl::uint32>(pick(random, 64));
		auto key = value<int>(random());
		if (random() % 3 != 0) {
			heap.push(key, id);
			if (!model.contains(id) || heap.key_comp()(key, model.at(id))) model.insert_or_assign(id, key);
		} else if (!model.empty()) {
			auto entry = heap.pop();
			REQUIRE(model.at(entry.second) == entry.first);
			model.erase(entry.second);
		}
		check(heap, model, 64);
	},
				   600);
}

TEST_CASE("indexed heap failed reset leaves no stale positions", "[indexed_d_ary_heap_fuzz][regression]") {
	using H = atl::indexed_d_ary_heap<int>;
	fuzz::allocation_sweep([] { H h(2); h.push(10, 0); h.push(20, 1); return h; }, [](H &h) { h.reset(10000); }, [](H &h, bool failed) {
		REQUIRE(h.empty());
		// The domain after a failed reset depends on the standard library (libc++ frees
		// the old table first), so only the documented recovery reset is used here.
		(void)failed;
		h.reset(2);
		REQUIRE(!h.contains(0));
		REQUIRE(!h.contains(1));
		h.push(5, 0);
		REQUIRE(h.top() == std::pair(5, std::uint32_t(0)));
		REQUIRE(h.size() == 1); });
}
