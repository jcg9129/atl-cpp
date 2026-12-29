#include <atl/ds/persistent_adapters.hpp>
#include <atl/ds/persistent_vector.hpp>
#include <deque>
#include <map>
#include <typeinfo>
#include "../persistent_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::persistent_fuzz;

	template<typename S>
	inline constexpr bool is_deque = requires(S const &s) { s.capacity(); };

	template<typename S, typename T>
	void adapter_check(S const &actual, std::deque<T> const &expected) {
		REQUIRE(actual.size() == expected.size());
		REQUIRE(actual.empty() == expected.empty());
		if constexpr (is_deque<S>) {
			REQUIRE(actual.size() <= actual.capacity());
			check(actual, std::vector<T>(expected.begin(), expected.end()));
		} else {
			// Check every queued element through the public FIFO interface.
			S cursor(actual);
			for (auto const &x : expected) {
				REQUIRE(cursor.front() == x);
				REQUIRE(cursor.back() == expected.back());
				cursor = std::move(cursor).pop();
			}
			REQUIRE(cursor.empty());
		}
	}

	template<typename S>
	S make_adapter(std::size_t capacity = 17) {
		if constexpr (is_deque<S>)
			return S(capacity);
		else
			return S{};
	}

	template<typename S, typename T, bool Linear = false>
	void adapter_history() {
		auto verify = [](S const &s, auto const &m) { adapter_check(s, m); };
		branching_history<Linear>(make_adapter<S>(), make_adapter<S>(), std::deque<T>{}, [](S const &left, S &right, S const &, S const &, auto &expected, auto const &, auto &random, std::uint64_t) {
				auto op = random() % (is_deque<S> ? 8 : 4);
				if (expected.empty()) op = 0;
				if constexpr (is_deque<S>) if (expected.size() == left.capacity()) op = 6 + random() % 2;
				auto payload = value<T>(random());
				auto edit = [&](auto &&active) -> S {
					if constexpr (is_deque<S>) {
						switch (op) {
						case 0: return std::forward<decltype(active)>(active).push_back(payload);
						case 1: return std::forward<decltype(active)>(active).push_front(payload);
						case 2: return std::forward<decltype(active)>(active).emplace_back(active.front());
						case 3: return std::forward<decltype(active)>(active).emplace_front(active.back());
						case 4: return std::forward<decltype(active)>(active).push_back(active.front());
						case 5: return std::forward<decltype(active)>(active).push_front(active.back());
						case 6: return std::forward<decltype(active)>(active).pop_back();
						default: return std::forward<decltype(active)>(active).pop_front();
						}
					} else {
						switch (op) {
						case 0: return std::forward<decltype(active)>(active).push(payload);
						case 1: return std::forward<decltype(active)>(active).emplace(active.back());
						case 2: return std::forward<decltype(active)>(active).push(active.front());
						default: return std::forward<decltype(active)>(active).pop();
						}
					}
				};
				auto copied = edit(left);
				auto consumed = edit(std::move(right));
				fuzz::moved_from(right, [](S const &s) { REQUIRE(s.size() == 0); });
				// Reuse a source whose backing capacity may have moved away.
				right = make_adapter<S>();
				if constexpr (is_deque<S>) right = std::move(right).push_back(payload);
				else right = std::move(right).push(payload);
				adapter_check(right, std::deque<T>{payload});
				if constexpr (is_deque<S>) {
					if (op == 0) expected.push_back(payload);
					else if (op == 1) expected.push_front(payload);
					else if (op == 2 || op == 4) expected.push_back(expected.front());
					else if (op == 3 || op == 5) expected.push_front(expected.back());
					else if (op == 6) expected.pop_back();
					else expected.pop_front();
				} else {
					if (op == 0) expected.push_back(payload);
					else if (op == 1) expected.push_back(expected.back());
					else if (op == 2) expected.push_back(expected.front());
					else expected.pop_front();
				}
				return std::pair(std::move(copied), std::move(consumed)); }, verify);
		if constexpr (is_deque<S>) {
			for (std::size_t capacity : {1u, 2u, 3u, 17u, 33u}) {
				S wrapped(capacity);
				std::deque<T> expected;
				for (std::size_t i = 0; i < capacity; ++i) {
					wrapped = std::move(wrapped).push_back(value<T>(i));
					expected.push_back(value<T>(i));
				}
				for (std::size_t i = 0; i < capacity * 3; ++i) {
					wrapped = std::move(wrapped).pop_front().push_back(value<T>(100 + i));
					expected.pop_front();
					expected.push_back(value<T>(100 + i));
					verify(wrapped, expected);
				}
				for (std::size_t i = 0; i < capacity * 3; ++i) {
					wrapped = std::move(wrapped).pop_back().push_front(value<T>(200 + i));
					expected.pop_back();
					expected.push_front(value<T>(200 + i));
					verify(wrapped, expected);
				}
				if constexpr (has_reserve<S>) {
					wrapped.reserve(0);
					wrapped.reserve(7);
				}
				verify(wrapped, expected);
			}
		}
	}

	template<typename S, typename T>
	void adapter_allocations() {
		struct state {
			S source, backup;
			std::optional<S> output;
		};

		std::deque<T> expected;
		for (std::size_t i = 0; i < 13; ++i) expected.push_back(value<T>(i));
		bool failed_push[4]{};
		// Change retained arena history without changing the live model. In particular,
		// semi-persistent backings must reach both empty and full modification boxes.
		for (unsigned preparation = 0; preparation < (std::same_as<T, int> ? 32u : 4u); ++preparation) {
			for (bool retry : {false, true}) {
				for (bool consumes : {false, true}) {
					for (unsigned op = 0; op < 12; ++op) {
						if (op == 6 && !has_reserve<S>) continue;
						INFO("adapter allocation operation=" << op << " consuming=" << consumes << " retry=" << retry << " preparation=" << preparation);
						auto edit = [&](auto &&s) -> S {
							if constexpr (is_deque<S>) {
								switch (op) {
								case 0:
									return std::forward<decltype(s)>(s).push_back(s.front());
								case 1:
									return std::forward<decltype(s)>(s).push_front(s.back());
								case 2:
									return std::forward<decltype(s)>(s).emplace_back(s.front());
								case 3:
									return std::forward<decltype(s)>(s).emplace_front(s.back());
								case 4:
									return std::forward<decltype(s)>(s).pop_back();
								default:
									return std::forward<decltype(s)>(s).pop_front();
								}
							} else {
								if (op < 2) return std::forward<decltype(s)>(s).push(s.front());
								if (op < 4) return std::forward<decltype(s)>(s).emplace(s.front());
								return std::forward<decltype(s)>(s).pop();
							}
						};
						auto edited = expected;
						if constexpr (is_deque<S>) {
							if (op == 0 || op == 2)
								edited.push_back(expected.front());
							else if (op == 1 || op == 3)
								edited.push_front(expected.back());
							else if (op == 4)
								edited.pop_back();
							else
								edited.pop_front();
						} else {
							if (op < 4)
								edited.push_back(expected.front());
							else
								edited.pop_front();
						}
						auto failures = fuzz::allocation_sweep([&] {
						auto s = make_adapter<S>();
						for (unsigned i = 0; i < preparation; ++i) {
							if constexpr (is_deque<S>) s = std::move(s).push_front(value<T>(i)).pop_front();
							else s = std::move(s).push(value<T>(i)).pop();
						}
						for (auto const &x : expected) {
							if constexpr (is_deque<S>) s = std::move(s).push_back(x);
							else s = std::move(s).push(x);
						}
						return state{s, s, std::nullopt}; }, [&](auto &s) {
						if (op == 6) { if constexpr (has_reserve<S>) s.source.reserve(512); }
						else if (op == 7) s.output.emplace();
						else if (op == 8) s.output.emplace(make_adapter<S>());
						else if (op == 9) s.output.emplace(s.source);
						else if (op == 10) s.source = s.backup;
						else if (op == 11) s.source = *std::addressof(s.source);
						else if (consumes) s.output.emplace(edit(std::move(s.source)));
						else s.output.emplace(edit(std::as_const(s.source))); }, [&](auto &s, bool failed) {
						adapter_check(s.backup, expected);
						if (!consumes || op >= 6) adapter_check(s.source, expected);
						else if (!failed || s.source.empty()) empty_source(s.source);
						else adapter_check(s.source, expected);
						if (!failed && op < 6) adapter_check(*s.output, edited);
						if (!failed && (op == 7 || op == 8)) adapter_check(*s.output, std::deque<T>{});
						if (!failed && op == 9) adapter_check(*s.output, expected);
						if (failed) {
							// Separate sweep histories permit each continuation on linear-only
							// backings: a successful retry advances their latest timestamp.
							if (retry && op < 6) adapter_check(edit(std::as_const(s.backup)), edited);
							else {
								if (retry && op == 6) { if constexpr (has_reserve<S>) s.backup.reserve(512); }
								auto different = expected;
								different.push_back(value<T>(999));
								if constexpr (is_deque<S>) adapter_check(s.backup.push_back(value<T>(999)), different);
								else adapter_check(s.backup.push(value<T>(999)), different);
							}
							adapter_check(s.backup, expected);
						} });
						if (op < 4 && failures > 0) failed_push[op] = true;
					}
				}
			}
		}
		for (unsigned op = 0; op < 4; ++op) {
			INFO("adapter=" << typeid(S).name() << " push/emplace overload=" << op);
			REQUIRE(failed_push[op]);
		}
	}

	template<typename T>
	void backings() {
		adapter_history<atl::persistent_queue<T>, T>();
		adapter_history<atl::persistent_deque<T>, T>();
		adapter_history<atl::persistent_deque<T, atl::persistent_array<T, 4>>, T>();
		adapter_history<atl::persistent_deque<T, atl::semi_persistent_array<T, 4>>, T, true>();
		adapter_history<atl::persistent_deque<T, atl::persistent_vector<T, 4>>, T>();
		adapter_history<atl::persistent_deque<T, atl::semi_persistent_vector<T, 4>>, T, true>();
		adapter_history<atl::persistent_deque<T, atl::persistent_list<T>>, T>();
	}
}

TEST_CASE("persistent adapters differential histories for every library backing", "[persistent_adapters][fuzz]") {
	backings<int>();
	backings<std::string>();
	backings<explicit_default>();
}

TEST_CASE("persistent adapters allocation failures continue old histories", "[persistent_adapters][fuzz]") {
	adapter_allocations<atl::persistent_queue<int>, int>();
	adapter_allocations<atl::persistent_queue<std::string>, std::string>();
	adapter_allocations<atl::persistent_deque<int>, int>();
	adapter_allocations<atl::persistent_deque<std::string>, std::string>();
	adapter_allocations<atl::persistent_deque<int, atl::semi_persistent_array<int, 4>>, int>();
	adapter_allocations<atl::persistent_deque<int, atl::persistent_vector<int, 4>>, int>();
	adapter_allocations<atl::persistent_deque<int, atl::semi_persistent_vector<int, 4>>, int>();
	adapter_allocations<atl::persistent_deque<int, atl::persistent_list<int>>, int>();
}

namespace {
	// A sparse persistent backing makes a ring near SIZE_MAX cheap, including on
	// 32-bit hosts. References belong to the shared storage, as the concept requires.
	struct sparse_backing {
		std::size_t count = 0;
		std::shared_ptr<std::map<std::size_t, int>> slots = std::make_shared<std::map<std::size_t, int>>();

		explicit sparse_backing(std::size_t n) : count(n) {}

		std::size_t size() const { return count; }

		int const &operator[](std::size_t i) const { return slots->at(i); }

		sparse_backing set(std::size_t i, int x) const {
			auto result = *this;
			result.slots = std::make_shared<std::map<std::size_t, int>>(*slots);
			(*result.slots)[i] = x;
			return result;
		}
	};
}

TEST_CASE("persistent deque ring indices stay correct near SIZE_MAX", "[persistent_adapters][fuzz]") {
	using S = atl::persistent_deque<int, sparse_backing>;
	auto const cap = (std::numeric_limits<std::size_t>::max)() - 3;
	S deque(cap);
	deque = deque.push_front(2).push_front(1).push_back(3).push_back(4);
	adapter_check(deque, std::deque{1, 2, 3, 4});
	REQUIRE(deque.capacity() == cap);
	auto old = deque;
	deque = std::move(deque).pop_front().pop_front().push_back(5).push_front(6);
	adapter_check(deque, std::deque{6, 3, 4, 5});
	adapter_check(old, std::deque{1, 2, 3, 4});
}

TEST_CASE("persistent queue long histories retain popped prefixes while branching", "[persistent_adapters][fuzz]") {
	using S = atl::persistent_queue<std::string>;
	S queue;
	std::deque<std::string> expected;
	std::vector<S> versions;
	std::vector<std::deque<std::string>> models;
	for (std::size_t step = 0; step < 100; ++step) {
		queue = std::move(queue).emplace(48 + step % 5, static_cast<char>('a' + step % 26));
		expected.emplace_back(48 + step % 5, static_cast<char>('a' + step % 26));
		if (step % 3 == 0) {
			queue = std::move(queue).pop();
			expected.pop_front();
		}
		versions.push_back(queue);
		models.push_back(expected);
		adapter_check(queue, expected);
	}
	for (std::size_t i = 0; i < versions.size(); i += 7) {
		auto branch = versions[i].emplace(versions[i].empty() ? std::string(48, 'z') : versions[i].front());
		auto model = models[i];
		model.push_back(model.empty() ? std::string(48, 'z') : model.front());
		adapter_check(branch, model);
		adapter_check(versions[i], models[i]);
	}
	while (!expected.empty()) {
		queue = std::move(queue).pop();
		expected.pop_front();
		adapter_check(queue, expected);
	}
	queue = std::move(queue).emplace(73, 'x');
	adapter_check(queue, std::deque{std::string(73, 'x')});
}

namespace {
	template<typename Backing, bool Linear = false>
	void wrapped_aliases() {
		using S = atl::persistent_deque<std::string, Backing>;
		S deque(3);
		std::deque<std::string> expected;
		std::vector<S> versions;
		std::vector<std::deque<std::string>> models;
		for (unsigned step = 0; step < 40; ++step) {
			if (expected.size() == 3) {
				if (step % 2 == 0) {
					deque = std::move(deque).pop_front();
					expected.pop_front();
				} else {
					deque = std::move(deque).pop_back();
					expected.pop_back();
				}
			}
			if (step % 4 == 0) {
				deque = deque.emplace_front(57, 'a');
				expected.emplace_front(57, 'a');
			} else if (step % 4 == 1) {
				deque = std::move(deque).emplace_back(61, 'b');
				expected.emplace_back(61, 'b');
			} else if (step % 4 == 2) {
				deque = deque.push_back(deque.front());
				expected.push_back(expected.front());
			} else {
				deque = std::move(deque).push_front(deque.back());
				expected.push_front(expected.back());
			}
			versions.push_back(deque);
			models.push_back(expected);
			for (std::size_t i = 0; i < versions.size(); ++i) adapter_check(versions[i], models[i]);
		}
		// Linear backings may read history; their next update must use the latest version.
		if constexpr (!Linear) {
			for (std::size_t i = 3; i < versions.size(); i += 5) {
				auto branch = versions[i].pop_front().emplace_back(67, 'c');
				auto model = models[i];
				model.pop_front();
				model.emplace_back(67, 'c');
				adapter_check(branch, model);
				adapter_check(versions[i], models[i]);
			}
		}
	}
}

TEST_CASE("persistent deque wrapped aliases and variadic emplacement keep old versions", "[persistent_adapters][fuzz]") {
	wrapped_aliases<atl::persistent_array<std::string>>();
	wrapped_aliases<atl::semi_persistent_array<std::string, 4>, true>();
	wrapped_aliases<atl::persistent_vector<std::string, 4>>();
	wrapped_aliases<atl::semi_persistent_vector<std::string, 4>, true>();
	wrapped_aliases<atl::persistent_list<std::string>>();
}

namespace {
	/** @brief A backing whose consuming `set` is unavailable: pushes call it, so the concept must reject it. */
	struct lvalue_only_backing {
		std::vector<int> values;

		explicit lvalue_only_backing(std::size_t n) : values(n) {}

		std::size_t size() const noexcept { return values.size(); }

		int const &operator[](std::size_t i) const { return values[i]; }

		lvalue_only_backing set(std::size_t i, int x) const & {
			auto result = *this;
			result.values[i] = x;
			return result;
		}

		lvalue_only_backing set(std::size_t, int) && = delete;
	};

	static_assert(!atl::detail::persistent_ring_backing<lvalue_only_backing, int>);
	static_assert(atl::detail::persistent_ring_backing<atl::persistent_array<int>, int>);
}
