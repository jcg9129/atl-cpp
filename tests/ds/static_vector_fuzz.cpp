#include <atl/ds/static_vector.hpp>
#include <array>
#include <memory>
#include <span>
#include "../container_fuzz_support.hpp"
#include "../expect_abort.hpp"
#include "../strings/input_only.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::container_fuzz;

	struct no_default {
		explicit no_default(int) {}
	};

	template<typename T>
	inline constexpr bool accepts_static = requires { typename atl::static_vector<T, 4>; };
	static_assert(!accepts_static<std::unique_ptr<int>>);
	static_assert(!accepts_static<no_default>);

	template<typename T, std::size_t N>
	void check(atl::static_vector<T, N> &actual, std::vector<T> const &expected) {
		auto const &constant = actual;
		REQUIRE(actual.capacity() == N);
		REQUIRE(actual.size() == expected.size());
		REQUIRE(actual.empty() == expected.empty());
		REQUIRE(actual.begin() == actual.data());
		REQUIRE(constant.begin() == constant.data());
		REQUIRE(actual.end() == actual.data() + actual.size());
		REQUIRE(constant.end() == constant.data() + constant.size());
		if constexpr (N != 0) {
			REQUIRE(std::ranges::equal(actual, expected));
			REQUIRE(std::ranges::equal(constant, expected));
		} else {
			REQUIRE(actual.begin() == actual.end());
			REQUIRE(constant.begin() == constant.end());
		}
		for (std::size_t i = 0; i < expected.size(); ++i) {
			REQUIRE(actual[i] == expected[i]);
			REQUIRE(constant[i] == expected[i]);
			REQUIRE(std::addressof(actual[i]) == actual.data() + i);
		}
		if (!expected.empty()) {
			REQUIRE(actual.front() == expected.front());
			REQUIRE(constant.front() == expected.front());
			REQUIRE(actual.back() == expected.back());
			REQUIRE(constant.back() == expected.back());
		}
	}

	template<typename T, std::size_t N>
	void timeline() {
		using S = atl::static_vector<T, N>;
		std::array<S, 2> actual;
		std::array<std::vector<T>, 2> model;
		fuzz::sequence([&](auto &random, auto) {
			auto const which = pick(random, 2);
			auto &s = actual[which];
			auto &m = model[which];
			auto const count = pick(random, N + 1);
			auto v = value<T>(random());
			switch (pick(random, 19)) {
			case 0:
				if (m.size() < N) {
					s.push_back(v);
					m.push_back(v);
				}
				break;
			case 1:
				if (m.size() < N) {
					s.push_back(T(v));
					m.push_back(v);
				}
				break;
			case 2:
				if (m.size() < N) {
					s.emplace_back(v);
					m.emplace_back(v);
				}
				break;
			case 3:
				if (!m.empty()) {
					s.pop_back();
					m.pop_back();
				}
				break;
			case 4:
				s.resize(count);
				m.resize(count);
				break;
			case 5:
				s.resize(count, v);
				m.resize(count, v);
				break;
			case 6:
				s.clear();
				m.clear();
				break;
			case 7:
				if (!m.empty() && m.size() < N) {
					auto saved = m.front();
					s.push_back(s.front());
					m.push_back(saved);
				}
				break;
			case 8:
				if (!m.empty() && m.size() < N) {
					auto saved = m.back();
					s.emplace_back(s.back());
					m.push_back(saved);
				}
				break;
			case 9:
				if (!m.empty()) {
					auto saved = m.front();
					s.resize(count, s.front());
					m.resize(count, saved);
				}
				break;
			case 10:
				s = actual[1 - which];
				m = model[1 - which];
				break;
			case 11: {
				S copy(s);
				check(copy, m);
				s = *std::addressof(s);
				break;
			}
			case 12: {
				auto const old_size = s.size();
				S moved(std::move(s));
				fuzz::moved_from(s, [&](auto const &source) { REQUIRE(source.size() == old_size); REQUIRE(source.size() <= N); }, [](auto const &) {});
				check(moved, m);
				s = std::move(moved);
				fuzz::moved_from(moved, [&](auto const &source) { REQUIRE(source.size() == old_size); }, [](auto const &) {});
				break;
			}
			case 13:
				std::swap(actual[0], actual[1]);
				std::swap(model[0], model[1]);
				break;
			case 14:
				s = S(std::span<T>(m));
				break;
			case 15:
				if (!m.empty()) {
					auto const i = pick(random, m.size());
					s[i] = v;
					m[i] = v;
				}
				break;
			case 16: {
				s = std::move(*std::addressof(s));
				fuzz::moved_from(s, [&](auto const &source) { REQUIRE(source.size() == m.size()); }, [](auto const &) {});
				// Self-moved strings have unspecified values; resynchronise from live storage.
				if constexpr (N != 0)
					m.assign(s.begin(), s.end());
				else
					m.clear();
				break;
			}
			case 17:
				if (!m.empty() && m.size() < N) {
					auto saved = m.front();
					s.push_back(std::move(s.front()));
					m.push_back(saved);
					REQUIRE(s.back() == saved);
					m.front() = s.front();
				}
				break;
			case 18:
				if constexpr (N > 0) {
					s = {v};
					m = {v};
				}
				break;
			}
			for (std::size_t i = 0; i < 2; ++i) check(actual[i], model[i]);
			REQUIRE((actual[0] == actual[1]) == (model[0] == model[1]));
			REQUIRE((actual[0] <=> actual[1]) == (model[0] <=> model[1]));
		});
	}
}

TEST_CASE("static_vector differential timelines", "[static_vector_fuzz]") {
	timeline<int, 0>();
	timeline<int, 1>();
	timeline<int, 16>();
	timeline<std::string, 16>();
	timeline<explicit_default, 8>();
}

TEST_CASE("static_vector range categories and capacity boundaries", "[static_vector_fuzz]") {
	using S = atl::static_vector<std::string, 8>;
	for (std::size_t count = 0; count <= 8; ++count) {
		std::vector<std::string> input(count, std::string(100, 'a'));
		S lvalue(input);
		check(lvalue, input);
		S borrowed{std::span(input)};
		check(borrowed, input);
		test::input_only stream(input);
		S single_pass(std::ranges::subrange(stream.begin(), stream.end()));
		check(single_pass, input);
		auto generated = std::views::iota(std::size_t(0), count) | std::views::transform([](auto) { return std::string(100, 'a'); });
		S prvalues(generated);
		check(prvalues, input);
		auto donor = input;
		S owning(std::move(donor));
		check(owning, input);
		fuzz::moved_from(donor, [&](auto const &source) { REQUIRE(source.size() == count); }, [](auto const &) {});
		S own_range(std::ranges::subrange(lvalue.begin(), lvalue.end()));
		check(own_range, input);
	}
	S init{"one", "two"};
	check(init, std::vector<std::string>{"one", "two"});
}

TEST_CASE("static_vector allocating element operations recover after bad_alloc", "[static_vector_fuzz]") {
	using S = atl::static_vector<std::string, 8>;
	for (int operation = 0; operation < 10; ++operation) {
		INFO("operation=" << operation);
		fuzz::allocation_sweep([] { return std::pair(S{"old"}, S(std::vector<std::string>(6, std::string(100, 'x')))); }, [&](auto &state) {
			auto &[s, source] = state;
			switch (operation) {
			case 0: s.push_back(source[0]); break;
			case 1: s.push_back(std::string(100, 'z')); break;
			case 2: s.emplace_back(100, 'z'); break;
			case 3: s.resize(8, source[0]); break;
			case 4: s.resize(8); break;
			case 5: s = source; break;
			case 6: { S copy(source); s = std::move(copy); break; }
			case 7: s = S(std::span(source)); break;
			case 8: s = S{source[0], source[1]}; break;
			case 9: s = S(std::vector<std::string>(4, source[0])); break;
			} }, [](auto &state, bool) {
			auto &s = state.first;
			REQUIRE(s.size() <= s.capacity());
			std::vector<std::string> model(s.begin(), s.end());
			check(s, model);
			s.resize(1); model.resize(1); check(s, model);
			s.emplace_back(100, 'r'); model.emplace_back(100, 'r'); check(s, model);
			s.clear(); check(s, std::vector<std::string>{}); });
	}
}

TEST_CASE("static_vector throwing copies preserve lifetime and usability", "[static_vector_fuzz]") {
	using S = atl::static_vector<tracked, 8>;
	REQUIRE(tracked::live == 0);
	auto const made = tracked::made, destroyed = tracked::destroyed;
	for (int operation = 0; operation < 8; ++operation) {
		for (int permit = 0; permit <= 10; ++permit) {
			INFO("operation=" << operation << " copy=" << permit);
			{
				S s{tracked(1), tracked(2)}, source{tracked(4), tracked(5), tracked(6)};
				REQUIRE(tracked::live == 16); // all slots, including unused ones, stay constructed
				tracked::copies_left = permit;
				try {
					switch (operation) {
					case 0:
						s.push_back(s.front());
						break;
					case 1:
						s.emplace_back(source.front());
						break;
					case 2:
						s.resize(8, source.front());
						break;
					case 3:
						s = source;
						break;
					case 4: {
						S copy(source);
						break;
					}
					case 5: {
						S range{std::span(source)};
						break;
					}
					case 6: {
						S init{source[0], source[1]};
						break;
					}
					case 7:
						s.resize(8);
						break;
					}
				} catch (std::runtime_error const &) {
				}
				tracked::copies_left = -1;
				REQUIRE(source.size() == 3);
				REQUIRE(source[0].value == 4);
				REQUIRE(source[1].value == 5);
				REQUIRE(source[2].value == 6);
				REQUIRE(tracked::live == 16);
				REQUIRE(s.size() <= 8);
				std::vector<tracked> model(s.begin(), s.end());
				check(s, model);
				s.clear();
				REQUIRE(s.empty());
				REQUIRE(tracked::live == 16 + static_cast<int>(model.size()));
				s.emplace_back(9);
				REQUIRE(s.front().value == 9);
			}
			REQUIRE(tracked::live == 0);
		}
	}
	REQUIRE(tracked::made - made == tracked::destroyed - destroyed);
}

TEST_CASE("static_vector explicit default constructor regression", "[static_vector_fuzz][regression]") {
	using S = atl::static_vector<explicit_default, 3>;
	// Runtime check: MSVC cannot constant-evaluate value-initialization of a std::array of such a type.
	S s;
	REQUIRE(s.data()[0].value == 0);
	s.resize(3);
	check(s, std::vector<explicit_default>(3));
	S from_list{explicit_default(4)};
	check(from_list, std::vector<explicit_default>{explicit_default(4)});
}

TEST_CASE("static_vector capacity violations are asserted", "[static_vector_fuzz]") {
	REQUIRE(aborts([] { atl::static_vector<int, 0> s; s.push_back(1); }));
	REQUIRE(aborts([] { atl::static_vector<int, 1> s{1}; s.push_back(s.front()); }));
	REQUIRE(aborts([] { atl::static_vector<int, 1> s{1}; s.push_back(2); }));
	REQUIRE(aborts([] { atl::static_vector<int, 1> s{1}; s.emplace_back(2); }));
	REQUIRE(aborts([] { atl::static_vector<int, 1> s; s.resize(2); }));
	REQUIRE(aborts([] { atl::static_vector<int, 1> s{1, 2}; }));
	REQUIRE(aborts([] { atl::static_vector<int, 1> s(std::vector<int>{1, 2}); }));
}

namespace {
	struct owning_cell {
		std::shared_ptr<int> value = std::make_shared<int>(0);
	};
}

TEST_CASE("static_vector resize value-initializes every appended element", "[static_vector_fuzz][regression]") {
	atl::static_vector<owning_cell, 4> cells;
	cells.resize(3);
	*cells[0].value = 42;
	REQUIRE(*cells[1].value == 0);
	REQUIRE(*cells[2].value == 0);
	REQUIRE(cells[0].value != cells[1].value);
	cells.resize(1);
	REQUIRE(cells.size() == 1);
	REQUIRE(*cells[0].value == 42);
	cells.resize(2);
	REQUIRE(*cells[1].value == 0);
}
