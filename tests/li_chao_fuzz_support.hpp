#pragma once

#include <atl/ds/dynamic_li_chao_tree.hpp>
#include <atl/ds/li_chao_tree.hpp>
#include "range_query_fuzz_support.hpp"

namespace atl_test::li_chao_fuzz {
	using range_fuzz::position;

	struct direction {
		bool maximum = false;

		template<typename T>
		bool operator()(T const &a, T const &b) const { return maximum ? a > b : a < b; }
	};

	struct allocating_direction {
		std::vector<int> sign{1};

		template<typename T>
		bool operator()(T const &a, T const &b) const { return sign[0] > 0 ? a < b : a > b; }
	};

	struct allocating_line {
		std::vector<int> coefficients{0, 0};

		int operator()(int x) const { return coefficients[0] * x + coefficients[1]; }
	};

	// Exercise narrow coordinates without narrowing line evaluations: a custom
	// function is allowed to return a wider type than its coordinate.
	struct wide_line {
		std::int64_t slope = 0, intercept = 0;

		template<typename C>
		std::int64_t operator()(C x) const { return slope * static_cast<std::int64_t>(x) + intercept; }
	};

	template<bool Dynamic, typename C, typename Compare, typename F>
	struct tree_type;

	template<typename C, typename Compare, typename F>
	struct tree_type<false, C, Compare, F> {
		using type = atl::li_chao_tree<C, Compare, F>;
	};

	template<typename C, typename Compare, typename F>
	struct tree_type<true, C, Compare, F> {
		using type = atl::dynamic_li_chao_tree<C, Compare, F>;
	};

	template<bool Dynamic, typename C, typename Compare = direction, typename F = atl::linear_function<C>>
	using tree = typename tree_type<Dynamic, C, Compare, F>::type;

	template<typename C>
	struct domain {
		C lo{}, hi{};
		std::vector<C> points;
		bool listed = false;
	};

	template<bool Dynamic, typename C, typename Compare, typename F = atl::linear_function<C>>
	tree<Dynamic, C, Compare, F> make(domain<C> const &d, Compare comp) {
		if constexpr (Dynamic)
			return tree<Dynamic, C, Compare, F>(d.lo, d.hi, std::move(comp));
		else {
			if constexpr (std::integral<C>) {
				if (!d.listed) return tree<Dynamic, C, Compare, F>(d.lo, d.hi, std::move(comp));
			}
			return tree<Dynamic, C, Compare, F>(d.points, std::move(comp));
		}
	}

	template<typename C, typename F = atl::linear_function<C>>
	struct piece {
		F function;
		C l{}, r{};
		bool whole = false;
	};

	// Deliberately evaluate the reference lines without calling the library's
	// linear_function::operator(). All generated arithmetic is representable.
	template<typename F, typename C>
	auto evaluate(F const &f, C x) {
		if constexpr (requires { f.slope; f.intercept; })
			return static_cast<atl::envelope_value_t<F, C>>(f.slope * x + f.intercept);
		else
			return f.coefficients[0] * x + f.coefficients[1];
	}

	template<typename C, typename F, typename Compare>
	auto query(std::vector<piece<C, F>> const &model, C x, Compare const &comp) {
		std::optional<atl::envelope_value_t<F, C>> best;
		for (auto const &p : model) {
			if (!p.whole && !(p.l <= x && x < p.r)) continue;
			auto value = evaluate(p.function, x);
			if (!best || comp(value, *best)) best = value;
		}
		return best;
	}

	template<typename S, typename C, typename F, typename Compare>
	void check(S const &values, domain<C> const &d, std::vector<piece<C, F>> const &model, Compare const &comp) {
		REQUIRE(values.empty() == d.points.empty());
		if constexpr (requires { values.size(); }) REQUIRE(values.size() == d.points.size());
		bool matches = true;
		for (auto x : d.points) {
			auto const actual = values.query(x), expected = query(model, x, comp);
			if (actual != expected) {
				INFO("query coordinate=" << +x);
				REQUIRE(actual == expected);
				matches = false;
			}
		}
		REQUIRE(matches);
	}

	template<typename S>
	void empty(S &s) {
		fuzz::moved_from(s, [](auto const &source) {
			if constexpr (requires { source.node_count(); }) REQUIRE(source.node_count() == 0); }, [](auto const &source) {
			REQUIRE(source.empty());
			if constexpr (requires { source.size(); }) REQUIRE(source.size() == 0); });
		// No query is legal on an empty domain; insertions are defined no-ops.
		using C = typename S::coordinate_type;
		s.insert(typename S::function_type{});
		s.insert(typename S::function_type{}, C{}, C{});
	}

	template<bool Dynamic, typename C, typename Compare, typename F = atl::linear_function<C>>
	void run(domain<C> d, Compare comp, Compare other_comp, bool extreme = false) {
		using S = tree<Dynamic, C, Compare, F>;
		using P = piece<C, F>;
		auto values = make<Dynamic, C, Compare, F>(d, comp);
		std::vector<P> model;
		S placeholder;
		empty(placeholder);
		check(values, d, model, comp);
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const action = random() % 12;
			INFO("action=" << action << " pieces=" << model.size());
			if (step % 31 == 0 || action == 10) {
				values = make<Dynamic, C, Compare, F>(d, comp);
				model.clear();
			}
			if (action <= 4) {
				C const a = extreme ? C(random() % 2) : static_cast<C>(static_cast<int>(random() % 5) - (std::is_unsigned_v<C> ? 0 : 2));
				C const b = extreme && a != C(0) ? C(0) : static_cast<C>(random() % 7);
				P added{{a, b}, d.lo, d.hi, action < 2};
				if (!model.empty() && action == 4) added.function = fuzz::alias(model, random).function;
				// Draw bounds independently, including gaps in coordinate lists,
				// outside segments, empty ranges and one-point ranges.
				std::vector<C> bounds = d.points;
				bounds.push_back(d.lo);
				bounds.push_back(d.hi);
				if (!extreme) {
					bounds.push_back(static_cast<C>(d.lo - C(std::is_unsigned_v<C> ? 0 : 1)));
					bounds.push_back(static_cast<C>(d.hi + C(1)));
				}
				added.l = bounds[position(random, bounds.size() - 1)];
				added.r = bounds[position(random, bounds.size() - 1)];
				if (added.r < added.l) std::swap(added.l, added.r);
				if (action == 0)
					values.insert(added.function);
				else if (action == 1) {
					if constexpr (requires { values.insert(a, b); })
						values.insert(a, b);
					else
						values.insert(added.function);
				} else if (action == 2) {
					if constexpr (requires { values.insert(a, b, added.l, added.r); })
						values.insert(a, b, added.l, added.r);
					else
						values.insert(added.function, added.l, added.r);
				} else if (action == 4 && !model.empty()) {
					// Pass the reference-model function itself through the const& API.
					auto const &source = fuzz::alias(model, random).function;
					added.function = source;
					values.insert(source, added.l, added.r);
				} else
					values.insert(added.function, added.l, added.r);
				model.push_back(added);
			} else if (action < 10) {
				domain<C> const other_domain{C(1), C(3), {C(1), C(2)}, !Dynamic};
				std::vector<P> const other_model{{{C(0), C(5)}, {}, {}, true}, {{C(1), C(0)}, {}, {}, true}};
				auto make_other = [&] {
					auto s = make<Dynamic, C, Compare, F>(other_domain, other_comp);
					for (auto const &p : other_model) s.insert(p.function);
					return s;
				};
				range_fuzz::transfers(values, [&](auto const &s) { check(s, d, model, comp); }, empty<S>, make_other, [&](auto const &s) { check(s, other_domain, other_model, other_comp); }, action - 5);
			} else if constexpr (Dynamic) {
				auto const before = values.node_count();
				values.reserve(position(random, 80));
				REQUIRE(values.node_count() == before);
			}
			check(values, d, model, comp);
			if (!d.points.empty()) {
				auto const &x = d.points[position(random, d.points.size() - 1)];
				REQUIRE(values.query(x) == query(model, x, comp));
				if constexpr (Dynamic) {
					if (extreme && d.lo == (std::numeric_limits<C>::lowest)() && d.hi == (std::numeric_limits<C>::max)()) {
						C point = static_cast<C>(random());
						if (!(point < d.hi)) --point;
						REQUIRE(values.query(point) == query(model, point, comp));
					}
				}
			}
		});
	}

	template<bool Dynamic>
	void domains() {
		for (bool maximum : {false, true}) {
			direction comp{maximum}, other{!maximum};
			SECTION(maximum ? "maximum" : "minimum") {
				run<Dynamic>(domain<int>{0, 0, {}, false}, comp, other);
				run<Dynamic>(domain<int>{3, 4, {3}, false}, comp, other);
				run<Dynamic>(domain<int>{0, 3, {0, 1, 2}, false}, allocating_direction{{maximum ? -1 : 1}}, allocating_direction{{maximum ? 1 : -1}});
				run<Dynamic>(domain<int>{-5, 6, {-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5}, false}, comp, other);
				run<Dynamic>(domain<std::int64_t>{-4, 5, {-4, -3, -2, -1, 0, 1, 2, 3, 4}, false}, comp, other);
				run<Dynamic>(domain<unsigned>{0, 6, {0, 1, 2, 3, 4, 5}, false}, comp, other);
				run<Dynamic, std::int8_t, direction, wide_line>(domain<std::int8_t>{-4, 5, {-4, -3, -2, -1, 0, 1, 2, 3, 4}, false}, comp, other);
				run<Dynamic, std::int16_t, direction, wide_line>(domain<std::int16_t>{-4, 5, {-4, -3, -2, -1, 0, 1, 2, 3, 4}, false}, comp, other);
				if constexpr (!Dynamic) {
					run<false>(domain<int>{-7, 10, {-7, -2, 0, 1, 9}, true}, comp, other);
					run<false>(domain<double>{-2.5, 5.5, {-2.5, -0.5, 0., 0.25, 1.5, 5.}, true}, comp, other);
				}
			}
		}
	}

	// Copies have several independently allocating members (configuration,
	// coordinates, functions and used bits). Check survivors before any rebuild.
	template<bool Dynamic, typename Compare = direction, typename F = atl::linear_function<int>>
	void copies(Compare comp = {}, Compare other_comp = {}) {
		using S = tree<Dynamic, int, Compare, F>;
		using P = piece<int, F>;
		domain<int> const source_domain{-3, 6, {-3, -1, 2, 5}, true};
		domain<int> const target_domain{1, 3, {1, 2}, true};
		auto f = [](int a, int b) {
			if constexpr (std::same_as<F, allocating_line>)
				return F{{a, b}};
			else
				return F{a, b};
		};
		std::vector<P> const source_model{{f(1, 2), {}, {}, true}, {f(-1, 3), -1, 5, false}};
		std::vector<P> const target_model{{f(0, 8), {}, {}, true}};
		// Dynamic domains include every integer; array domains here have gaps.
		auto source_d = source_domain, target_d = target_domain;
		if constexpr (Dynamic) source_d.points = {-3, -2, -1, 0, 1, 2, 3, 4, 5};
		auto populate = [&](auto const &d, auto const &model, auto const &order) {
			auto result = make<Dynamic, int, Compare, F>(d, order);
			for (auto const &p : model) {
				if (p.whole)
					result.insert(p.function);
				else
					result.insert(p.function, p.l, p.r);
			}
			return result;
		};
		auto make_source = [&] { return populate(source_d, source_model, comp); };
		auto make_target = [&] { return populate(target_d, target_model, other_comp); };
		auto verify_source = [&](auto const &s) { check(s, source_d, source_model, comp); };
		auto verify_target = [&](auto const &s) { check(s, target_d, target_model, other_comp); };
		REQUIRE(fuzz::allocation_sweep([] { return std::optional<S>{}; },
									   [](auto &s) { s.emplace(); }, [](auto &s, bool failed) {
				if (failed) REQUIRE_FALSE(s); else empty(*s); })
				>= 0);
		for (bool listed : {false, true}) {
			if constexpr (Dynamic) {
				if (listed) continue;
			}
			auto d = source_d;
			d.listed = listed;
			if (!listed) d.points = {-3, -2, -1, 0, 1, 2, 3, 4, 5};
			REQUIRE(fuzz::allocation_sweep([] { return std::optional<S>{}; },
										   [&](auto &s) { s.emplace(make<Dynamic, int, Compare, F>(d, comp)); }, [&](auto &s, bool failed) {
					if (failed) REQUIRE_FALSE(s); else check(*s, d, std::vector<P>{}, comp); })
					> 0);
		}
		REQUIRE(fuzz::allocation_sweep([&] { return std::pair(make_source(), std::optional<S>{}); },
									   [](auto &s) { s.second.emplace(s.first); }, [&](auto &s, bool failed) {
				verify_source(s.first);
				if (failed) REQUIRE_FALSE(s.second); else verify_source(*s.second); })
				> 0);
		for (bool target_empty : {false, true}) {
			REQUIRE(fuzz::allocation_sweep([&] { return std::pair(make_source(), target_empty ? S{} : make_target()); },
										   [](auto &s) { s.second = s.first; }, [&](auto &s, bool failed) {
					verify_source(s.first);
					if (!failed) verify_source(s.second);
					else if (target_empty) empty(s.second); else verify_target(s.second);
					s.second = make_target(); verify_target(s.second); })
					> 0);
		}
	}
}

namespace atl_test::li_chao_fuzz {
	template<bool Dynamic>
	void copy_failure_regression() {
		using S = tree<Dynamic, int>;
		S source(0, 3, direction{false});
		if constexpr (Dynamic) {
			source.insert(0, 0, 1, 3);
			source.insert(0, -1, 0, 2);
		}
		S target(0, 2, direction{true});
		target.insert(0, 0);
		target.insert(2, -1);
		int const x = Dynamic ? 1 : 0, expected = Dynamic ? 1 : 0;
		REQUIRE(target.query(x) == expected);
		REQUIRE(audit_allocations::fails_after(0, [&] { target = source; }));
		REQUIRE(target.query(x) == expected);
		target.insert(0, 4);
		REQUIRE(target.query(x) == 4);
	}
}

namespace atl_test::li_chao_fuzz {
	struct observed_line {
		int a = 0, b = 0;
		std::function<void()> const *observe = nullptr;

		int operator()(int x) const {
			if (observe != nullptr && *observe) (*observe)();
			return a * x + b;
		}
	};

	template<bool Dynamic>
	void callbacks() {
		std::function<void()> observe;
		using S = tree<Dynamic, int, range_fuzz::observed_less, observed_line>;
		S values(-2, 4, range_fuzz::observed_less{&observe});
		values.insert(observed_line{1, 0, &observe});
		values.insert(observed_line{-1, 0, &observe});
		bool inside = false;
		std::size_t calls = 0;
		observe = range_fuzz::observer(inside, [&] {
			++calls;
			REQUIRE_FALSE(values.empty());
			REQUIRE(values.query(-2) == -2);
			REQUIRE(values.query(0) == 0);
			REQUIRE(values.query(3) == -3);
		});
		REQUIRE(values.query(-2) == -2);
		REQUIRE(calls > 0);
	}
}

namespace atl_test::li_chao_fuzz {
	template<bool Dynamic>
	void move_allocations() {
		using S = tree<Dynamic, int, allocating_direction, allocating_line>;
		S source(0, 3, allocating_direction{{-1}});
		source.insert(allocating_line{{1, 2}});
		S target(-1, 1, allocating_direction{{1}});
		std::optional<S> moved;
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { moved.emplace(std::move(source)); }));
		empty(source);
		REQUIRE(moved->query(2) == 4);
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { target = std::move(*moved); }));
		empty(*moved);
		target.insert(allocating_line{{0, 7}});
		REQUIRE(target.query(2) == 7);
		source = S(-1, 0, allocating_direction{{1}});
		source.insert(allocating_line{{0, 9}});
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { using std::swap; swap(source, target); }));
		REQUIRE(source.query(2) == 7);
		REQUIRE(target.query(-1) == 9);
	}
}
