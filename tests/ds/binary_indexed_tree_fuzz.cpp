#include <atl/ds/binary_indexed_tree.hpp>
#include "../range_query_fuzz_support.hpp"

using namespace atl_test;
using namespace atl_test::range_fuzz;

namespace {
	template<typename T, typename Op>
	void run(T identity, Op op, Op other_op, bool has_sum_search = false) {
		using S = atl::binary_indexed_tree<T, 1, Op>;
		std::vector<T> model;
		S values(std::size_t(0), identity, op);
		auto check = [&](auto const &s) { check_prefix(s, model, identity, op); };
		auto empty = [&](auto const &s) {
			fuzz::moved_from(s, [&](auto const &source) {
				REQUIRE(source.prefix_fold(0) == identity);
				REQUIRE(source.max_right([](T const &) { return true; }) == 0); }, [](auto const &source) { REQUIRE(source.size() == 0); });
		};
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			if (step % 19 == 0) {
				model.resize(position(random, 17));
				for (auto &x : model) x = static_cast<T>(random() % 4);
				switch (random() % 4) {
				case 0:
					values = S(model.size(), identity, op);
					std::ranges::fill(model, identity);
					break;
				case 1:
					values = S(model, identity, op);
					break;
				case 2:
					values = S(std::array{model.size()}, std::span(model), identity, op);
					break;
				default: {
					auto owning = model;
					values = S(std::move(owning), identity, op);
					break;
				}
				}
			}
			check(values);
			if (!model.empty() && random() % 2 == 0) {
				auto const i = position(random, model.size() - 1);
				T local = static_cast<T>(random() % 4);
				T const &arg = random() % 2 == 0 ? fuzz::alias(model, random) : local;
				T const saved = arg;
				// Check before arithmetic or narrowing, including in arbitrarily long replays.
				std::int64_t budget = static_cast<std::int64_t>(saved);
				for (auto x : model) budget += static_cast<std::int64_t>(x);
				if (!has_sum_search || budget <= 100) {
					values.update(arg, i);
					model[i] = static_cast<T>(op(model[i], saved));
				}
			}
			check(values);
			auto const endpoint = position(random, model.size());
			T expected = identity;
			for (std::size_t i = 0; i < endpoint; ++i) expected = static_cast<T>(op(expected, model[i]));
			REQUIRE(values.prefix_fold(endpoint) == expected);
			REQUIRE(values.max_right([](T const &) { return true; }) == model.size());
			if (has_sum_search) {
				auto const limit = static_cast<T>(random() % 110);
				std::size_t right = 0;
				T sum = identity;
				while (right < model.size() && op(sum, model[right]) <= limit) sum = static_cast<T>(op(sum, model[right++]));
				auto pred = fuzz::reentrant_callback([&] { return values.prefix_fold(values.size()); },
													 [&](T const &x) { return x <= limit; });
				REQUIRE(values.max_right(pred) == right);
			}
			if constexpr (std::same_as<Op, minimum<T>> || std::same_as<Op, maximum<T>> || std::same_as<Op, gcd<T>>) {
				auto const limit = static_cast<T>(random() % 5);
				auto pred = [&](T x) {
					if constexpr (std::same_as<Op, maximum<T>>)
						return x <= limit;
					else if constexpr (std::same_as<Op, gcd<T>>)
						return x == 0 || x >= limit;
					else
						return x >= limit;
				};
				std::size_t right = 0;
				T aggregate = identity;
				while (right < model.size() && pred(static_cast<T>(op(aggregate, model[right]))))
					aggregate = static_cast<T>(op(aggregate, model[right++]));
				REQUIRE(values.max_right(pred) == right);
			}
			auto make_other = [&] { return S(std::vector<T>{T(2), T(3)}, identity, other_op); };
			auto check_other = [&](auto const &s) { check_prefix(s, std::vector<T>{T(2), T(3)}, identity, other_op); };
			transfers(values, check, empty, make_other, check_other, random());
			auto other = make_other();
			using std::swap;
			swap(values, other);
			check_prefix(values, std::vector<T>{T(2), T(3)}, identity, other_op);
			swap(values, other);
			check(values);
			check_other(other);
		});
	}

	template<std::size_t D>
	void grids() {
		using S = atl::binary_indexed_tree<int, D>;
		std::array<std::size_t, D> shape{};
		std::vector<int> model;
		S values(shape);
		auto prefix = [](S const &s, auto const &coords) {
			return [&]<std::size_t... I>(std::index_sequence<I...>) { return s.prefix_fold(coords[I]...); }(std::make_index_sequence<D>{});
		};
		auto check = [&](S const &s) {
			REQUIRE(s.sizes() == shape);
			std::size_t endpoints = 1;
			for (auto n : shape) endpoints *= n + 1;
			bool matches = true;
			for (std::size_t box = 0; box < endpoints; ++box) {
				std::array<std::size_t, D> end{};
				auto code = box;
				for (std::size_t d = D; d-- > 0;) {
					end[d] = code % (shape[d] + 1);
					code /= shape[d] + 1;
				}
				int expected = 0;
				for (std::size_t cell = 0; cell < model.size(); ++cell) {
					bool inside = true;
					code = cell;
					for (std::size_t d = D; d-- > 0;) {
						inside = inside && code % shape[d] < end[d];
						code /= shape[d];
					}
					if (inside) expected += model[cell];
				}
				matches = prefix(s, end) == expected && matches;
			}
			REQUIRE(matches);
		};
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			if (step % 11 == 0) {
				std::size_t total = 1;
				for (auto &n : shape) {
					n = position(random, 3);
					total *= n;
				}
				model.resize(total);
				for (auto &x : model) x = static_cast<int>(random() % 4);
				if (random() % 2 == 0)
					values = S(shape, model);
				else {
					values = S(shape);
					std::ranges::fill(model, 0);
				}
			}
			check(values);
			if (!model.empty()) {
				std::array<std::size_t, D> coords{};
				std::size_t flat = 0;
				for (std::size_t d = 0; d < D; ++d) {
					coords[d] = position(random, shape[d] - 1);
					flat = flat * shape[d] + coords[d];
				}
				int const &arg = fuzz::alias(model, random);
				auto const saved = arg;
				if (std::accumulate(model.begin(), model.end(), 0) + saved <= 1000) {
					[&]<std::size_t... I>(std::index_sequence<I...>) { values.update(arg, coords[I]...); }(std::make_index_sequence<D>{});
					model[flat] += saved;
				}
			}
			check(values);
			auto empty = [&](S const &s) {
				fuzz::moved_from(s, [&](S const &source) { REQUIRE(prefix(source, std::array<std::size_t, D>{}) == 0); }, [](S const &source) { REQUIRE(source.sizes() == std::array<std::size_t, D>{}); });
			};
			auto check_other = [&](S const &s) {
				REQUIRE(s.sizes() == std::array<std::size_t, D>{});
				REQUIRE(prefix(s, std::array<std::size_t, D>{}) == 0);
			};
			transfers(values, check, empty, [&] { return S(std::array<std::size_t, D>{}); }, check_other, random());
		});
	}
}

TEST_CASE("binary_indexed_tree: replayable differential operations and searches", "[binary_indexed_tree][fuzz]") {
	SECTION("int8") { run<std::int8_t>(0, std::plus<>{}, std::plus<>{}, true); }
	SECTION("int16") { run<std::int16_t>(0, std::plus<>{}, std::plus<>{}, true); }
	SECTION("int32") { run<std::int32_t>(0, std::plus<>{}, std::plus<>{}, true); }
	SECTION("int64") { run<std::int64_t>(0, std::plus<>{}, std::plus<>{}, true); }
	SECTION("unsigned xor") { run<unsigned>(0, std::bit_xor<>{}, std::bit_xor<>{}); }
	SECTION("minimum") { run<int>(1000, minimum<int>{}, minimum<int>{}); }
	SECTION("maximum") { run<int>(0, maximum<int>{}, maximum<int>{}); }
	SECTION("gcd") { run<int>(0, gcd<int>{}, gcd<int>{}); }
	SECTION("modular configuration") { run<int>(0, modular_add{{17}}, modular_add{{5}}); }
}

TEST_CASE("binary_indexed_tree: replayable multidimensional boxes", "[binary_indexed_tree][fuzz]") {
	SECTION("2D") { grids<2>(); }
	SECTION("3D") { grids<3>(); }
}

TEST_CASE("binary_indexed_tree: nested ranges and factories", "[binary_indexed_tree][fuzz]") {
	fuzz::sequence([](std::mt19937_64 &random, std::uint64_t) {
		auto const n = position(random, 3), m = n == 0 ? 0 : position(random, 3), k = m == 0 ? 0 : position(random, 3);
		std::vector<std::vector<int>> rows(n, std::vector<int>(m));
		std::vector<std::vector<std::vector<int>>> cube(n, std::vector<std::vector<int>>(m, std::vector<int>(k)));
		std::vector<int> flat;
		for (auto &row : rows)
			for (auto &x : row) x = static_cast<int>(random() % 4);
		for (auto &plane : cube)
			for (auto &row : plane)
				for (auto &x : row) {
					x = static_cast<int>(random() % 4);
					flat.push_back(x);
				}
		auto a = atl::make_binary_indexed_tree_from(rows);
		auto b = atl::make_binary_indexed_tree_from(0, rows);
		auto c = atl::make_binary_indexed_tree_from(cube);
		auto d = atl::make_binary_indexed_tree_from(flat, n, m, k);
		auto e = atl::make_binary_indexed_tree_from(0, flat, n, m, k);
		auto zero = atl::make_binary_indexed_tree(0, n, m, k);
		for (std::size_t i = 0; i <= n; ++i)
			for (std::size_t j = 0; j <= m; ++j) {
				int sum = 0;
				for (std::size_t x = 0; x < i; ++x)
					for (std::size_t y = 0; y < j; ++y) sum += rows[x][y];
				REQUIRE(a.prefix_fold(i, j) == sum);
				REQUIRE(b.prefix_fold(i, j) == sum);
				for (std::size_t z = 0; z <= k; ++z) {
					int volume = 0;
					for (std::size_t x = 0; x < i; ++x)
						for (std::size_t y = 0; y < j; ++y)
							for (std::size_t t = 0; t < z; ++t) volume += cube[x][y][t];
					REQUIRE(c.prefix_fold(i, j, z) == volume);
					REQUIRE(d.prefix_fold(i, j, z) == volume);
					REQUIRE(e.prefix_fold(i, j, z) == volume);
					REQUIRE(zero.prefix_fold(i, j, z) == 0);
				}
			}
	});
}

TEST_CASE("binary_indexed_tree: allocation failure sweeps", "[binary_indexed_tree][allocations]") {
	using S = atl::binary_indexed_tree<int, 1, modular_add>;
	std::vector<int> const source{1, 2, 3, 4, 5}, target{3};
	auto make_source = [&] { return S(source, 0, modular_add{{17}}); };
	auto make_target = [&] { return S(target, 0, modular_add{{5}}); };
	allocations(make_source, make_target, [&](auto const &s) { check_prefix(s, source, 0, modular_add{{17}}); }, [&](auto const &s) { check_prefix(s, target, 0, modular_add{{5}}); });
	for (bool flat : {false, true}) {
		REQUIRE(fuzz::allocation_sweep([] { return std::optional<S>{}; }, [&](auto &s) {
			if (flat) s.emplace(std::array{source.size()}, source, 0, modular_add{{17}});
			else s.emplace(source.size(), 0, modular_add{{17}}); }, [&](auto &s, bool failed) {
			if (failed) REQUIRE_FALSE(s); else check_prefix(*s, flat ? source : std::vector<int>(source.size()), 0, modular_add{{17}}); }) > 0);
	}
	std::vector<std::vector<int>> const nested{{1, 2}, {3, 4}};
	using Grid = atl::binary_indexed_tree<int, 2>;
	REQUIRE(fuzz::allocation_sweep([] { return std::optional<Grid>{}; }, [&](auto &s) { s.emplace(nested); },
								   [&](auto &s, bool failed) { if (failed) REQUIRE_FALSE(s); else { REQUIRE(s->sizes() == std::array<std::size_t, 2>{2, 2}); REQUIRE(s->prefix_fold(2, 2) == 10); } })
			> 0);
}

TEST_CASE("binary_indexed_tree: failed copy assignment keeps shape and storage together", "[binary_indexed_tree][regression]") {
	atl::binary_indexed_tree<int> const source(std::vector<int>{1});
	atl::binary_indexed_tree<int> target(std::size_t(0));
	REQUIRE(audit_allocations::fails_after(0, [&] { target = source; }));
	check_prefix(target, std::vector<int>{}, 0, std::plus<>{});
	target = source;
	check_prefix(target, std::vector<int>{1}, 0, std::plus<>{});
}

TEST_CASE("binary_indexed_tree: read-only algebra callback reentrancy", "[binary_indexed_tree][callbacks]") {
	std::vector<int> const model{1, 2, 3, 4};
	std::function<void()> observe;
	atl::binary_indexed_tree<int, 1, observed_add> values(model, 0, observed_add{&observe});
	bool inside = false;
	observe = observer(inside, [&] { check_prefix(values, model, 0, std::plus<>{}); });
	check_prefix(values, model, 0, std::plus<>{});
	REQUIRE(values.max_right([](int x) { return x <= 6; }) == 3);
}

TEST_CASE("binary_indexed_tree: multidimensional allocation failure sweeps", "[binary_indexed_tree][allocations]") {
	using S = atl::binary_indexed_tree<int, 2>;
	std::vector<std::vector<int>> const source{{1, 2, 3}, {4, 5, 6}}, target{{9}};
	auto check = [](S const &s, auto const &model) {
		REQUIRE(s.sizes() == std::array<std::size_t, 2>{model.size(), model[0].size()});
		for (std::size_t i = 0; i <= model.size(); ++i)
			for (std::size_t j = 0; j <= model[0].size(); ++j) {
				int expected = 0;
				for (std::size_t x = 0; x < i; ++x)
					for (std::size_t y = 0; y < j; ++y) expected += model[x][y];
				REQUIRE(s.prefix_fold(i, j) == expected);
			}
	};
	allocations([&] { return S(source); }, [&] { return S(target); },
				[&](auto const &s) { check(s, source); }, [&](auto const &s) { check(s, target); });
	std::array<std::size_t, 2> const shape{2, 3};
	std::vector<int> const flat{1, 2, 3, 4, 5, 6};
	for (bool filled : {false, true}) {
		REQUIRE(fuzz::allocation_sweep([] { return std::optional<S>{}; }, [&](auto &s) {
			if (filled) s.emplace(shape); else s.emplace(shape, flat); }, [&](auto &s, bool failed) {
			if (failed) REQUIRE_FALSE(s);
			else check(*s, filled ? std::vector<std::vector<int>>(2, std::vector<int>(3)) : source); }) > 0);
	}
}
