#include <atl/ds/hierarchical_bitset.hpp>
#include <array>
#include <optional>
#include <set>
#include <vector>
#include "../ds_fuzz_support.hpp"

namespace {
	namespace support = atl_test::ds_fuzz;
	namespace fuzz = atl_test::fuzz;
	using bitset = atl::hierarchical_bitset;
	using model_type = std::set<std::size_t>;
	constexpr std::array<std::size_t, 9> universes{0, 1, 63, 64, 65, 4095, 4096, 4097, 262145};

	void check(bitset const &s, model_type const &model) {
		REQUIRE(s.size() == model.size());
		REQUIRE(s.empty() == model.empty());
		REQUIRE(s.min() == (model.empty() ? bitset::npos : *model.begin()));
		REQUIRE(s.max() == (model.empty() ? bitset::npos : *model.rbegin()));
		REQUIRE(s.next(s.universe()) == bitset::npos);
		if (s.universe() <= 129)
			for (std::size_t x = 0; x < s.universe(); ++x) REQUIRE(s.contains(x) == model.contains(x));
		std::vector<std::size_t> actual;
		for (auto x = s.next(0); x != bitset::npos; x = s.next(x + 1)) {
			REQUIRE(x < s.universe());
			REQUIRE(s.contains(x));
			actual.push_back(x);
			REQUIRE(actual.size() <= model.size());
		}
		REQUIRE(actual == std::vector<std::size_t>(model.begin(), model.end()));
		auto it = model.rbegin();
		for (auto x = s.max(); x != bitset::npos; x = x == 0 ? bitset::npos : s.prev(x - 1)) {
			REQUIRE(it != model.rend());
			REQUIRE(x == *it++);
		}
		REQUIRE(it == model.rend());
	}

	void neighbors(bitset const &s, model_type const &model, std::size_t x) {
		auto const next = model.lower_bound(x);
		REQUIRE(s.next(x) == (next == model.end() ? bitset::npos : *next));
		if (x == s.universe()) return;
		REQUIRE(s.contains(x) == model.contains(x));
		auto const prev = model.upper_bound(x);
		REQUIRE(s.prev(x) == (prev == model.begin() ? bitset::npos : *std::prev(prev)));
	}
}

TEST_CASE("hierarchical_bitset: differential operations at hierarchy boundaries", "[hierarchical_bitset][fuzz]") {
	std::array<bitset, 9> sets{bitset(0), bitset(1), bitset(63), bitset(64), bitset(65), bitset(4095), bitset(4096), bitset(4097), bitset(262145)};
	std::array<model_type, 9> models;
	for (std::size_t i = 0; i < sets.size(); ++i) {
		if (universes[i]) {
			for (auto const x : {std::size_t(0), universes[i] / 2, universes[i] - 1}) {
				sets[i].insert(x);
				models[i].insert(x);
			}
		}
		check(sets[i], models[i]);
	}
	fuzz::sequence([&](auto &random, auto) {
		auto const i = support::index(random, sets.size());
		auto &s = sets[i];
		auto &model = models[i];
		auto const operation = random() % 16;
		if (operation < 6 && s.universe()) {
			auto const x = support::index(random, s.universe());
			if (operation < 3) {
				s.insert(x);
				model.insert(x);
			} else {
				s.erase(x);
				model.erase(x);
			}
		} else if (operation == 6) {
			s.clear();
			model.clear();
		} else if (operation == 7) {
			std::vector<std::size_t> values;
			if (universes[i])
				for (int k = 0; k < 30; ++k) values.push_back(support::index(random, universes[i]));
			s = bitset(universes[i], values);
			model = model_type(values.begin(), values.end());
		} else if (operation >= 8) {
			support::transfer(s, model, bitset(0), check, operation - 8);
		}
		check(s, model);
		neighbors(s, model, support::index(random, s.universe() + 1));
		for (std::size_t const x : {std::size_t(0), std::size_t(63), std::size_t(64), std::size_t(4095), std::size_t(4096), std::size_t(262144)})
			if (x <= s.universe()) neighbors(s, model, x);
	},
				   700);
}

TEST_CASE("hierarchical_bitset: aliasing a traversal during bulk construction", "[hierarchical_bitset][fuzz]") {
	bitset s(4097, std::vector<std::size_t>{0, 63, 64, 4095, 4096, 4096});
	model_type const expected{0, 63, 64, 4095, 4096};
	auto own = std::views::iota(std::size_t(0), s.universe()) | std::views::filter([&](auto x) { return s.contains(x); });
	s = bitset(s.universe(), own);
	check(s, expected);
	bitset wide(4097, support::wide_size_view<std::size_t>(std::vector<std::size_t>{0, 63, 64, 4095, 4096}));
	check(wide, expected);
}

TEST_CASE("hierarchical_bitset: allocation sweeps and failed copy assignment regression", "[hierarchical_bitset][allocations][regression]") {
	std::vector<std::size_t> const values{0, 64, 4096, 262144};
	model_type const expected(values.begin(), values.end());
	bitset const source(262145, values);
	for (int operation = 0; operation < 4; ++operation) {
		fuzz::allocation_sweep(
			[] { return std::optional<bitset>(std::in_place, 1, std::vector<std::size_t>{0}); },
			[&](auto &s) {
				if (operation == 0) s = bitset(262145);
				if (operation == 1) s = bitset(262145, values);
				if (operation == 2) s = bitset(source);
				if (operation == 3) *s = source;
			},
			[&](auto &s, bool failed) {
				REQUIRE(s->universe() == (failed ? 1u : 262145u));
				check(*s, failed ? model_type{0} : operation == 0 ? model_type{}
																  : expected);
				// Resynchronise from actual contents and continue using all update paths.
				model_type model;
				for (auto x = s->next(0); x != bitset::npos; x = s->next(x + 1)) model.insert(x);
				s->erase(0);
				model.erase(0);
				check(*s, model);
				s->insert(s->universe() - 1);
				model.insert(s->universe() - 1);
				check(*s, model);
				s->clear();
				check(*s, {});
			});
	}
	// Insert/erase/clear are allocation-free even when all allocations fail.
	bitset s(65);
	REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { s.insert(64); s.erase(64); s.clear(); }));
}

TEST_CASE("hierarchical_bitset: insert and erase the last bit of summary words", "[hierarchical_bitset][fuzz]") {
	for (auto universe : universes) {
		bitset s(universe);
		model_type model;
		std::vector<std::size_t> probes;
		for (std::size_t x : {std::size_t(0), std::size_t(1), std::size_t(62), std::size_t(63), std::size_t(64), std::size_t(65),
							  std::size_t(4094), std::size_t(4095), std::size_t(4096), std::size_t(4097), std::size_t(262143), std::size_t(262144)})
			if (x < universe) probes.push_back(x);
		for (auto x : probes) {
			s.insert(x);
			s.insert(x);
			model.insert(x);
			check(s, model);
			for (auto probe : probes) neighbors(s, model, probe);
		}
		std::reverse(probes.begin(), probes.end());
		for (auto x : probes) {
			s.erase(x);
			s.erase(x);
			model.erase(x);
			check(s, model);
			for (auto probe : probes) neighbors(s, model, probe);
		}
	}
}
