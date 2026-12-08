#include <atl/experimental/graph/max_flow_variants.hpp>
#include <atl/experimental/graph/min_cost_flow_variants.hpp>
#include <atl/graph/max_flow.hpp>
#include <atl/graph/min_cost_flow.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#include "../../benchmarks/graph/inputs.hpp"

namespace g = atl::graph;
namespace in = atl_bench;
namespace ex = atl::experimental;

TEST_CASE("flow benchmark parameter rejection", "[graph][benchmark_inputs]") {
	REQUIRE_THROWS_AS(in::genrmf(0, 8, 1, 10000, 1), std::invalid_argument);
	REQUIRE_THROWS_AS(in::genrmf(2, 2, 1, std::numeric_limits<std::int64_t>::max(), 1), std::invalid_argument);
	REQUIRE_THROWS_AS(in::washington_rlg(2, 8, 10000, 1), std::invalid_argument);
	REQUIRE_THROWS_AS(in::washington_line(4, 4, 0, 1), std::invalid_argument);
	REQUIRE_THROWS_AS(in::washington_dinic_killer(1), std::invalid_argument);
	REQUIRE_THROWS_AS(in::washington_goldberg_killer(0), std::invalid_argument);
	REQUIRE_THROWS_AS(in::ak(1), std::invalid_argument);
	REQUIRE_THROWS_AS(in::ac(1, 1), std::invalid_argument);
	REQUIRE_THROWS_AS(in::netgen(16, 1000, 4, 4, 4000, 1), std::invalid_argument);
	REQUIRE_THROWS_AS(in::goto_grid(16, 10, 1000, 10000, 1), std::invalid_argument);
	REQUIRE_THROWS_AS(in::gridgraph(0, 16, 1000, 10000, 1), std::invalid_argument);
}

TEST_CASE("max flow benchmark distributions", "[graph][benchmark_inputs]") {
	auto rmf = in::genrmf(3, 4, 1, 10000, 13502460);
	REQUIRE(rmf.vertex_count == 36);
	REQUIRE(rmf.arcs.size() == 123);
	std::vector<std::set<g::vertex_id>> permutations(3);
	for (auto const &a : rmf.arcs) {
		if (a.from / 9 == a.to / 9) {
			REQUIRE(a.capacity == 90000);
			REQUIRE((a.from + 1 == a.to || a.to + 1 == a.from || a.from + 3 == a.to || a.to + 3 == a.from));
		} else {
			REQUIRE(a.to / 9 == a.from / 9 + 1);
			REQUIRE(a.capacity >= 1);
			REQUIRE(a.capacity <= 10000);
			permutations[a.from / 9].insert(a.to);
		}
	}
	for (auto const &p : permutations) REQUIRE(p.size() == 9);
	auto rlg = in::washington_rlg(4, 8, 10000, 13502460);
	REQUIRE(rlg.vertex_count == 34);
	REQUIRE(rlg.arcs.size() == 92);
	std::set<std::pair<g::vertex_id, g::vertex_id>> pairs;
	for (auto const &a : rlg.arcs) {
		REQUIRE(pairs.insert({a.from, a.to}).second);
		if (a.from == rlg.source || a.to == rlg.sink)
			REQUIRE(a.capacity == 30000);
		else {
			REQUIRE((a.to - 1) / 4 == (a.from - 1) / 4 + 1);
			REQUIRE(a.capacity >= 1);
			REQUIRE(a.capacity <= 10000);
		}
	}
	auto line = in::washington_line(16, 4, 4, 13502460);
	pairs.clear();
	for (auto const &a : line.arcs) {
		REQUIRE(a.from < a.to);
		REQUIRE(pairs.insert({a.from, a.to}).second);
		if (a.from == line.source || a.to == line.sink)
			REQUIRE(a.capacity == 4000000);
		else {
			REQUIRE(a.to - a.from <= 16);
			REQUIRE(a.capacity >= 1);
			REQUIRE(a.capacity <= 1000000);
		}
	}
	for (std::size_t k : {2u, 4u, 16u, 64u}) {
		auto hard = in::ak(k);
		REQUIRE(hard.vertex_count == 4 * k + 6);
		REQUIRE(hard.arcs.size() == 6 * k + 7);
		// Independent Edmonds--Karp oracle also resolves the report's unverified value.
		REQUIRE(ex::max_flow_by_edmonds_karp(hard.vertex_count, hard.arcs, hard.source, hard.sink).value == std::int64_t(2 * k + 3));
		auto dinic = in::washington_dinic_killer(k);
		REQUIRE(dinic.arcs.size() == 2 * k - 3);
		REQUIRE(g::max_flow_value(dinic.vertex_count, dinic.arcs, dinic.source, dinic.sink) == std::int64_t(std::min(2 * k - 2, k + 1)));
		auto gold = in::washington_goldberg_killer(k);
		REQUIRE(gold.vertex_count == 3 * k + 3);
		REQUIRE(gold.arcs.size() == 4 * k + 1);
		REQUIRE(g::max_flow_value(gold.vertex_count, gold.arcs, gold.source, gold.sink) == std::int64_t(k));
	}
	auto dense = in::ac(32, 13502460), reverse = in::ac(32, 13502460, true);
	REQUIRE(dense.arcs.size() == 496);
	for (std::size_t i = 0; i < dense.arcs.size(); ++i) {
		auto const &a = dense.arcs[i];
		auto const &b = reverse.arcs[dense.arcs.size() - 1 - i];
		REQUIRE(a.from < a.to);
		REQUIRE(a.capacity >= 1);
		REQUIRE(a.capacity <= 1000000);
		REQUIRE((a.from == b.from && a.to == b.to && a.capacity == b.capacity));
	}
}

TEST_CASE("min cost benchmark feasibility and distributions", "[graph][benchmark_inputs]") {
	for (std::uint64_t seed : {13502460u, 69013527u, 91208735u}) {
		auto netgen = in::netgen(64, 512, 8, 8, 8000, seed);
		REQUIRE(netgen.arcs.size() == 512);
		std::set<std::pair<g::vertex_id, g::vertex_id>> pairs;
		std::int64_t total = 0, balance = 0;
		for (auto b : netgen.supplies) {
			total += b > 0 ? b : 0;
			balance += b;
		}
		REQUIRE(total == 8000);
		REQUIRE(balance == 0);
		for (auto const &a : netgen.arcs) {
			REQUIRE(pairs.insert({a.from, a.to}).second);
			REQUIRE(a.from != a.to);
			REQUIRE(a.from < 56);
			REQUIRE(a.to >= 8);
			REQUIRE(a.capacity >= 1);
			REQUIRE(a.cost >= 1);
			REQUIRE(a.cost <= 10000);
			if (a.capacity > 1000) REQUIRE(a.cost == 10000);
		}
		auto torus = in::goto_grid(64, 512, 1000, 10000, seed);
		auto extra = in::goto_grid(70, 560, 1000, 10000, seed);
		REQUIRE(torus.arcs.size() == 512);
		REQUIRE(extra.arcs.size() == 560);
		auto long_grid = in::gridgraph(4, 16, 1000, 10000, seed);
		auto wide_grid = in::gridgraph(16, 4, 1000, 10000, seed);
		REQUIRE(long_grid.arcs.size() == 116);
		REQUIRE(wide_grid.arcs.size() == 140);
		for (auto const &input : {netgen, torus, extra, long_grid, wide_grid}) {
			CAPTURE(seed, input.vertex_count);
			for (auto const &a : input.arcs) {
				REQUIRE(a.from < input.vertex_count);
				REQUIRE(a.to < input.vertex_count);
				REQUIRE(a.capacity >= 0);
				REQUIRE(a.cost >= 0);
			}
			auto expected = g::min_cost_feasible_flow(input.vertex_count, input.arcs, input.supplies);
			REQUIRE(expected.has_value());
			auto arcs = input.arcs;
			auto s = g::vertex_id(input.vertex_count), t = s + 1;
			for (g::vertex_id v = 0; v < input.vertex_count; ++v) {
				if (input.supplies[v] > 0) arcs.push_back({s, v, input.supplies[v], 0});
				if (input.supplies[v] < 0) arcs.push_back({v, t, -input.supplies[v], 0});
			}
			auto oracle = ex::min_cost_max_flow_by_spfa(input.vertex_count + 2, arcs, s, t);
			REQUIRE(oracle.value == expected->value);
			REQUIRE(oracle.cost == expected->cost);
		}
	}
}

TEST_CASE("DIMACS max reader validates records", "[graph][benchmark_inputs]") {
	struct temporary_file {
		std::filesystem::path path = std::filesystem::temp_directory_path() / ("atl-flow-reader-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".max");

		~temporary_file() {
			std::error_code error;
			std::filesystem::remove(path, error);
		}
	} file;

	REQUIRE_FALSE(in::read_dimacs_max(file.path));
	auto write = [&](char const *content) {
		std::ofstream output(file.path);
		output << content;
		REQUIRE(output.good());
	};
	write("c tiny parallel/zero-capacity example\np max 3 4\nn 1 s\nn 3 t\na 1 2 4\na 2 3 3\na 1 3 2\na 1 3 0\n");
	auto input = in::read_dimacs_max(file.path);
	REQUIRE(input.has_value());
	REQUIRE(input->vertex_count == 3);
	REQUIRE(input->source == 0);
	REQUIRE(input->sink == 2);
	REQUIRE(input->arcs.size() == 4);
	REQUIRE(g::max_flow_value(input->vertex_count, input->arcs, input->source, input->sink) == 5);
	// DTU-style arc lines with a reverse capacity: zero adds nothing, nonzero adds the arc v -> u.
	write("p max 3 3\nn 1 s\nn 3 t\na 1 2 4 0\na 3 2 0 3\na 1 3 1 0\n");
	input = in::read_dimacs_max(file.path);
	REQUIRE(input.has_value());
	REQUIRE(input->arcs.size() == 4);
	REQUIRE(g::max_flow_value(input->vertex_count, input->arcs, input->source, input->sink) == 4);
	for (auto content : {
			 "p max 2 1\nn 1 s\nn 2 t\na 0 2 1\n",
			 "p max 2 1\nn 1 s\nn 2 t\na 1 3 1\n",
			 "p max 2 1\nn 1 s\nn 2 t\na 1 2 -1\n",
			 "p max 2 1\nn 1 s\nn 2 t\na 1 2 9223372036854775808\n",
			 "p max 2 0\nn 1 s\nn 1 t\n",
			 "p max 2 0\nn 1 s\nn 1 s\nn 2 t\n",
			 "p max 2 0\nn 1 s\n",
			 "p max 2 1\nn 1 s\nn 2 t\n",
			 "p max 2 0\nn 1 s\nn 2 t\na 1 2 1\n",
			 "p sp 2 0\nn 1 s\nn 2 t\n",
			 "p max 2 0\np max 2 0\nn 1 s\nn 2 t\n",
			 "n 1 s\np max 2 0\nn 2 t\n",
			 "p max 2 0 extra\nn 1 s\nn 2 t\n",
			 "p max 2 1\nn 1 s\nn 2 t\na 1 2 1 -1\n",
			 "p max 2 1\nn 1 s\nn 2 t\na 1 2 1 0 0\n",
			 "p max 2 1\nn 1 s\nn 2 t\na 1 2 1 x\n"}) {
		CAPTURE(content);
		write(content);
		REQUIRE_THROWS_AS(in::read_dimacs_max(file.path), std::runtime_error);
	}
}
