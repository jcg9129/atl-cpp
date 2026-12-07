/** @file
 * @brief Independent C++ implementations of the nonnegative SPLIB distributions.
 * Acknowledgment: Boris V. Cherkassky, Andrew V. Goldberg and Tomasz Radzik,
 * SPLIB (1994), https://github.com/skvadrik/cherkassky_goldberg_radzik.
 * Permission to use free of charge is granted provided that proper
 * acknowledgments are given. Each instance uses its own std::mt19937_64;
 * random streams do not reproduce SPLIB bit for bit. Parallel arcs are allowed.
 */
#pragma once
#include <atl/graph/csr.hpp>
#include <atl/types/vertex.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace atl_bench {
	template<typename W>
		requires(std::integral<W> || std::floating_point<W>)
	struct shortest_path_input {
		std::size_t vertex_count;
		atl::graph::vertex_id source;
		std::vector<atl::graph::arc<W>> arcs;
	};

	/**
	 * @brief CGR Rand-4 / Rand-Len / Rand-1:4: n vertices, m >= n arcs,
	 * source 0, a Hamiltonian cycle of length-one arcs (-cl1), then m-n
	 * independent uniform distinct endpoint pairs. Random lengths are uniform
	 * integers in [0,max_len], except max_len=1 uses [1,1], matching Rand-Len's
	 * special -lm1 -ll1 invocation. Rand-4 and Rand-1:4 use max_len=10000.
	 * W can be double to measure floating heaps on the same distribution.
	 * Requires 2 <= n <= none, max_len >= 1 and lengths representable in W.
	 */
	template<typename W = int>
		requires(std::integral<W> || std::floating_point<W>)
	[[nodiscard]] shortest_path_input<W> sprand(std::size_t n, std::size_t m, std::int64_t max_len, std::uint64_t seed) {
		if (n < 2 || n > atl::graph::none || m < n || max_len < 1) throw std::invalid_argument("sprand parameters");
		std::mt19937_64 rng(seed);
		std::uniform_int_distribution<atl::graph::vertex_id> vertex(0, atl::graph::vertex_id(n - 1));
		std::uniform_int_distribution<std::int64_t> length(max_len == 1 ? 1 : 0, max_len);
		shortest_path_input<W> result{n, 0, {}};
		result.arcs.reserve(m);
		for (atl::graph::vertex_id u = 0; u < n; ++u) result.arcs.push_back({u, atl::graph::vertex_id((std::size_t(u) + 1) % n), W(1)});
		while (result.arcs.size() < m) {
			auto u = vertex(rng), v = vertex(rng);
			while (v == u) v = vertex(rng);
			result.arcs.push_back({u, v, W(length(rng))});
		}
		return result;
	}

	/**
	 * @brief SPGRID options for the nonnegative CGR families. Defaults reproduce
	 * Square/Wide/Long's -cl10000: double rings with lengths [0,10000], no
	 * extra arcs, aligned inter-layer arcs [1000,10000], ix=ih=in=1, no is.
	 * PHard uses -cc -cl1 -cm1 -ax64 -ix5 -ih5 -in0 -is1; extra lengths
	 * remain [0,100] (the source code default, despite the docs saying 10000).
	 * Inter-layer lengths multiply by in*dx (unless in=0), then is*dx*dx
	 * when present; they do not add these quantities. Source arcs are unscaled.
	 */
	struct spgrid_options {
		bool is_double_ring = true;
		std::int64_t layer_min = 0, layer_max = 10000;
		std::size_t extra_arcs = 0;
		std::int64_t extra_min = 0, extra_max = 100;
		std::int64_t inter_min = 1000, inter_max = 10000;
		std::size_t inter_arcs = 1, inter_step = 1;
		std::int64_t linear_multiplier = 1;
		std::optional<std::int64_t> square_multiplier;
	};

	/** @brief Exact options from inputs/grid_phard; use int64 distances. */
	[[nodiscard]] inline spgrid_options phard_options() {
		spgrid_options options;
		options.is_double_ring = false;
		options.layer_min = options.layer_max = 1;
		options.extra_arcs = 64;
		options.inter_arcs = options.inter_step = 5;
		options.linear_multiplier = 0;
		options.square_multiplier = 1;
		return options;
	}

	/**
	 * @brief CGR SPGRID: x layers of y vertices, ids layer*y+position, plus
	 * source x*y. Rings and extra random non-self arcs lie inside each layer.
	 * Each vertex connects forward to aligned positions in layers
	 * layer+1+k*inter_step for k in [0,inter_arcs), clipped at x.
	 * Source arcs reach every vertex of layer 0. Square uses (1024,1024),
	 * Wide (16,32768), Long (32768,16), PHard (8192,32).
	 * All bounds are inclusive; only nonnegative lengths/multipliers supported.
	 * Parameters must keep all products in int64_t and all lengths representable in W.
	 */
	template<typename W = int>
		requires(std::integral<W> || std::floating_point<W>)
	[[nodiscard]] shortest_path_input<W> spgrid(std::size_t x, std::size_t y, spgrid_options const &options, std::uint64_t seed) {
		if (x == 0 || y < 2 || x > (std::size_t(atl::graph::none) - 1) / y || options.inter_step == 0
			|| options.layer_min < 0 || options.layer_max < options.layer_min
			|| options.extra_min < 0 || options.extra_max < options.extra_min
			|| options.inter_min < 0 || options.inter_max < options.inter_min
			|| options.linear_multiplier < 0 || (options.square_multiplier && *options.square_multiplier < 0))
			throw std::invalid_argument("spgrid parameters");
		std::mt19937_64 rng(seed);
		std::uniform_int_distribution<std::int64_t> layer_length(options.layer_min, options.layer_max);
		std::uniform_int_distribution<std::int64_t> extra_length(options.extra_min, options.extra_max);
		std::uniform_int_distribution<std::int64_t> inter_length(options.inter_min, options.inter_max);
		std::uniform_int_distribution<std::size_t> position(0, y - 1);
		shortest_path_input<W> result{x * y + 1, atl::graph::vertex_id(x * y), {}};
		std::size_t arc_count = y + x * ((options.is_double_ring ? 2 : 1) * y + options.extra_arcs);
		for (std::size_t layer = 0; layer < x; ++layer)
			arc_count += y * (std::min)(options.inter_arcs, (x - layer - 1 + options.inter_step - 1) / options.inter_step);
		result.arcs.reserve(arc_count);
		auto add = [&](std::size_t u, std::size_t v, std::int64_t w) { result.arcs.push_back({atl::graph::vertex_id(u), atl::graph::vertex_id(v), W(w)}); };
		for (std::size_t layer = 0; layer < x; ++layer) {
			for (std::size_t p = 0; p < y; ++p) {
				auto u = layer * y + p, v = layer * y + (p + 1) % y;
				add(u, v, layer_length(rng));
				if (options.is_double_ring) add(v, u, layer_length(rng));
			}
			for (std::size_t k = 0; k < options.extra_arcs; ++k) {
				auto u = position(rng), v = position(rng);
				while (u == v) v = position(rng);
				add(layer * y + u, layer * y + v, extra_length(rng));
			}
		}
		for (std::size_t p = 0; p < y; ++p) add(result.source, p, inter_length(rng));
		for (std::size_t layer = 0; layer < x; ++layer)
			for (std::size_t k = 0, next = layer + 1; k < options.inter_arcs && next < x; ++k, next += options.inter_step)
				for (std::size_t p = 0; p < y; ++p) {
					auto w = inter_length(rng), dx = std::int64_t(next - layer);
					if (options.linear_multiplier != 0) w *= options.linear_multiplier * dx;
					if (options.square_multiplier) w *= *options.square_multiplier * dx * dx;
					add(layer * y + p, next * y + p, w);
				}
		return result;
	}

	/**
	 * @brief CGR Acyc-Pos (-cl1): n vertices, m >= n-1 arcs, source 0,
	 * a length-one Hamiltonian path, then m-(n-1) random distinct endpoint
	 * pairs oriented from the smaller to larger id; uniform lengths [0,max_len].
	 * An optional large race can use n=2^20, m=16n, max_len=10000.
	 * Requires 2 <= n <= none, max_len >= 0 and lengths representable in W.
	 */
	template<typename W = int>
		requires(std::integral<W> || std::floating_point<W>)
	[[nodiscard]] shortest_path_input<W> spacyc(std::size_t n, std::size_t m, std::int64_t max_len, std::uint64_t seed) {
		if (n < 2 || n > atl::graph::none || m < n - 1 || max_len < 0) throw std::invalid_argument("spacyc parameters");
		std::mt19937_64 rng(seed);
		std::uniform_int_distribution<atl::graph::vertex_id> vertex(0, atl::graph::vertex_id(n - 1));
		std::uniform_int_distribution<std::int64_t> length(0, max_len);
		shortest_path_input<W> result{n, 0, {}};
		result.arcs.reserve(m);
		for (atl::graph::vertex_id u = 1; u < n; ++u) result.arcs.push_back({u - 1, u, W(1)});
		while (result.arcs.size() < m) {
			auto u = vertex(rng), v = vertex(rng);
			while (u == v) v = vertex(rng);
			if (u > v) std::swap(u, v);
			result.arcs.push_back({u, v, W(length(rng))});
		}
		return result;
	}

	/**
	 * @brief Read plain DIMACS 9 .gr (p sp n m; a u v w), translating 1-based
	 * ids to 0-based and selecting source 0. Missing/unreadable files return
	 * nullopt; malformed files (including negative weights) throw runtime_error.
	 * Uses int64 weights/distances so road path sums need not fit int.
	 */
	[[nodiscard]] inline std::optional<shortest_path_input<std::int64_t>> read_dimacs_gr(std::filesystem::path const &path) {
		std::ifstream file(path);
		if (!file) return std::nullopt;
		shortest_path_input<std::int64_t> result{0, 0, {}};
		std::size_t arc_count = 0;
		std::string line;
		auto malformed = [] { throw std::runtime_error("malformed DIMACS .gr file"); };
		while (std::getline(file, line)) {
			std::istringstream fields(line);
			char kind = 0;
			if (!(fields >> kind) || kind == 'c') continue;
			if (kind == 'p') {
				std::string problem;
				if (result.vertex_count != 0 || !(fields >> problem >> result.vertex_count >> arc_count)
					|| problem != "sp" || result.vertex_count == 0 || result.vertex_count > atl::graph::none) malformed();
				result.arcs.reserve(arc_count);
			} else if (kind == 'a') {
				std::size_t u = 0, v = 0;
				std::int64_t w = 0;
				if (!(fields >> u >> v >> w) || u == 0 || v == 0 || u > result.vertex_count || v > result.vertex_count || w < 0
					|| result.arcs.size() >= arc_count) malformed();
				result.arcs.push_back({atl::graph::vertex_id(u - 1), atl::graph::vertex_id(v - 1), w});
			} else
				malformed();
			std::string extra;
			if (fields >> extra) malformed();
		}
		if (file.bad()) return std::nullopt;
		if (result.vertex_count == 0 || result.arcs.size() != arc_count) malformed();
		return result;
	}
}
