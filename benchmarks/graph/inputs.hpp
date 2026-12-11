/** @file
 * @brief Independent implementations of sourced shortest-path and flow distributions.
 * Acknowledgment: Boris V. Cherkassky, Andrew V. Goldberg and Tomasz Radzik,
 * SPLIB (1994), https://github.com/skvadrik/cherkassky_goldberg_radzik.
 * Permission to use free of charge is granted provided that proper
 * acknowledgments are given. Each instance uses its own std::mt19937_64;
 * random streams do not reproduce SPLIB bit for bit. Parallel arcs are allowed.
 */
#pragma once
#include <atl/graph/csr.hpp>
#include <atl/graph/max_flow.hpp>
#include <atl/types/vertex.hpp>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace atl_bench {
	struct graph_input {
		std::size_t vertex_count;
		std::vector<atl::graph::arc<>> arcs;
	};

	namespace input_detail {
		// Rejection sampling and Fisher-Yates have a specified integer stream,
		// unlike standard-library distributions and shuffle implementations.
		inline std::uint64_t bounded(std::mt19937_64 &rng, std::uint64_t bound) {
			auto const threshold = (std::uint64_t(0) - bound) % bound;
			for (;;) {
				auto const value = rng();
				if (value >= threshold) return value % bound;
			}
		}

		template<typename T>
		void shuffle(std::vector<T> &values, std::mt19937_64 &rng) {
			for (std::size_t i = values.size(); i > 1; --i)
				std::swap(values[i - 1], values[static_cast<std::size_t>(bounded(rng, static_cast<std::uint64_t>(i)))]);
		}

		inline auto permutation(std::size_t n, std::mt19937_64 &rng) {
			std::vector<atl::graph::vertex_id> labels(n);
			for (std::size_t i = 0; i < n; ++i) labels[i] = static_cast<atl::graph::vertex_id>(i);
			shuffle(labels, rng);
			return labels;
		}
	}

	/** @brief Graph500-style R-MAT: n=2^scale, 16n arcs, quadrants
	 * (a,b,c,d)=(0.57,0.19,0.19,0.05), independently permuted labels and
	 * shuffled arcs. Duplicates and self-loops are kept: these algorithms
	 * accept multigraphs. DAG mode drops loops, orients by permuted label,
	 * then applies a second permutation so labels are not a topological order.
	 * Every random choice uses integer arithmetic for cross-library determinism.
	 */
	[[nodiscard]] inline graph_input rmat(unsigned scale, bool dag = false, std::uint64_t seed = 7) {
		if (scale == 0 || scale > 26) throw std::invalid_argument("rmat scale");
		auto const n = std::size_t(1) << scale;
		std::mt19937_64 rng(seed);
		graph_input result{n, {}};
		result.arcs.reserve(16 * n);
		for (std::size_t i = 0; i < 16 * n; ++i) {
			atl::graph::vertex_id u = 0, v = 0;
			for (unsigned bit = scale; bit != 0; --bit) {
				auto const quadrant = input_detail::bounded(rng, 100);
				auto const mask = atl::graph::vertex_id(1) << (bit - 1);
				if (quadrant >= 76) u |= mask;
				if ((quadrant >= 57 && quadrant < 76) || quadrant >= 95) v |= mask;
			}
			result.arcs.push_back({u, v});
		}
		auto const labels = input_detail::permutation(n, rng);
		for (auto &arc : result.arcs) {
			arc.from = labels[arc.from];
			arc.to = labels[arc.to];
			if (dag && arc.from > arc.to) std::swap(arc.from, arc.to);
		}
		if (dag) {
			std::erase_if(result.arcs, [](auto const &arc) { return arc.from == arc.to; });
			auto const relabel = input_detail::permutation(n, rng);
			for (auto &arc : result.arcs) {
				arc.from = relabel[arc.from];
				arc.to = relabel[arc.to];
			}
		}
		input_detail::shuffle(result.arcs, rng);
		return result;
	}

	/** @brief Plain SNAP edge lists, with # comments. IDs are compacted to
	 * 0..n-1 in order of first appearance (from, then to); duplicate lines
	 * and self-loops are retained. Missing/unreadable files return nullopt;
	 * malformed records throw, including negative IDs and trailing fields.
	 */
	[[nodiscard]] inline std::optional<graph_input> read_snap(std::istream &file) {
		graph_input result{0, {}};
		std::unordered_map<std::uint64_t, atl::graph::vertex_id> ids;
		auto compact = [&](std::uint64_t id) {
			auto found = ids.find(id);
			if (found != ids.end()) return found->second;
			if (ids.size() >= atl::graph::none) throw std::runtime_error("too many SNAP vertices");
			auto const v = static_cast<atl::graph::vertex_id>(ids.size());
			ids.emplace(id, v);
			return v;
		};
		std::string line;
		while (std::getline(file, line)) {
			std::istringstream fields(line);
			fields >> std::ws;
			if (fields.eof() || fields.peek() == '#') continue;
			std::uint64_t u = 0, v = 0;
			if (fields.peek() == '-' || !(fields >> u >> std::ws) || fields.peek() == '-' || !(fields >> v))
				throw std::runtime_error("malformed SNAP edge list");
			std::string extra;
			if (fields >> extra) throw std::runtime_error("malformed SNAP edge list");
			// Separate statements specify first-appearance order independently
			// of function argument evaluation order.
			auto const from = compact(u);
			auto const to = compact(v);
			result.arcs.push_back({from, to});
		}
		if (file.bad()) return std::nullopt;
		result.vertex_count = ids.size();
		return result;
	}

	[[nodiscard]] inline std::optional<graph_input> read_snap(std::filesystem::path const &path) {
		std::ifstream file(path);
		if (!file) return std::nullopt;
		return read_snap(file);
	}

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

	struct max_flow_input {
		std::size_t vertex_count;
		atl::graph::vertex_id source, sink;
		std::vector<atl::graph::flow_arc<std::int64_t>> arcs;
	};

	struct min_cost_flow_input {
		std::size_t vertex_count;
		std::vector<atl::graph::flow_arc<std::int64_t, std::int64_t>> arcs;
		std::vector<std::int64_t> supplies;
	};

	namespace flow_detail {
		inline void check_vertices(std::size_t n) {
			if (n < 2 || n >= (std::size_t(1) << 31)) throw std::invalid_argument("flow vertex count");
		}

		inline std::size_t product(std::size_t a, std::size_t b, std::size_t extra = 0) {
			if (a == 0 || b == 0 || extra >= (std::size_t(1) << 31)
				|| a > ((std::size_t(1) << 31) - 1 - extra) / b) throw std::invalid_argument("flow dimensions");
			return a * b + extra;
		}

		inline void add(max_flow_input &g, std::size_t u, std::size_t v, std::int64_t cap) {
			g.arcs.push_back({atl::graph::vertex_id(u), atl::graph::vertex_id(v), cap});
		}

		inline void add(min_cost_flow_input &g, std::size_t u, std::size_t v, std::int64_t cap, std::int64_t cost) {
			g.arcs.push_back({atl::graph::vertex_id(u), atl::graph::vertex_id(v), cap, cost});
		}
	}

	/**
	 * @brief Goldfarb--Grigoriadis GENRMF (Badics, 1991), independently implemented
	 * from the distribution in DIMACS generators/network/genrmf/genrmf.c.
	 * a >= 1 is the square frame side, b >= 1 the depth; n=a*a*b >= 2.
	 * Source/sink are opposite corners of the first/last frame. In-frame arcs
	 * have FIXED capacity c2*a*a; forward random-permutation arcs use U[c1,c2].
	 * This follows both archived implementations, rather than CATS's reversed
	 * capacity description. Requires 1 <= c1 <= c2 and 4*c2*n fitting int64.
	 * Study sizes N=2^x: Long a=round(N^(1/4)), b=round(N^(1/2));
	 * Wide a=round(N^(2/5)), b=round(N^(1/5)). See docs/max-flow.md.
	 * std::mt19937_64 and ranges::shuffle replace drand48, including its seed bug.
	 */
	[[nodiscard]] inline max_flow_input genrmf(std::size_t a, std::size_t b, std::int64_t c1, std::int64_t c2, std::uint64_t seed) {
		auto frame = flow_detail::product(a, a), n = flow_detail::product(frame, b);
		flow_detail::check_vertices(n);
		if (c1 < 1 || c2 < c1 || c2 > std::numeric_limits<std::int64_t>::max() / 4 / std::int64_t(n)) throw std::invalid_argument("genrmf capacities");
		max_flow_input result{n, 0, atl::graph::vertex_id(n - 1), {}};
		result.arcs.reserve(5 * n - 4 * a * b - frame);
		std::mt19937_64 rng(seed);
		std::uniform_int_distribution<std::int64_t> capacity(c1, c2);
		std::vector<std::size_t> permutation(frame);
		for (std::size_t z = 0; z < b; ++z) {
			for (std::size_t i = 0; i < frame; ++i) permutation[i] = i;
			if (z + 1 < b) std::ranges::shuffle(permutation, rng);
			for (std::size_t x = 0; x < a; ++x)
				for (std::size_t y = 0; y < a; ++y) {
					auto u = z * frame + x * a + y;
					if (z + 1 < b) flow_detail::add(result, u, (z + 1) * frame + permutation[x * a + y], capacity(rng));
					if (y + 1 < a) flow_detail::add(result, u, u + 1, c2 * std::int64_t(frame));
					if (y > 0) flow_detail::add(result, u, u - 1, c2 * std::int64_t(frame));
					if (x + 1 < a) flow_detail::add(result, u, u + a, c2 * std::int64_t(frame));
					if (x > 0) flow_detail::add(result, u, u - a, c2 * std::int64_t(frame));
				}
		}
		return result;
	}

	/**
	 * @brief Washington mode 2, seminar students of Richard Anderson (DIMACS
	 * generators/network/washington; CATS v2.2). rows >= 3 vertices per level,
	 * cols >= 1 levels, plus terminals 0 and n-1. Three DISTINCT uniform targets
	 * in the next level, caps U[1,cap]; terminal caps fixed 3*cap, following code
	 * rather than the CATS page. Requires cap >= 1 and 3*rows*cap fitting int64.
	 * RLG-Long (rows,cols)=(64,N/64), RLG-Wide (N/64,64), cap=10000.
	 */
	[[nodiscard]] inline max_flow_input washington_rlg(std::size_t rows, std::size_t cols, std::int64_t cap, std::uint64_t seed) {
		auto n = flow_detail::product(rows, cols, 2);
		if (rows < 3 || cap < 1 || cap > std::numeric_limits<std::int64_t>::max() / 3 / std::int64_t(rows)) throw std::invalid_argument("washington rlg parameters");
		max_flow_input result{n, 0, atl::graph::vertex_id(n - 1), {}};
		result.arcs.reserve(3 * rows * (cols - 1) + 2 * rows);
		std::mt19937_64 rng(seed);
		std::uniform_int_distribution<std::size_t> position(0, rows - 1);
		std::uniform_int_distribution<std::int64_t> capacity(1, cap);
		for (std::size_t r = 0; r < rows; ++r) {
			flow_detail::add(result, 0, 1 + r, 3 * cap);
			flow_detail::add(result, 1 + (cols - 1) * rows + r, n - 1, 3 * cap);
		}
		for (std::size_t level = 0; level + 1 < cols; ++level)
			for (std::size_t r = 0; r < rows; ++r) {
				std::vector<std::size_t> targets;
				while (targets.size() < 3) {
					auto v = position(rng);
					if (std::ranges::find(targets, v) == targets.end()) targets.push_back(v);
				}
				for (auto v : targets) flow_detail::add(result, 1 + level * rows + r, 1 + (level + 1) * rows + v, capacity(rng));
			}
		return result;
	}

	/**
	 * @brief Washington mode 6, CATS basic line: rows*cols internal vertices,
	 * source 0, sink n-1. Each i chooses degree distinct offsets U[1,cols*degree],
	 * keeping i+offset < sink, caps U[1,1000000]. Terminal arcs to the first/last
	 * cols vertices have degree*1000000 capacity (the corrected CATS value).
	 * Distinct offsets imply no parallel pair, so Washington's capacity merging
	 * is a no-op. Line-Moderate: (rows,cols,degree)=(N/4,4,round(sqrt(N)/4)).
	 * Requires positive dimensions/degree, degree <= rows*cols, and terminal
	 * capacity sum fitting int64. Source: washington.c, as washington_rlg.
	 */
	[[nodiscard]] inline max_flow_input washington_line(std::size_t rows, std::size_t cols, std::size_t degree, std::uint64_t seed) {
		auto n = flow_detail::product(rows, cols, 2);
		if (degree == 0 || degree > n - 2 || degree > std::size_t(std::numeric_limits<std::int64_t>::max() / 1000000) / cols) throw std::invalid_argument("washington line degree");
		max_flow_input result{n, 0, atl::graph::vertex_id(n - 1), {}};
		std::mt19937_64 rng(seed);
		std::uniform_int_distribution<std::size_t> offset(1, cols * degree);
		std::uniform_int_distribution<std::int64_t> capacity(1, 1000000);
		for (std::size_t i = 1; i <= cols; ++i) {
			flow_detail::add(result, 0, i, std::int64_t(degree) * 1000000);
			flow_detail::add(result, n - 1 - i, n - 1, std::int64_t(degree) * 1000000);
		}
		for (std::size_t i = 1; i + 1 < n; ++i) {
			std::vector<std::size_t> offsets;
			while (offsets.size() < degree) {
				auto o = offset(rng);
				if (std::ranges::find(offsets, o) == offsets.end()) offsets.push_back(o);
			}
			for (auto o : offsets)
				if (o < n - 1 - i) flow_detail::add(result, i, i + o, capacity(rng));
		}
		return result;
	}

	/** @brief Washington mode 9 (Anderson seminar): n >= 2, n-capacity chain
	 * plus unit shortcuts i -> sink, i < n-2; Dinic needs n-1 phases.
	 */
	[[nodiscard]] inline max_flow_input washington_dinic_killer(std::size_t n) {
		flow_detail::check_vertices(n);
		max_flow_input result{n, 0, atl::graph::vertex_id(n - 1), {}};
		for (std::size_t i = 0; i + 1 < n; ++i) flow_detail::add(result, i, i + 1, std::int64_t(n));
		for (std::size_t i = 0; i + 2 < n; ++i) flow_detail::add(result, i, n - 1, 1);
		return result;
	}

	/** @brief Washington mode 10 (Anderson seminar): parameter k >= 1,
	 * 3k+3 vertices and 4k+1 arcs; unit bottlenecks followed by a k-arc chain,
	 * intended to stress Goldberg's original push-relabel method.
	 */
	[[nodiscard]] inline max_flow_input washington_goldberg_killer(std::size_t k) {
		auto n = flow_detail::product(3, k, 3);
		max_flow_input result{n, 0, atl::graph::vertex_id(n - 1), {}};
		flow_detail::add(result, 0, 1, std::int64_t(k));
		for (std::size_t i = 2; i <= k + 1; ++i) {
			flow_detail::add(result, 1, i, std::int64_t(k));
			flow_detail::add(result, i, i + k, 1);
			flow_detail::add(result, i + k, 2 * k + 2, std::int64_t(k));
		}
		for (std::size_t i = 2 * k + 2; i + 1 < n; ++i) flow_detail::add(result, i, i + 1, std::int64_t(k));
		return result;
	}

	/**
	 * @brief Cherkassky--Goldberg AK (Stanford, 1994), deterministic, k >= 2,
	 * 4k+6 vertices, 6k+7 arcs, source 0, sink 1; original arc order retained.
	 * Independent implementation from CATS gens/ak/ak.c's two path gadgets.
	 * The report's UNVERIFIED counts are checked in tests, as is value 2k+3
	 * for k below the fixed 1000000-capacity terminal bottlenecks.
	 */
	[[nodiscard]] inline max_flow_input ak(std::size_t k) {
		auto n = flow_detail::product(4, k, 6);
		if (k < 2) throw std::invalid_argument("ak parameter");
		max_flow_input result{n, 0, 1, {}};
		auto add = [&](std::size_t u, std::size_t v, std::int64_t cap) { flow_detail::add(result, u - 1, v - 1, cap); };
		for (std::size_t i = 0; i < k; ++i) {
			add(i + 3, i + 4, std::int64_t(k - i + 1));
			add(i + 3, k + 4, 1);
		}
		add(k + 3, 2 * k + 4, 1);
		add(k + 3, k + 4, 1);
		for (std::size_t i = k + 3; i <= 2 * k + 2; ++i) add(i + 1, i + 2, std::int64_t(k + 1));
		auto d = 2 * k + 4;
		for (std::size_t i = d; i <= 2 * k + d; ++i) add(i + 1, i + 2, std::int64_t(k));
		for (std::size_t i = 0; i < k; ++i) add(i + d + 1, 2 * k + 2 - i + d, 1);
		add(1, 3, 1000000);
		add(1, d + 1, 1000000);
		add(d, 2, 1000000);
		add(4 * k + 6, 2, 1000000);
		return result;
	}

	/** @brief Waissi/Setubal AC (DIMACS ac.c, 1991): complete DAG, n >= 2,
	 * capacities U[1,1000000], source 0, sink n-1. Increasing p-major order;
	 * is_reverse_order reverses the arc list without changing the graph.
	 */
	[[nodiscard]] inline max_flow_input ac(std::size_t n, std::uint64_t seed, bool is_reverse_order = false) {
		flow_detail::check_vertices(n);
		max_flow_input result{n, 0, atl::graph::vertex_id(n - 1), {}};
		result.arcs.reserve(n * (n - 1) / 2);
		std::mt19937_64 rng(seed);
		std::uniform_int_distribution<std::int64_t> capacity(1, 1000000);
		for (std::size_t u = 0; u < n; ++u)
			for (std::size_t v = u + 1; v < n; ++v) flow_detail::add(result, u, v, capacity(rng));
		if (is_reverse_order) std::ranges::reverse(result.arcs);
		return result;
	}

	/**
	 * @brief Read DIMACS .max: p max n m; n id s|t; a u v cap. Translates
	 * 1-based ids to 0-based, retains parallel/zero-capacity arcs. Missing or
	 * unreadable files return nullopt; malformed files throw runtime_error.
	 * Requires exactly one distinct source and sink, exactly m nonnegative
	 * int64 capacities, valid endpoints and n < 2^31 (the max-flow engine bound).
	 */
	[[nodiscard]] inline std::optional<max_flow_input> read_dimacs_max(std::filesystem::path const &path) {
		std::ifstream file(path);
		if (!file) return std::nullopt;
		max_flow_input result{0, atl::graph::none, atl::graph::none, {}};
		std::size_t arc_count = 0, arc_lines = 0;
		std::string line;
		auto malformed = [] { throw std::runtime_error("malformed DIMACS .max file"); };
		while (std::getline(file, line)) {
			std::istringstream fields(line);
			char kind = 0;
			if (!(fields >> kind) || kind == 'c') continue;
			if (kind == 'p') {
				std::string problem;
				if (result.vertex_count != 0 || !(fields >> problem >> result.vertex_count >> arc_count)
					|| problem != "max" || result.vertex_count < 2 || result.vertex_count >= (std::size_t(1) << 31)
					|| arc_count > std::numeric_limits<std::uint32_t>::max() / 2) malformed();
				result.arcs.reserve(arc_count);
			} else if (kind == 'n') {
				std::size_t id = 0;
				char terminal = 0;
				if (!(fields >> id >> terminal) || id == 0 || id > result.vertex_count || (terminal != 's' && terminal != 't')) malformed();
				auto &target = terminal == 's' ? result.source : result.sink;
				if (target != atl::graph::none) malformed();
				target = atl::graph::vertex_id(id - 1);
			} else if (kind == 'a') {
				std::size_t u = 0, v = 0;
				std::int64_t cap = 0;
				if (!(fields >> u >> v >> cap) || u == 0 || v == 0 || u > result.vertex_count || v > result.vertex_count
					|| cap < 0 || arc_lines >= arc_count) malformed();
				// The DTU instances write some arcs as `a u v cap reverse_cap` (their BK-style export); a nonzero
				// reverse capacity becomes its own arc v -> u. The header counts arc lines.
				std::int64_t reverse_cap = 0;
				if (!(fields >> std::ws).eof() && (!(fields >> reverse_cap) || reverse_cap < 0)) malformed();
				++arc_lines;
				flow_detail::add(result, u - 1, v - 1, cap);
				if (reverse_cap != 0) flow_detail::add(result, v - 1, u - 1, reverse_cap);
			} else
				malformed();
			std::string extra;
			if (fields >> extra) malformed();
		}
		if (file.bad()) return std::nullopt;
		if (result.vertex_count == 0 || arc_lines != arc_count || result.source == atl::graph::none
			|| result.sink == atl::graph::none || result.source == result.sink) malformed();
		return result;
	}

	/**
	 * @brief Klingman--Napier--Stutz NETGEN-8 distribution (1974), independently
	 * implemented from the DIMACS NETGEN description and Kiraly--Kovacs (2012).
	 * n vertices, s pure sources and t pure sinks (both >= 2), m distinct arcs;
	 * positive total supply >= s, no transshipment terminals. Default study
	 * parameters: s=t=floor(sqrt(n)), m=8n, supply=1000s; costs U[1,10000],
	 * 100% capacitated, 100% high-cost skeleton. Skeleton capacity is the
	 * originating source's supply (possibly >1000), NOT U[1,1000]; rubbish
	 * capacities alone use U[1,1000], following netgen-bcjl's code.
	 * 60% of shuffled transshipment nodes go round-robin into source chains,
	 * the rest to random chains. Random chain-to-sink branches split supplies;
	 * the final source also covers every previously unused sink. Extra heads
	 * exclude pure sources; pure sinks have no outgoing arcs. std::mt19937_64
	 * replaces the original Lehmer stream; this is not bit-for-bit NETGEN.
	 * Other densities and total supply (e.g. LO-8's 10s) are selectable cheaply.
	 */
	[[nodiscard]] inline min_cost_flow_input netgen(std::size_t n, std::size_t m, std::size_t s, std::size_t t, std::int64_t supply, std::uint64_t seed) {
		flow_detail::check_vertices(n);
		if (s < 2 || t < 2 || s > n || t >= n - s || supply < std::int64_t(s)
			|| m < n || m > (n - t) * (n - s - 1) + s) throw std::invalid_argument("netgen parameters");
		min_cost_flow_input result{n, {}, std::vector<std::int64_t>(n)};
		std::mt19937_64 rng(seed);
		auto draw = [&](std::size_t lo, std::size_t hi) { return std::uniform_int_distribution<std::size_t>(lo, hi)(rng); };
		std::uniform_int_distribution<std::int64_t> share(1, supply / std::int64_t(s));
		for (std::size_t i = 0; i < s; ++i) {
			auto part = share(rng);
			result.supplies[i] += part;
			result.supplies[draw(0, s - 1)] += supply / std::int64_t(s) - part;
		}
		result.supplies[draw(0, s - 1)] += supply % std::int64_t(s);
		std::vector<std::size_t> nodes(n - s - t);
		for (std::size_t i = 0; i < nodes.size(); ++i) nodes[i] = s + i;
		std::ranges::shuffle(nodes, rng);
		std::vector<std::vector<std::size_t>> chains(s), heads(n - t);
		for (std::size_t i = 0; i < s; ++i) chains[i].push_back(i);
		for (std::size_t i = 0; i < nodes.size(); ++i) chains[i < nodes.size() * 6 / 10 ? i % s : draw(0, s - 1)].push_back(nodes[i]);
		auto skeleton = [&](std::size_t u, std::size_t v, std::int64_t cap) {
			flow_detail::add(result, u, v, cap, 10000);
			heads[u].push_back(v);
		};
		std::vector<std::size_t> tails;
		for (std::size_t i = 0; i < s; ++i) {
			auto const &chain = chains[i];
			for (std::size_t j = 1; j < chain.size(); ++j) skeleton(chain[j - 1], chain[j], result.supplies[i]);
			auto count = std::clamp(2 * (chain.size() - 1) * t / nodes.size(), std::size_t(2), t);
			std::vector<std::size_t> sinks;
			while (sinks.size() < count) {
				auto v = draw(n - t, n - 1);
				if (std::ranges::find(sinks, v) == sinks.end()) sinks.push_back(v);
			}
			if (i + 1 == s)
				for (std::size_t v = n - t; v < n; ++v)
					if (result.supplies[v] == 0 && std::ranges::find(sinks, v) == sinks.end()) sinks.push_back(v);
			// Pairwise random splits conserve the source's entire supply, even
			// when some selected sinks receive zero (as in the original).
			std::vector<std::int64_t> demand(sinks.size());
			auto per_sink = result.supplies[i] / std::int64_t(sinks.size());
			for (std::size_t j = 0; j < sinks.size(); ++j) {
				auto part = std::uniform_int_distribution<std::int64_t>(per_sink > 0 ? 1 : 0, per_sink)(rng);
				demand[j] += part;
				demand[draw(0, sinks.size() - 1)] += per_sink - part;
			}
			demand[draw(0, sinks.size() - 1)] += result.supplies[i] % std::int64_t(sinks.size());
			for (std::size_t j = 0; j < sinks.size(); ++j) {
				result.supplies[sinks[j]] -= demand[j];
				skeleton(chain[draw(0, chain.size() - 1)], sinks[j], result.supplies[i]);
			}
			tails.insert(tails.end(), chain.begin(), chain.end());
		}
		if (result.arcs.size() > m) throw std::invalid_argument("netgen arc budget below skeleton");
		std::size_t available = (n - t) * (n - s - 1) + s - result.arcs.size();
		for (std::size_t i = 0; i < tails.size(); ++i) {
			auto u = tails[i], remaining = m - result.arcs.size();
			std::vector<std::size_t> candidates;
			for (std::size_t v = s; v < n; ++v)
				if (v != u && std::ranges::find(heads[u], v) == heads[u].end()) candidates.push_back(v);
			available -= candidates.size();
			auto average = remaining / (tails.size() - i);
			auto count = remaining == 0 ? 0 : draw(1, std::max(std::size_t(1), 2 * (average > 0 ? average - 1 : 0)));
			count = std::min({std::max(count, remaining > available ? remaining - available : 0), remaining, candidates.size()});
			std::ranges::shuffle(candidates, rng);
			for (std::size_t j = 0; j < count; ++j) {
				auto c = std::int64_t(draw(1, 1000)), w = std::int64_t(draw(1, 10000));
				flow_detail::add(result, u, candidates[j], c, w);
			}
		}
		return result;
	}

	/**
	 * @brief Goldberg GOTO (1991), independent grid-on-torus implementation.
	 * Acknowledgment: Andrew V. Goldberg, copyright 1991, use permitted subject
	 * to proper acknowledgment. Source: DIMACS generators/network/grid-on-torus.
	 * n >= 15, 6n <= m <= floor(n^(5/3)); cap,cost >= 8, study values 1000,10000.
	 * Papers' cap/cost ordering is used, despite LEMON scripts' reversed order
	 * (UNVERIFIED discrepancy). n vertices, m arcs including the feasibility
	 * snake, one supply at 0 and one demand at x*y-1.
	 * UNVERIFIED degree/shape loop details: choose the largest cube base y,
	 * grow x then y while x*y <= n; maximize (xdeg,ydeg)=(d*d,d) first, then
	 * each independently, accounting for split wrap arcs and the return snake
	 * in the budget. This is the plausible budget-preserving interpretation
	 * of the report, rather than a claim of bit-identical archived output.
	 * Extra nodes form a source-to-sink path (ceil(sqrt(cap)), cost/2);
	 * remaining chords touch an extra node when present, otherwise grid nodes.
	 * The original 10^8-modulus RNG and upper-exclusive U' are retained.
	 */
	[[nodiscard]] inline min_cost_flow_input goto_grid(std::size_t n, std::size_t m, std::int64_t cap, std::int64_t cost, std::uint64_t seed) {
		flow_detail::check_vertices(n);
		if (n < 15 || m < 6 * n || m > std::numeric_limits<std::uint32_t>::max() / 2 || double(m) > std::pow(double(n), 5.0 / 3.0) || cap < 8 || cost < 8
			|| cap > 100000000 || cost > 100000000) throw std::invalid_argument("goto parameters");
		std::size_t y = 1;
		while ((y + 1) * (y + 1) * (y + 1) <= n) ++y;
		std::size_t x = y * y;
		while ((x + 1) * y <= n) ++x;
		while (x * (y + 1) <= n) ++y;
		auto grid = x * y, extra = n - grid;
		auto arc_count = [&](std::size_t xd, std::size_t yd) { return grid * (xd + yd) + y * xd * (xd + 1) / 2 + grid - 1 + (extra ? extra + 1 : 0); };
		std::size_t xd = 1, yd = 1;
		for (std::size_t d = 2; d < y && d * d < x && arc_count(d * d, d) <= m; ++d) {
			xd = d * d;
			yd = d;
		}
		while (xd + 1 < x && arc_count(xd + 1, yd) <= m) ++xd;
		while (yd + 1 < y && arc_count(xd, yd + 1) <= m) ++yd;
		min_cost_flow_input result{n, {}, std::vector<std::int64_t>(n)};
		std::uint64_t state = seed % 100000000;
		auto draw = [&](std::int64_t lo, std::int64_t hi) {
			state = (state * 13415821 + 1) % 100000000;
			return lo + std::int64_t(state * std::uint64_t(hi - lo) / 100000000);
		};
		auto alpha = std::pow(double(cap), 1.0 / double(std::max(xd, yd) + 2));
		auto capacity = [&](std::size_t length) { return std::int64_t(std::ceil(double(draw(1, cap)) / std::pow(alpha, double(length - 1)))); };
		std::int64_t supply = 0;
		for (std::size_t i = 0; i < x; ++i)
			for (std::size_t j = 0; j < y; ++j) {
				auto u = i * y + j;
				for (std::size_t k = 1; k <= xd; ++k) {
					auto z = (i + k) % x, v = z * y + j;
					auto c = capacity(k), w = draw(0, cost);
					if (z <= i) {
						flow_detail::add(result, u, grid - 1, c, w);
						flow_detail::add(result, 0, v, c, w);
						supply += c;
					} else
						flow_detail::add(result, u, v, c, w);
				}
				for (std::size_t k = 1; k <= yd; ++k) {
					auto c = draw(1, cap), w = draw(0, 8);
					flow_detail::add(result, u, i * y + (j + k) % y, c, w);
				}
			}
		if (extra) {
			auto small_cap = std::int64_t(std::ceil(std::sqrt(double(cap))));
			flow_detail::add(result, 0, grid, small_cap, cost / 2);
			for (std::size_t u = grid; u + 1 < n; ++u) flow_detail::add(result, u, u + 1, small_cap, cost / 2);
			flow_detail::add(result, n - 1, grid - 1, small_cap, cost / 2);
		}
		for (std::size_t u = 0; u + 1 < grid; ++u) flow_detail::add(result, u, u + 1, supply, cost / std::int64_t(y));
		while (result.arcs.size() < m) {
			auto u = std::size_t(draw(0, std::int64_t(extra ? n : grid)));
			auto v = std::size_t(draw(std::int64_t(extra ? grid : 0), std::int64_t(n)));
			if (u == v) continue;
			if (extra && draw(0, 2) != 0) std::swap(u, v);
			auto c = capacity(xd), w = draw(0, 8);
			flow_detail::add(result, u, v, c, w);
		}
		result.supplies[0] = supply;
		result.supplies[grid - 1] = -supply;
		return result;
	}

	/**
	 * @brief Resende--Veiga GRIDGRAPH (DIMACS ggraph1.f; Kovacs 2015): h rows,
	 * w columns plus source h*w and sink h*w+1. Right/down arcs, capacities
	 * U[1,cap] (ggraph1.f's positive-capacity variant), costs U[0,cost]. Zero-cost
	 * terminal arcs enter the first and leave the last column; their finite
	 * infinity h*cap bounds a horizontal cut. Supply equals computed max flow.
	 * h >= 1, w >= 2, cap >= 1, cost >= 0, h*h*cap must fit int64.
	 * LEMON GRID-LONG: (h,w)=(16,N/16); GRID-WIDE: (N/16,16), cap=1000,cost=10000.
	 * The report only read the original Fortran header; use the stated right/
	 * down topology and positive-capacity variant, with independent mt19937_64.
	 */
	[[nodiscard]] inline min_cost_flow_input gridgraph(std::size_t h, std::size_t w, std::int64_t cap, std::int64_t cost, std::uint64_t seed) {
		auto n = flow_detail::product(h, w, 2);
		if (h * w < 2 || w < 2 || cap < 1 || cost < 0 || cap > std::numeric_limits<std::int64_t>::max() / std::int64_t(h) / std::int64_t(h)) throw std::invalid_argument("gridgraph parameters");
		min_cost_flow_input result{n, {}, std::vector<std::int64_t>(n)};
		std::mt19937_64 rng(seed);
		std::uniform_int_distribution<std::int64_t> capacity(1, cap), price(0, cost);
		for (std::size_t r = 0; r < h; ++r) {
			flow_detail::add(result, n - 2, r * w, std::int64_t(h) * cap, 0);
			flow_detail::add(result, r * w + w - 1, n - 1, std::int64_t(h) * cap, 0);
			for (std::size_t c = 0; c < w; ++c) {
				auto u = r * w + c;
				if (r + 1 < h) {
					auto capacity_value = capacity(rng), cost_value = price(rng);
					flow_detail::add(result, u, u + w, capacity_value, cost_value);
				}
				if (c + 1 < w) {
					auto capacity_value = capacity(rng), cost_value = price(rng);
					flow_detail::add(result, u, u + 1, capacity_value, cost_value);
				}
			}
		}
		auto supply = atl::graph::max_flow_value(n, result.arcs, atl::graph::vertex_id(n - 2), atl::graph::vertex_id(n - 1));
		result.supplies[n - 2] = supply;
		result.supplies[n - 1] = -supply;
		return result;
	}
}
