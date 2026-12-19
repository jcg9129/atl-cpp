/** @file
 * @brief Standalone max-flow phase/counter and Cachegrind probe. Build instructions
 * and exact instance/solver names are recorded in maxflow1-report.md.
 */
#include <atl/experimental/graph/max_flow_variants.hpp>
#include <atl/graph/max_flow.hpp>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "../benchmarks/graph/inputs.hpp"

#if __has_include(<valgrind/cachegrind.h>)
#include <valgrind/cachegrind.h>
#endif

namespace g = atl::graph;
namespace ex = atl::experimental;
using atl::int64;
using atl::uint32;
using clock_type = std::chrono::steady_clock;

namespace {
	struct observation {
		ex::detail::flow_counters value, recovery;
		double construction_ms = 0, value_ms = 0, recovery_ms = 0, cut_ms = 0, witness_ms = 0;
		std::size_t pending_vertices = 0, cut_scans = 0;
		int64 pending_excess = 0;
		bool region = false;
	};

	double elapsed(clock_type::time_point start) {
		return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
	}

	atl_bench::max_flow_input input(std::string_view shape, std::size_t size) {
		if (shape == "ac") return atl_bench::ac(size ? size : 2048, 13502460);
		if (shape == "dinic") return atl_bench::washington_dinic_killer(size ? size : 8388608);
		if (shape == "line") return atl_bench::washington_line(size ? size : 32768, 4, 91, 13502460);
		if (shape == "rlg") return atl_bench::washington_rlg(64, size ? size : 16384, 10000, 13502460);
		if (shape == "genrmf") return atl_bench::genrmf(32, size ? size : 1024, 1, 10000, 13502460);
		if (shape == "ak") return atl_bench::ak(size ? size : 32768);
		if (shape == "goldberg") return atl_bench::washington_goldberg_killer(size ? size : 4194304);
		// NOLINTNEXTLINE(bugprone-random-generator-seed): reproduce the fixed benchmark inputs.
		std::mt19937 rng(1);
		if (shape == "random") {
			std::size_t const n = size ? size : 100000;
			atl_bench::max_flow_input result{n, 0, 1, {}};
			result.arcs.reserve(5 * n);
			for (std::size_t i = 0; i < 5 * n; ++i)
				result.arcs.push_back({uint32(rng() % n), uint32(rng() % n), int64(1 + rng() % 1000000)});
			return result;
		}
		if (shape == "layered") {
			// Match the benchmark's RNG after random, bipartite, grid and dense inputs.
			rng.discard(3069102);
			uint32 const layers = uint32(size ? size : 200), width = 50;
			std::size_t const n = std::size_t(layers) * width + 2;
			uint32 const source = uint32(n - 2), sink = uint32(n - 1);
			atl_bench::max_flow_input result{n, source, sink, {}};
			for (uint32 i = 0; i < width; ++i) {
				result.arcs.push_back({source, i, 1});
				result.arcs.push_back({(layers - 1) * width + i, sink, 1});
			}
			for (uint32 layer = 0; layer + 1 < layers; ++layer)
				for (uint32 i = 0; i < width; ++i)
					for (uint32 k = 0; k < 8; ++k)
						result.arcs.push_back({layer * width + i, (layer + 1) * width + uint32(rng() % width), 1});
			return result;
		}
		throw std::invalid_argument("shape: random layered ac dinic line rlg genrmf ak goldberg");
	}

	template<ex::detail::relabel_policy Policy, bool Direct, bool Support = false, bool SinkCut = false>
	g::max_flow_result<int64> profile(atl_bench::max_flow_input const &network, observation &data) {
		auto const n = network.vertex_count;
		auto const source = network.source;
		auto const sink = network.sink;
		auto start = clock_type::now();
		g::detail::residual<int64> net(n, network.arcs);
		data.construction_ms = elapsed(start);
		start = clock_type::now();
		std::vector<int64> excess(n, 0);
		for (uint32 a = net.offset[source]; a < net.offset[source + 1]; ++a) {
			uint32 const w = net.head[a];
			if (w == source || net.capacity[a] <= 0) continue;
			excess[w] += net.capacity[a];
			net.capacity[net.mate[a]] += net.capacity[a];
			net.capacity[a] = 0;
		}
		ex::detail::drain<Policy, true>(net, excess, sink, source, sink, data.value);
		data.value_ms = elapsed(start);
		for (uint32 v = 0; v < n; ++v) {
			if (v != source && v != sink && excess[v] > 0) {
				++data.pending_vertices;
				data.pending_excess += excess[v];
			}
		}
		start = clock_type::now();
		if constexpr (Support) {
			if (data.pending_vertices) {
				ex::detail::flow_support<int64> support(net);
				ex::detail::compact_drain<ex::detail::relabel_policy::baseline, true>(support, excess, source, source, sink, data.recovery);
			}
		} else if constexpr (Direct) {
			if (data.pending_vertices) ex::detail::drain<Policy, true>(net, excess, source, source, sink, data.recovery);
		} else {
			data.region = ex::detail::drain_region<Policy, true>(net, excess, source, sink, data.recovery);
			if (!data.region) ex::detail::drain<Policy, true>(net, excess, source, source, sink, data.recovery);
		}
		data.recovery_ms = elapsed(start);
		g::max_flow_result<int64> result;
		result.value = excess[sink];
		start = clock_type::now();
		if constexpr (Support || SinkCut)
			result.source_side = ex::detail::sink_cut(net, sink);
		else
			result.source_side = g::detail::source_side(net, source);
		data.cut_ms = elapsed(start);
		start = clock_type::now();
		result.edge_flow = g::detail::edge_flows(net);
		data.witness_ms = elapsed(start);
		for (uint32 v = 0; v < n; ++v)
			if (bool(result.source_side[v]) != (Support || SinkCut)) data.cut_scans += net.offset[v + 1] - net.offset[v];
		return result;
	}

	void print_counters(char const *phase, ex::detail::flow_counters const &counts) {
		std::cout << phase << '\t' << counts.pushes << '\t' << counts.relabels << '\t' << counts.global_relabels
				  << '\t' << counts.gap_events << '\t' << counts.discharges << '\t' << counts.arc_scans
				  << '\t' << counts.bfs_scans << '\t' << counts.gap_vertices << '\t' << counts.augmentations
				  << '\t' << counts.region_scans << '\t' << counts.region_vertices << '\n';
	}

	void certify(atl_bench::max_flow_input const &network, g::max_flow_result<int64> const &result) {
		if (result.edge_flow.size() != network.arcs.size() || result.source_side.size() != network.vertex_count)
			throw std::runtime_error("wrong result dimensions");
		std::vector<int64> balance(network.vertex_count, 0);
		int64 cut = 0;
		for (std::size_t i = 0; i < network.arcs.size(); ++i) {
			auto const &edge = network.arcs[i];
			auto const flow = result.edge_flow[i];
			if (flow < 0 || flow > edge.capacity || (edge.from == edge.to && flow != 0)) throw std::runtime_error("capacity/loop violation");
			balance[edge.from] -= flow;
			balance[edge.to] += flow;
			if (result.source_side[edge.from] && !result.source_side[edge.to]) cut += edge.capacity;
		}
		for (uint32 v = 0; v < network.vertex_count; ++v)
			if (v != network.source && v != network.sink && balance[v] != 0) throw std::runtime_error("conservation violation");
		if (balance[network.source] != -result.value || balance[network.sink] != result.value || cut != result.value
			|| !result.source_side[network.source] || result.source_side[network.sink]) throw std::runtime_error("value/cut violation");
	}
}

int main(int argc, char **argv) {
	try {
		if (argc < 3 || argc > 4) throw std::invalid_argument("usage: max_flow_probe SHAPE SOLVER [SIZE]");
		std::string_view const shape(argv[1]), solver(argv[2]);
		std::size_t const size = argc == 4 ? std::stoull(argv[3]) : 0;
		auto const network = input(shape, size);
		observation data;
		g::max_flow_result<int64> result;
		bool const value_only = solver == "library_value";
#if __has_include(<valgrind/cachegrind.h>)
		CACHEGRIND_START_INSTRUMENTATION;
#endif
		auto const start = clock_type::now();
		if (solver == "library")
			result = g::max_flow(network.vertex_count, network.arcs, network.source, network.sink);
		else if (value_only)
			result.value = g::max_flow_value(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "half")
			result = ex::max_flow_by_hlpp_half(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "work")
			result = ex::max_flow_by_hlpp_work(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "cut")
			result = ex::max_flow_by_hlpp_sink_cut(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "support")
			result = ex::max_flow_by_hlpp_support(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "direct")
			result = ex::max_flow_by_hlpp_direct(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "compact_region")
			result = ex::max_flow_by_compact_region(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "compact_linked")
			result = ex::max_flow_by_compact_linked(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "compact_hlpp")
			result = ex::max_flow_by_compact_hlpp(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "compact_isap")
			result = ex::max_flow_by_compact_isap(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "scaling")
			result = ex::max_flow_by_capacity_scaling_dinic(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "compact_scaling")
			result = ex::max_flow_by_compact_scaling_dinic(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "dinic")
			result = ex::max_flow_by_dinic(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "isap")
			result = ex::max_flow_by_isap(network.vertex_count, network.arcs, network.source, network.sink);
		else if (solver == "profile")
			result = profile<ex::detail::relabel_policy::baseline, false>(network, data);
		else if (solver == "profile_cut")
			result = profile<ex::detail::relabel_policy::baseline, true, false, true>(network, data);
		else if (solver == "profile_support")
			result = profile<ex::detail::relabel_policy::eighth, false, true>(network, data);
		else if (solver == "profile_eighth")
			result = profile<ex::detail::relabel_policy::eighth, false>(network, data);
		else if (solver == "profile_half")
			result = profile<ex::detail::relabel_policy::half, false>(network, data);
		else if (solver == "profile_work")
			result = profile<ex::detail::relabel_policy::work, false>(network, data);
		else if (solver == "profile_direct")
			result = profile<ex::detail::relabel_policy::baseline, true>(network, data);
		else if (solver == "profile_isap")
			result = ex::detail::isap<true, int64>(network.vertex_count, network.arcs, network.source, network.sink, data.value);
		else if (solver == "profile_compact_isap")
			result = ex::detail::compact_isap<true, int64>(network.vertex_count, network.arcs, network.source, network.sink, data.value);
		else
			throw std::invalid_argument("unknown solver");
		double const total_ms = elapsed(start);
#if __has_include(<valgrind/cachegrind.h>)
		CACHEGRIND_STOP_INSTRUMENTATION;
#endif
		if (!value_only) certify(network, result);
		std::cout << "solve\t" << shape << '\t' << solver << '\t' << network.vertex_count << '\t' << network.arcs.size()
				  << '\t' << result.value << '\t' << total_ms << '\n';
		std::cout << "phases_ms\tconstruction\tvalue\trecovery\tcut\twitness\tpending_vertices\tpending_excess\tregion_success\tcut_scans\n";
		std::cout << "phases\t" << data.construction_ms << '\t' << data.value_ms << '\t' << data.recovery_ms << '\t' << data.cut_ms
				  << '\t' << data.witness_ms << '\t' << data.pending_vertices << '\t' << data.pending_excess << '\t' << data.region << '\t' << data.cut_scans << '\n';
		std::cout << "counters\tpushes\trelabels\tglobal_BFS\tgaps\tdischarges_or_walk_steps\tarc_scans\tBFS_scans\tgap_vertices\taugmentations\tregion_scans\tregion_vertices\n";
		print_counters("value", data.value);
		print_counters("recovery", data.recovery);
	} catch (std::exception const &error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
