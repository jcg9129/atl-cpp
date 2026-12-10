/** @file
 * @brief Full and fixed-target early traversal: raw-array loops, library lazy BFS/DFS views,
 * eager BFS/DFS events, BFS by allocated seeds, BFS by record queue, byte versus
 * bit markers, and implicit versus materialized grids. Timed loops consume the
 * traversal; graph construction is excluded. Same-order eager loops and untimed
 * allocation probes accompany view rows. Early bfs_visit uses an exception; its
 * runtime exception storage is outside the allocation census. Shapes include random digraphs,
 * a million-vertex path, a 2000x2000 grid, and a million tiny-component runs.
 * Intel Xeon Platinum 8358, GCC 15.2.0, RelWithDebInfo, -O2 -g -DNDEBUG
 * -std=c++23, also -march=native, 2026-10-15: n=1e6,m=4e6 BFS library view
 * 61.0/60.3 ms, eager 54.4/50.8 ms, raw arrays 61.0/60.5 ms.
 * Full tables: docs/graph.md.
 */
#include "external/traversal.hpp"
#include <atl/ds/static_vector.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "../memory.hpp"

/** @brief Traversal contenders with allocated seeds and complete queue records. */
namespace atl::graph::bench_methods {
	/** @brief Lazy BFS retaining heap-allocated source and pending lists, including a single source. */
	template<detail::scannable_graph Graph, typename Marker = void>
		requires(std::is_void_v<Marker> || visit_marker<Marker>)
	class bfs_by_allocated_seeds_view : public std::ranges::view_interface<bfs_by_allocated_seeds_view<Graph, Marker>> {
		static constexpr bool owns_marks = std::is_void_v<Marker>;
		using marker_param = std::conditional_t<owns_marks, detail::nothing, Marker>;

		Graph const *g_;
		std::vector<vertex_id> sources_;
		[[no_unique_address]] std::conditional_t<owns_marks, detail::nothing, Marker *> marker_{};

	public:
		class iterator {
			Graph const *g_ = nullptr;
			std::vector<visit> order_;
			std::vector<vertex_id> pending_;
			std::size_t scan_ = 0;
			detail::edge_scan<Graph> edges_;
			[[no_unique_address]] detail::marks_of<Marker> marks_;
			bool is_done_ = false;

			constexpr void seed(std::vector<vertex_id> const &sources) {
				atl_assert(graph::vertex_count(*g_) <= none);
				for ([[maybe_unused]] vertex_id const s : sources) atl_assert(s < graph::vertex_count(*g_));
				pending_.assign(sources.rbegin(), sources.rend());
				while (!pending_.empty()) {
					vertex_id const s = pending_.back();
					if (marks_.get().try_visit(s)) break;
					pending_.pop_back();
				}
				if (pending_.empty()) {
					is_done_ = true;
					return;
				}
				order_.push_back({pending_.back(), pending_.back(), 0});
				pending_.pop_back();
				edges_ = detail::edge_scan<Graph>(*g_, order_.front().vertex);
			}

		public:
			using value_type = visit;
			using difference_type = std::ptrdiff_t;
			using iterator_concept = std::input_iterator_tag;

			iterator() = default;

			constexpr iterator(Graph const &g, std::vector<vertex_id> const &sources)
				requires(owns_marks)
				: g_(&g), marks_{.owned_marker = dense_marker(graph::vertex_count(g)), .external_marker = {}} {
				seed(sources);
			}

			constexpr iterator(Graph const &g, std::vector<vertex_id> const &sources,
							   bfs_by_allocated_seeds_view::marker_param &marker)
				requires(!owns_marks)
				: g_(&g), marks_{.owned_marker = {}, .external_marker = &marker} {
				seed(sources);
			}

			constexpr visit const &operator*() const { return order_.back(); }

			constexpr iterator &operator++() {
				while (!pending_.empty()) [[unlikely]] { // remaining seeds join at depth 0
					vertex_id const s = pending_.back();
					pending_.pop_back();
					if (marks_.get().try_visit(s)) {
						order_.push_back({s, s, 0});
						return *this;
					}
				}
				for (;;) {
					while (edges_.exhausted()) {
						if (++scan_ == order_.size()) {
							is_done_ = true;
							return *this;
						}
						edges_ = detail::edge_scan<Graph>(*g_, order_[scan_].vertex);
					}
					vertex_id const v = graph::target(edges_.current());
					edges_.advance();
					if (marks_.get().try_visit(v)) {
						order_.push_back({v, order_[scan_].vertex, order_[scan_].depth + 1});
						return *this;
					}
				}
			}

			constexpr void operator++(int) { ++*this; }

			constexpr bool operator==(std::default_sentinel_t) const { return is_done_; }
		};

		constexpr bfs_by_allocated_seeds_view(Graph const &g, vertex_id source)
			requires(owns_marks)
			: g_(&g), sources_(1, source) {}

		constexpr bfs_by_allocated_seeds_view(Graph const &g, vertex_id source, marker_param &marker)
			requires(!owns_marks)
			: g_(&g), sources_(1, source), marker_(&marker) {}

		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr bfs_by_allocated_seeds_view(Graph const &g, Sources const &sources)
			requires(owns_marks)
			: g_(&g) {
			for (auto const s : sources) sources_.push_back(vertex_id(s));
		}

		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr bfs_by_allocated_seeds_view(Graph const &g, Sources const &sources, marker_param &marker)
			requires(!owns_marks)
			: g_(&g), marker_(&marker) {
			for (auto const s : sources) sources_.push_back(vertex_id(s));
		}

		constexpr iterator begin() const {
			if constexpr (owns_marks)
				return {*g_, sources_};
			else
				return {*g_, sources_, *marker_};
		}

		constexpr std::default_sentinel_t end() const { return {}; }
	};

	/** @brief Adapt allocated-seed BFS to an owned dense marker. */
	template<detail::scannable_graph Graph>
	constexpr auto bfs_by_allocated_seeds(Graph const &g, vertex_id source) {
		return bfs_by_allocated_seeds_view<Graph>(g, source);
	}

	/** @brief Adapt allocated-seed BFS to persistent marks. */
	template<detail::scannable_graph Graph, visit_marker Marker>
	constexpr auto bfs_by_allocated_seeds(Graph const &g, vertex_id source, Marker &marker) {
		return bfs_by_allocated_seeds_view<Graph, Marker>(g, source, marker);
	}

	template<detail::scannable_graph Graph, visit_marker Marker, bfs_step_event Step>
	constexpr void bfs_run_by_record_queue(Graph const &g, std::vector<visit> &queue, Marker &marks, Step &step) {
		for (std::size_t head = 0; head < queue.size(); ++head) {
			auto const [u, parent, depth] = queue[head];
			for (auto const &e : graph::out_edges(g, u))
				if (vertex_id const v = graph::target(e); marks.try_visit(v)) {
					queue.push_back({v, u, depth + 1});
					step(v, u, depth + 1);
				}
		}
	}

	/** @brief Eager BFS storing vertex, parent and depth together in every queue slot. */
	template<detail::scannable_graph Graph, visit_marker Marker, bfs_step_event Step>
	constexpr void bfs_visit_by_record_queue(Graph const &g, vertex_id source, Marker &marker, Step step) {
		atl_assert(graph::vertex_count(g) <= none);
		atl_assert(source < graph::vertex_count(g));
		std::vector<visit> queue;
		if (!marker.try_visit(source)) return;
		queue.push_back({source, source, 0});
		step(source, source, 0);
		bfs_run_by_record_queue(g, queue, marker, step);
	}
}

namespace {
	template<typename Run>
		requires std::is_invocable_r_v<atl::uint64, Run &>
	void measure(std::string const &name, atl::uint64 expected, Run run) {
		atl_bench::measure(name, [&] {
			auto result = std::invoke(run);
			if (result != expected) throw std::logic_error("traversal checksum: " + name);
			return result;
		});
	}
}

namespace g = atl::graph;
using atl::uint32;
using atl::uint64;
using atl::uint8;

namespace {
	/** @brief One byte per vertex; the library dense marker stores one bit. */
	class visit_marker_by_bytes {
		std::vector<uint8> seen_;

	public:
		explicit visit_marker_by_bytes(std::size_t n) : seen_(n, 0) {}

		bool try_visit(g::vertex_id v) {
			if (seen_[v]) return false;
			seen_[v] = 1;
			return true;
		}
	};

	/** @brief Eager discovery-order BFS with an id queue and level boundaries. */
	template<g::adjacency_graph Graph, g::visit_marker Marker, g::bfs_step_event Step>
	uint64 bfs_by_id_queue(Graph const &h, g::vertex_id source, Marker &marks, bool should_reserve,
						   g::vertex_id stop, Step step) {
		std::vector<g::vertex_id> queue;
		if (should_reserve) queue.reserve(g::vertex_count(h));
		if (!marks.try_visit(source)) return 0;
		queue.push_back(source);
		uint64 acc = step(source, source, 0);
		if (source == stop) return acc;
		std::size_t level_end = 1;
		uint32 depth = 1;
		for (std::size_t head = 0; head < queue.size(); ++head) {
			if (head == level_end) {
				++depth;
				level_end = queue.size();
			}
			auto const u = queue[head];
			for (auto const &e : g::out_edges(h, u)) {
				auto const v = g::target(e);
				if (!marks.try_visit(v)) continue;
				queue.push_back(v);
				acc += step(v, u, depth);
				if (v == stop) return acc;
			}
		}
		return acc;
	}

	/** @brief Eager recursive-preorder DFS with saved row positions and no depth records. */
	template<g::detail::scannable_graph Graph, g::visit_marker Marker>
	uint64 dfs_by_saved_positions(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop) {
		using scan_type = g::detail::edge_scan<Graph, true>;

		struct frame {
			g::vertex_id vertex;
			typename scan_type::position at;
		};

		std::vector<frame> stack;
		if (!marks.try_visit(source)) return 0;
		uint64 acc = source;
		stack.push_back({source, scan_type::initial(h, source)});
		if (source == stop) return acc;
		while (!stack.empty()) {
			auto &f = stack.back();
			auto scan = scan_type(h, f.vertex, f.at);
			bool has_child = false;
			while (!scan.exhausted()) {
				auto const v = g::target(scan.current());
				scan.advance();
				if (!marks.try_visit(v)) continue;
				f.at = scan.pos();
				stack.push_back({v, scan_type::initial(h, v)});
				acc += v;
				if (v == stop) return acc;
				has_child = true;
				break;
			}
			if (!has_child) stack.pop_back();
		}
		return acc;
	}

	/** @brief Independent preorder DFS retaining the active row scan between discoveries. */
	template<g::detail::scannable_graph Graph, g::visit_marker Marker, typename Step>
	uint64 dfs_by_retained_scan(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop, Step step) {
		using scan_type = g::detail::edge_scan<Graph, true>;

		struct frame {
			g::vertex_id vertex;
			typename scan_type::position at;
		};

		std::vector<frame> stack;
		if (!marks.try_visit(source)) return 0;
		auto const root_at = scan_type::initial(h, source);
		stack.push_back({source, root_at});
		uint64 acc = step(source, source, 0);
		if (source == stop) return acc;
		if constexpr (!g::detail::has_edges_by_reference<Graph> && !std::ranges::borrowed_range<g::out_edges_t<Graph>>) {
			// Generated rows own inline storage: rebuild directly in a nested loop.
			while (!stack.empty()) {
				auto &f = stack.back();
				auto scan = scan_type(h, f.vertex, f.at);
				bool has_child = false;
				while (!scan.exhausted()) {
					auto const v = g::target(scan.current());
					scan.advance();
					if (!marks.try_visit(v)) continue;
					f.at = scan.pos();
					auto const parent = f.vertex;
					auto const depth = static_cast<uint32>(stack.size());
					stack.push_back({v, scan_type::initial(h, v)});
					acc += step(v, parent, depth);
					if (v == stop) return acc;
					has_child = true;
					break;
				}
				if (!has_child) stack.pop_back();
			}
		} else {
			auto scan = scan_type(h, source, root_at);
			for (;;) {
				if (scan.exhausted()) {
					stack.pop_back();
					if (stack.empty()) break;
					scan = scan_type(h, stack.back().vertex, stack.back().at);
					continue;
				}
				auto const v = g::target(scan.current());
				scan.advance();
				if (!marks.try_visit(v)) continue;
				auto &f = stack.back();
				f.at = scan.pos();
				auto const parent = f.vertex;
				auto const depth = static_cast<uint32>(stack.size());
				auto const child_at = scan_type::initial(h, v);
				stack.push_back({v, child_at});
				scan = scan_type(h, v, child_at);
				acc += step(v, parent, depth);
				if (v == stop) return acc;
			}
		}
		return acc;
	}

	/** @brief Compare every preorder value outside timing, including the stopping discovery. */
	template<g::visit_marker Marker, g::detail::scannable_graph Graph>
	void check_dfs_retained(Graph const &h, g::vertex_id source, g::vertex_id stop) {
		std::vector<g::visit> expected;
		Marker marks(g::vertex_count(h));
		dfs_by_retained_scan(h, source, marks, stop, [&](g::vertex_id v, g::vertex_id p, uint32 d) {
			expected.push_back({v, p, d});
			return uint64(v);
		});
		Marker view_marks(g::vertex_count(h));
		std::size_t index = 0;
		bool equal = true;
		auto view = [&] {
			if constexpr (std::same_as<Marker, g::dense_marker>)
				return g::dfs(h, source);
			else
				return g::dfs(h, source, view_marks);
		}();
		for (auto node : view) {
			if (index >= expected.size())
				equal = false;
			else {
				auto const want = expected[index];
				if (node.vertex != want.vertex || node.parent != want.parent || node.depth != want.depth) equal = false;
			}
			++index;
			if (node.vertex == stop) break;
		}
		REQUIRE(equal);
		REQUIRE(index == expected.size());
	}

	/** @brief Hand-written eager DFS for preorder; the checksum stays local and the target stops immediately. */
	template<g::detail::scannable_graph Graph, g::visit_marker Marker, typename Enter>
	uint64 dfs_eager_enter(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop, Enter enter) {
		using scan_type = g::detail::edge_scan<Graph, true>;

		struct frame {
			g::vertex_id vertex;
			typename scan_type::position at;
		};

		std::vector<frame> stack;
		if (!marks.try_visit(source)) return 0;
		uint64 acc = enter(source, source);
		if (source == stop) return acc;
		stack.push_back({source, scan_type::initial(h, source)});
		while (!stack.empty()) {
			auto &f = stack.back();
			auto scan = scan_type(h, f.vertex, f.at);
			bool has_child = false;
			while (!scan.exhausted()) {
				auto const v = g::target(scan.current());
				scan.advance();
				if (!marks.try_visit(v)) continue;
				f.at = scan.pos();
				acc += enter(v, f.vertex);
				if (v == stop) return acc;
				stack.push_back({v, scan_type::initial(h, v)});
				has_child = true;
				break;
			}
			if (!has_child) {
				stack.pop_back();
			}
		}
		return acc;
	}

	/** @brief Hand-written eager DFS for discovery and completion; the checksum stays local and the target stops immediately. */
	template<g::detail::scannable_graph Graph, g::visit_marker Marker, typename Enter, typename Exit>
	uint64 dfs_eager_enter_exit(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop, Enter enter, Exit exit) {
		using scan_type = g::detail::edge_scan<Graph, true>;

		struct frame {
			g::vertex_id vertex;
			typename scan_type::position at;
		};

		std::vector<frame> stack;
		if (!marks.try_visit(source)) return 0;
		uint64 acc = enter(source, source);
		if (source == stop) return acc;
		stack.push_back({source, scan_type::initial(h, source)});
		while (!stack.empty()) {
			auto &f = stack.back();
			auto scan = scan_type(h, f.vertex, f.at);
			bool has_child = false;
			while (!scan.exhausted()) {
				auto const v = g::target(scan.current());
				scan.advance();
				if (!marks.try_visit(v)) continue;
				f.at = scan.pos();
				acc += enter(v, f.vertex);
				if (v == stop) return acc;
				stack.push_back({v, scan_type::initial(h, v)});
				has_child = true;
				break;
			}
			if (!has_child) {
				acc += exit(f.vertex, stack.size() >= 2 ? stack[stack.size() - 2].vertex : source);
				stack.pop_back();
			}
		}
		return acc;
	}

	/** @brief Hand-written eager DFS for all three events; the checksum stays local and the target stops immediately. */
	template<g::detail::scannable_graph Graph, g::visit_marker Marker, typename Enter, typename SeenEdge, typename Exit>
	uint64 dfs_eager_all(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop, Enter enter, SeenEdge seen_edge, Exit exit) {
		using scan_type = g::detail::edge_scan<Graph, true>;

		struct frame {
			g::vertex_id vertex;
			typename scan_type::position at;
		};

		std::vector<frame> stack;
		if (!marks.try_visit(source)) return 0;
		uint64 acc = enter(source, source, g::none, 0);
		if (source == stop) return acc;
		stack.push_back({source, scan_type::initial(h, source)});
		while (!stack.empty()) {
			auto &f = stack.back();
			auto scan = scan_type(h, f.vertex, f.at);
			bool has_child = false;
			while (!scan.exhausted()) {
				auto const v = g::target(scan.current());
				auto const k = scan.index();
				scan.advance();
				if (!marks.try_visit(v)) {
					acc += seen_edge(f.vertex, k, v);
					continue;
				}
				f.at = scan.pos();
				acc += enter(v, f.vertex, k, uint32(stack.size()));
				if (v == stop) return acc;
				stack.push_back({v, scan_type::initial(h, v)});
				has_child = true;
				break;
			}
			if (!has_child) {
				acc += exit(f.vertex, stack.size() >= 2 ? stack[stack.size() - 2].vertex : source);
				stack.pop_back();
			}
		}
		return acc;
	}

	struct traversal_stop {};

	/** @brief Dispatch only the requested event set; eager loops return at the same enter that throws in dfs_visit. */
	template<int Events, bool Library, g::detail::scannable_graph Graph, typename Enter, typename SeenEdge, typename Exit,
			 g::visit_marker Marker>
	uint64 dfs_event_run(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop,
						 Enter enter, SeenEdge seen_edge, Exit exit) {
		if constexpr (Library) {
			uint64 acc = 0;
			auto discover = [&](g::vertex_id v, g::vertex_id p, uint32 k, uint32 d) {
				acc += enter(v, p, k, d);
				if (v == stop) throw traversal_stop{};
			};
			auto seen = [&](g::vertex_id u, uint32 k, g::vertex_id v) { acc += seen_edge(u, k, v); };
			auto finish = [&](g::vertex_id v, g::vertex_id parent) { acc += exit(v, parent); };
			try {
				if constexpr (Events == 0) g::dfs_visit(h, source, marks, discover, g::skip, g::skip);
				if constexpr (Events == 1) g::dfs_visit(h, source, marks, discover, g::skip, finish);
				if constexpr (Events == 2) g::dfs_visit(h, source, marks, discover, seen, finish);
			} catch (traversal_stop const &) {
			}
			return acc;
		} else {
			auto discover = [&](g::vertex_id v, g::vertex_id parent) { return enter(v, parent, g::none, 0); };
			if constexpr (Events == 0) return dfs_eager_enter(h, source, marks, stop, discover);
			if constexpr (Events == 1) return dfs_eager_enter_exit(h, source, marks, stop, discover, exit);
			if constexpr (Events == 2) return dfs_eager_all(h, source, marks, stop, enter, seen_edge, exit);
		}
	}

	struct dfs_event_record {
		uint32 kind, v, parent, edge, depth;
		bool operator==(dfs_event_record const &) const = default;
	};

	/** @brief Exact, untimed sequence comparison; no hashing or event sampling. */
	template<int Events, g::visit_marker Marker, g::detail::scannable_graph Graph>
	void check_dfs_events(Graph const &h, g::vertex_id source, g::vertex_id stop) {
		std::vector<dfs_event_record> expected;
		auto record = [&](dfs_event_record e) { expected.push_back(e); };
		auto run = [&]<bool Library>(auto emit) {
			Marker marks(g::vertex_count(h));
			dfs_event_run<Events, Library>(h, source, marks, stop, [&](g::vertex_id v, g::vertex_id p, uint32 k, uint32 d) { emit(dfs_event_record{0, v, p, Events == 2 ? k : 0, Events == 2 ? d : 0}); return uint64{0}; }, [&](g::vertex_id u, uint32 k, g::vertex_id v) { emit(dfs_event_record{1, u, v, k, 0}); return uint64{0}; }, [&](g::vertex_id v, g::vertex_id p) { emit(dfs_event_record{2, v, p, 0, 0}); return uint64{0}; });
		};
		run.template operator()<false>(record);
		std::size_t index = 0;
		bool equal = true;
		run.template operator()<true>([&](dfs_event_record e) {
			if (index >= expected.size() || expected[index] != e) equal = false;
			++index;
		});
		REQUIRE(equal);
		REQUIRE(index == expected.size());
	}

	/** @brief Matching checksum consumers for each event set and marker. */
	template<int Events, g::visit_marker Marker, g::detail::scannable_graph Graph>
	void dfs_event_rows(std::string const &prefix, std::string const &suffix, Graph const &h, g::vertex_id stop) {
		check_dfs_events<Events, Marker>(h, 0, stop);
		auto run = [&]<bool Library> {
			Marker marks(g::vertex_count(h));
			return dfs_event_run<Events, Library>(h, 0, marks, stop, [](g::vertex_id v, g::vertex_id, uint32, uint32) -> uint64 { return v; }, [](g::vertex_id, uint32 k, g::vertex_id v) -> uint64 { return k ^ v; }, [](g::vertex_id, g::vertex_id parent) -> uint64 { return parent; });
		};
		auto const expected = run.template operator()<false>();
		auto const events = Events == 0 ? "enter" : Events == 1 ? "enter+exit"
																: "enter+seen_edge+exit";
		measure(prefix + " | dfs eager " + events + suffix, expected, [&] { return run.template operator()<false>(); });
		measure(prefix + " | dfs_visit " + events + suffix, expected, [&] { return run.template operator()<true>(); });
	}

#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
	namespace external = traversal_bench::external;
	using external_contenders = std::vector<std::pair<std::string, std::unique_ptr<external::prepared>>>;

	/** @brief Copy stored rows without changing their adjacency order; construction is untimed. */
	external_contenders prepare_external(g::csr<g::vertex_id> const &h) {
		REQUIRE(h.vertex_count() <= std::size_t((std::numeric_limits<int>::max)()));
		std::vector<external::arc> arcs;
		arcs.reserve(h.edge_count());
		for (g::vertex_id u = 0; u < h.vertex_count(); ++u)
			for (auto v : h.out_edges(u)) arcs.emplace_back(u, v);
		REQUIRE(arcs.size() <= std::size_t((std::numeric_limits<int>::max)()));
		external_contenders contenders;
#ifdef ATL_BENCH_HAS_BGL
		contenders.emplace_back("bgl [Boost " + external::bgl_version() + "]", external::prepare_bgl(h.vertex_count(), 0, arcs));
#endif
#ifdef ATL_BENCH_HAS_LEMON
		contenders.emplace_back("lemon [LEMON " + external::lemon_version() + "; C++17]", external::prepare_lemon(h.vertex_count(), 0, arcs));
#endif
		return contenders;
	}

	void check_external(external::prepared const &prepared, external::method algorithm, g::vertex_id stop,
						external::result const &expected, std::vector<external::vertex> const &expected_order) {
		std::vector<external::vertex> order;
		auto checked = prepared.run(algorithm, stop, &order);
		REQUIRE(checked.reached == expected.reached);
		REQUIRE(checked.id_sum == expected.id_sum);
		if (algorithm == external::method::bfs) REQUIRE(checked.depth_sum == expected.depth_sum);
		REQUIRE(checked.target_reached == expected.target_reached);
		// Both adapters retain the CSR row order, including loops and parallel arcs.
		REQUIRE(order == expected_order);
	}

	void external_rows(std::string const &name, g::csr<g::vertex_id> const &h, external_contenders const &contenders,
					   g::vertex_id stop, std::string const &suffix) {
		for (auto algorithm : {external::method::bfs, external::method::dfs}) {
			external::result expected;
			std::vector<external::vertex> expected_order;
			auto consume = [&](auto view) {
				for (auto node : view) {
					expected.discover(node.vertex, node.depth, stop, &expected_order);
					if (node.vertex == stop) break;
				}
			};
			if (algorithm == external::method::bfs)
				consume(g::bfs(h, 0));
			else
				consume(g::dfs(h, 0));
			if (stop != g::none) REQUIRE(expected.target_reached);
			for (auto const &[library, prepared] : contenders) {
				std::string api;
				if (library.starts_with("lemon "))
					api = stop == g::none ? "run(s) " : algorithm == external::method::bfs ? "step API processNextNode "
																						   : "step API processNextArc ";
				else if (stop != g::none)
					api = "visitor throw ";
				auto const row = "matrix " + name + " | " + (algorithm == external::method::bfs ? "bfs " : "dfs ") + api + library + suffix;
				INFO(row);
				check_external(*prepared, algorithm, stop, expected, expected_order);
				atl_bench::measure(row, [&] { return prepared->run(algorithm, stop); }, true);
			}
		}
	}
#endif

	/** @brief Same graph, marker, discovery checksum and fixed target for every contender. */
	template<g::detail::scannable_graph Graph>
	void traversal_rows(std::string const &name, Graph const &h) {
		auto const n = g::vertex_count(h);
		auto vertex_value = [](g::vertex_id v, g::vertex_id, uint32) -> uint64 { return v; };
		auto early_target = g::vertex_id(n / 2);
		if (name == "tiny components")
			for (auto const node : g::bfs(h, 0)) early_target = node.vertex;
#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
		external_contenders contenders;
		if constexpr (std::same_as<Graph, g::csr<g::vertex_id>>) contenders = prepare_external(h);
#endif
		for (auto const stop : {g::none, early_target}) {
			auto const suffix = stop == g::none			  ? " | full"
							  : name == "tiny components" ? " | early target=component end"
														  : " | early target=n/2";
			auto marker_rows = [&]<g::visit_marker Marker>(std::string const &marker_name) {
				constexpr bool owns_marker = std::same_as<Marker, g::dense_marker>;
				auto const prefix = "matrix " + name + " | " + marker_name;
				auto eager_bfs = [&] {
					Marker marks(n);
					return bfs_by_id_queue(h, 0, marks, owns_marker, stop, vertex_value);
				};
				auto const bfs_expected = eager_bfs();
				measure(prefix + " | bfs view" + suffix, bfs_expected, [&] {
					uint64 acc = 0;
					auto consume = [&](auto view) {
						for (auto const node : view) {
							acc += node.vertex;
							if (node.vertex == stop) break;
						}
					};
					if constexpr (owns_marker)
						consume(g::bfs(h, 0));
					else {
						Marker marks(n);
						consume(g::bfs(h, 0, marks));
					}
					return acc;
				});

				if constexpr (owns_marker) {
					auto reusable = g::bfs(h, 0);
					auto run = [&] {
						reusable.restart(0);
						uint64 acc = 0;
						for (auto node : reusable) {
							acc += node.vertex;
							if (node.vertex == stop) break;
						}
						return acc;
					};
					REQUIRE(run() == bfs_expected);
					measure(prefix + " | bfs view restart" + suffix, bfs_expected, run);
				}
				measure(prefix + " | bfs eager" + suffix, bfs_expected, eager_bfs);
				measure(prefix + " | bfs_visit" + suffix, bfs_expected, [&] {
					uint64 acc = 0;
					auto step = [&](g::vertex_id v, g::vertex_id, uint32) {
						acc += v;
						if (v == stop) throw traversal_stop{};
					};
					try {
						if constexpr (owns_marker)
							g::bfs_visit(h, 0, step);
						else {
							Marker marks(n);
							g::bfs_visit(h, 0, marks, step);
						}
					} catch (traversal_stop const &) {
					}
					return acc;
				});
				auto eager_dfs = [&] {
					Marker marks(n);
					return dfs_by_saved_positions(h, 0, marks, stop);
				};
				auto const dfs_expected = eager_dfs();
				measure(prefix + " | dfs view" + suffix, dfs_expected, [&] {
					uint64 acc = 0;
					auto consume = [&](auto view) {
						for (auto const node : view) {
							acc += node.vertex;
							if (node.vertex == stop) break;
						}
					};
					if constexpr (owns_marker)
						consume(g::dfs(h, 0));
					else {
						Marker marks(n);
						consume(g::dfs(h, 0, marks));
					}
					return acc;
				});

				if constexpr (owns_marker) {
					auto reusable = g::dfs(h, 0);
					auto run = [&] {
						reusable.restart(0);
						uint64 acc = 0;
						for (auto node : reusable) {
							acc += node.vertex;
							if (node.vertex == stop) break;
						}
						return acc;
					};
					REQUIRE(run() == dfs_expected);
					measure(prefix + " | dfs view restart" + suffix, dfs_expected, run);
				}
				measure(prefix + " | dfs eager" + suffix, dfs_expected, eager_dfs);
				check_dfs_retained<Marker>(h, 0, stop);
				measure(prefix + " | dfs eager retained" + suffix, dfs_expected, [&] {
					Marker marks(n);
					return dfs_by_retained_scan(h, 0, marks, stop, vertex_value);
				});
				dfs_event_rows<0, Marker>(prefix, suffix, h, stop);
				dfs_event_rows<1, Marker>(prefix, suffix, h, stop);
				dfs_event_rows<2, Marker>(prefix, suffix, h, stop);
			};
			marker_rows.template operator()<g::dense_marker>("owned bit");
			marker_rows.template operator()<visit_marker_by_bytes>("byte");
#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
			if constexpr (std::same_as<Graph, g::csr<g::vertex_id>>) external_rows(name, h, contenders, stop, suffix);
#endif
		}
	}

	/** @brief Repeated short searches on the largest input, stopping without an extra increment. */
	template<g::detail::scannable_graph Graph>
	void many_search_rows(Graph const &h) {
		auto race = [&](std::string const &name, auto make, auto make_external) {
			auto consume = [](auto &view) {
				uint64 acc = 0;
				unsigned count = 0;
				for (auto node : view) {
					acc += node.vertex;
					if (++count == 64) break;
				}
				return acc;
			};
			auto fresh = [&] {
				uint64 acc = 0;
				for (g::vertex_id source = 0; source < 1000; ++source) {
					auto view = make(source);
					acc += consume(view);
				}
				return acc;
			};
			auto const expected = fresh();
			measure(name + " | many small searches fresh", expected, fresh);
			auto view = make(0);
			auto restart = [&] {
				uint64 acc = 0;
				for (g::vertex_id source = 0; source < 1000; ++source) {
					view.restart(source);
					acc += consume(view);
				}
				return acc;
			};
			REQUIRE(restart() == expected);
			measure(name + " | many small searches restart", expected, restart);
			g::epoch_marker marks(g::vertex_count(h));
			auto external = make_external(marks);
			auto epoch_restart = [&] {
				uint64 acc = 0;
				for (g::vertex_id source = 0; source < 1000; ++source) {
					marks.next_run();
					external.restart(source);
					acc += consume(external);
				}
				return acc;
			};
			REQUIRE(epoch_restart() == expected);
			measure(name + " | many small searches epoch_marker+restart", expected, epoch_restart);
		};
		race("bfs", [&](auto source) { return g::bfs(h, source); }, [&](auto &marks) { return g::bfs(h, 0, marks); });
		race("dfs", [&](auto source) { return g::dfs(h, source); }, [&](auto &marks) { return g::dfs(h, 0, marks); });
	}

	/** @brief A connected-ish random sparse digraph: a random tree plus random arcs up to @p m. */
	g::csr<g::vertex_id> random_digraph(std::size_t n, std::size_t m) {
		std::mt19937 rng(7);
		std::vector<g::arc<>> arcs;
		arcs.reserve(m);
		for (std::size_t i = 1; i < n; ++i) arcs.push_back({uint32(rng() % i), uint32(i)});
		while (arcs.size() < m) arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
		return g::csr<g::vertex_id>(n, arcs);
	}

	/** @brief Hand-rolled BFS over raw csr spans: the baseline every row is held to. */
	uint64 bfs_by_raw_arrays(g::csr<g::vertex_id> const &h) {
		std::size_t const n = h.vertex_count();
		std::vector<uint32> dist(n, uint32(-1)), queue;
		queue.reserve(n);
		dist[0] = 0;
		queue.push_back(0);
		for (std::size_t head = 0; head < queue.size(); ++head) {
			uint32 const u = queue[head];
			for (uint32 const v : h.out_edges(u))
				if (dist[v] == uint32(-1)) {
					dist[v] = dist[u] + 1;
					queue.push_back(v);
				}
		}
		uint64 acc = 0;
		for (uint32 const d : dist) acc += d != uint32(-1) ? d : 0;
		return acc;
	}

	/** @brief Depth-consuming eager counterpart of the retained BFS view rows. */
	template<g::adjacency_graph Graph>
	void bfs_depth_row(std::string const &name, Graph const &h) {
		g::dense_marker reference(g::vertex_count(h));
		auto value = [](g::vertex_id, g::vertex_id, uint32 d) -> uint64 { return d; };
		auto const expected = bfs_by_id_queue(h, 0, reference, true, g::none, value);
		measure(name, expected, [&] {
			g::dense_marker marks(g::vertex_count(h));
			return bfs_by_id_queue(h, 0, marks, true, g::none, value);
		});
	}

	/** @brief Compare level-boundary and record queues with a raw-array BFS on one graph. */
	void bfs_visit_rows(std::string const &name, g::csr<g::vertex_id> const &h) {
		std::size_t const n = h.vertex_count();
		traversal_rows(name, h);
		measure(name + " | bfs by raw arrays", bfs_by_raw_arrays(h), [&] { return bfs_by_raw_arrays(h); });
		measure(name + " | bfs_visit library", bfs_by_raw_arrays(h), [&] {
			uint64 acc = 0;
			g::bfs_visit(h, 0, [&](g::vertex_id, g::vertex_id, uint32 d) { acc += d; });
			return acc;
		});
		measure(name + " | bfs_visit library, caller marker, no reserve", bfs_by_raw_arrays(h), [&] {
			uint64 acc = 0;
			g::dense_marker marks(n);
			g::bfs_visit(h, 0, marks, [&](g::vertex_id, g::vertex_id, uint32 d) { acc += d; });
			return acc;
		});
		measure(name + " | bfs_visit by record queue", bfs_by_raw_arrays(h), [&] {
			uint64 acc = 0;
			g::dense_marker marks(n);
			g::bench_methods::bfs_visit_by_record_queue(h, 0, marks, [&](g::vertex_id, g::vertex_id, uint32 d) { acc += d; });
			return acc;
		});
		bfs_depth_row(name + " | bfs eager, bit marker, depths", h);
		measure(name + " | bfs view library", bfs_by_raw_arrays(h), [&] {
			uint64 acc = 0;
			for (auto const &[v, parent, depth] : g::bfs(h, 0)) acc += depth;
			return acc;
		});
	}

	/** @brief The marker race: dense_marker (bit flags) vs byte flags under BFS and DFS. */
	void marker_rows(std::string const &name, g::csr<g::vertex_id> const &h) {
		std::size_t const n = h.vertex_count();
		traversal_rows(name, h);
		measure(name + " | bfs_visit library, bit marker", bfs_by_raw_arrays(h), [&] {
			uint64 acc = 0;
			g::dense_marker marks(n);
			g::bfs_visit(h, 0, marks, [&](g::vertex_id, g::vertex_id, uint32 d) { acc += d; });
			return acc;
		});
		measure(name + " | bfs_visit by byte marker", bfs_by_raw_arrays(h), [&] {
			uint64 acc = 0;
			visit_marker_by_bytes marks(n);
			g::bfs_visit(h, 0, marks, [&](g::vertex_id, g::vertex_id, uint32 d) { acc += d; });
			return acc;
		});
		measure(name + " | dfs eager, bit marker", uint64(n) * (n - 1) / 2, [&] {
			g::dense_marker marks(n);
			return dfs_by_saved_positions(h, 0, marks, g::none);
		});
		measure(name + " | dfs view library, bit marker", uint64(n) * (n - 1) / 2, [&] {
			uint64 acc = 0;
			g::dense_marker marks(n);
			for (auto const &[v, parent, depth] : g::dfs(h, 0, marks)) acc += v;
			return acc;
		});
		measure(name + " | dfs eager, byte marker", uint64(n) * (n - 1) / 2, [&] {
			visit_marker_by_bytes marks(n);
			return dfs_by_saved_positions(h, 0, marks, g::none);
		});
		measure(name + " | dfs by byte marker", uint64(n) * (n - 1) / 2, [&] {
			uint64 acc = 0;
			visit_marker_by_bytes marks(n);
			for (auto const &[v, parent, depth] : g::dfs(h, 0, marks)) acc += v;
			return acc;
		});
	}
}

TEST_CASE("eager DFS event sequences on edge cases", "[graph]") {
	// Loops, duplicate arcs, an isolated vertex, and disconnected parts, with unsorted rows.
	std::vector<g::arc<>> const arcs{{0, 3}, {0, 1}, {0, 3}, {0, 0}, {1, 2}, {3, 2}, {2, 0}, {4, 5}};
	g::csr<g::vertex_id> const compressed(7, arcs);
	std::vector<std::vector<g::vertex_id>> adj(7);
	for (auto a : arcs) adj[a.from].push_back(a.to);
	auto check = [&](auto const &h) {
		for (g::vertex_id source = 0; source < 7; ++source)
			for (auto stop : {g::none, source, g::vertex_id(1), g::vertex_id(2), g::vertex_id(6)}) {
				check_dfs_events<0, g::dense_marker>(h, source, stop);
				check_dfs_events<1, g::dense_marker>(h, source, stop);
				check_dfs_events<2, g::dense_marker>(h, source, stop);
				check_dfs_events<0, visit_marker_by_bytes>(h, source, stop);
				check_dfs_events<1, visit_marker_by_bytes>(h, source, stop);
				check_dfs_events<2, visit_marker_by_bytes>(h, source, stop);
			}
	};
	check(compressed);
	check(adj);
}

TEST_CASE("retained DFS preorder sequences on edge cases", "[graph]") {
	// Loops, duplicate arcs, an isolated vertex, and disconnected parts, with unsorted rows.
	std::vector<g::arc<>> const arcs{{0, 3}, {0, 1}, {0, 3}, {0, 0}, {1, 2}, {3, 2}, {2, 0}, {4, 5}};
	g::csr<g::vertex_id> const compressed(7, arcs);
	std::vector<std::vector<g::vertex_id>> adj(7);
	for (auto a : arcs) adj[a.from].push_back(a.to);
	auto check = [&](auto const &h) {
		for (g::vertex_id source = 0; source < 7; ++source)
			for (auto stop : {g::none, source, g::vertex_id(1), g::vertex_id(2), g::vertex_id(6)}) {
				check_dfs_retained<g::dense_marker>(h, source, stop);
				check_dfs_retained<visit_marker_by_bytes>(h, source, stop);
			}
	};
	check(compressed);
	check(adj);
	auto generated = g::implicit_graph(adj.size(), [&](g::vertex_id v) { return adj[v]; });
	check(generated);
}

TEST_CASE("graph traversal benchmarks", "[graph]") {
	constexpr std::size_t n = 1'000'000, m = 4'000'000;
	std::mt19937 rng(1);
	std::vector<g::arc<>> arcs;
	arcs.reserve(m);
	for (std::size_t i = 1; i < n; ++i) arcs.push_back({uint32(rng() % i), uint32(i)}); // connected
	while (arcs.size() < m) arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
	g::csr const compressed(n, arcs);
	std::vector<std::vector<uint32>> adj(n);
	for (auto const &a : arcs) adj[a.from].push_back(a.to);

	// raw CSR arrays for the hand-rolled baselines
	std::vector<uint32> off(n + 1, 0), heads(m);
	for (auto const &a : arcs) ++off[a.from + 1];
	for (std::size_t i = 0; i < n; ++i) off[i + 1] += off[i];
	{
		auto cursor = off;
		for (auto const &a : arcs) heads[cursor[a.from]++] = a.to;
	}

	traversal_rows("main csr", compressed);
	traversal_rows("main vector<vector>", adj);
	uint64 const bfs_expected = bfs_by_raw_arrays(compressed);
	uint64 const vertex_sum = uint64(n) * (n - 1) / 2;
	uint64 euler_expected = n;
	std::size_t discovery = 0;
	for (auto const &node : g::dfs(compressed, 0)) {
		if (node.vertex == n - 1) euler_expected += discovery;
		++discovery;
	}

	measure("bfs by raw arrays", bfs_expected, [&] {
		std::vector<uint32> dist(n, uint32(-1)), queue;
		queue.reserve(n);
		dist[0] = 0;
		queue.push_back(0);
		for (std::size_t head = 0; head < queue.size(); ++head) {
			uint32 const u = queue[head];
			for (uint32 j = off[u]; j < off[u + 1]; ++j)
				if (uint32 const v = heads[j]; dist[v] == uint32(-1)) {
					dist[v] = dist[u] + 1;
					queue.push_back(v);
				}
		}
		uint64 acc = 0;
		for (uint32 const d : dist) acc += d != uint32(-1) ? d : 0;
		return acc;
	});

	bfs_depth_row("bfs eager over csr", compressed);
	measure("bfs view over csr", bfs_expected, [&] {
		uint64 acc = 0;
		for (auto const &[v, parent, depth] : g::bfs(compressed, 0)) acc += depth;
		return acc;
	});

	bfs_depth_row("bfs eager for allocated seeds over csr", compressed);
	measure("bfs by allocated seeds over csr", bfs_expected, [&] {
		uint64 acc = 0;
		for (auto const &[v, parent, depth] : g::bench_methods::bfs_by_allocated_seeds(compressed, 0)) acc += depth;
		return acc;
	});

	measure("bfs_visit over csr", bfs_expected, [&] {
		uint64 acc = 0;
		g::bfs_visit(compressed, 0, [&](g::vertex_id, g::vertex_id, uint32 depth) { acc += depth; });
		return acc;
	});

	measure("bfs_visit over csr, caller's marker (no reserve)", bfs_expected, [&] {
		uint64 acc = 0;
		g::dense_marker marks(n);
		g::bfs_visit(compressed, 0, marks, [&](g::vertex_id, g::vertex_id, uint32 depth) { acc += depth; });
		return acc;
	});

	measure("bfs_visit by record queue over csr", bfs_expected, [&] {
		uint64 acc = 0;
		g::dense_marker marks(n);
		g::bench_methods::bfs_visit_by_record_queue(compressed, 0, marks, [&](g::vertex_id, g::vertex_id, uint32 depth) { acc += depth; });
		return acc;
	});

	bfs_depth_row("bfs eager over vector<vector>", adj);
	measure("bfs view over vector<vector>", bfs_expected, [&] {
		uint64 acc = 0;
		for (auto const &[v, parent, depth] : g::bfs(adj, 0)) acc += depth;
		return acc;
	});

	measure("dfs by raw arrays", vertex_sum, [&] {
		std::vector<uint8> seen(n, 0);
		std::vector<uint32> stack;
		stack.reserve(n);
		stack.push_back(0);
		uint64 acc = 0;
		while (!stack.empty()) {
			uint32 const u = stack.back();
			stack.pop_back();
			if (seen[u]) continue;
			seen[u] = 1;
			acc += u;
			for (uint32 j = off[u]; j < off[u + 1]; ++j)
				if (!seen[heads[j]]) stack.push_back(heads[j]);
		}
		return acc;
	});

	measure("dfs eager over csr, bit marker", vertex_sum, [&] {
		g::dense_marker marks(n);
		return dfs_by_saved_positions(compressed, 0, marks, g::none);
	});
	measure("dfs view over csr", vertex_sum, [&] {
		uint64 acc = 0;
		for (auto const &[v, parent, depth] : g::dfs(compressed, 0)) acc += v;
		return acc;
	});

	measure("dfs_visit euler intervals over csr", euler_expected, [&] {
		std::vector<uint32> pos(n), sub_end(n);
		uint32 t = 0;
		g::dfs_visit(
			compressed, 0, [&](g::vertex_id v, g::vertex_id, uint32, uint32) { pos[v] = t++; },
			g::skip, [&](g::vertex_id v, g::vertex_id) { sub_end[v] = t; });
		return uint64(pos[n - 1]) + sub_end[0];
	});
}

TEST_CASE("implicit vs materialized grid", "[graph]") {
	constexpr int W = 2000, H = 2000;
	auto const moves = [](g::vertex_id u) {
		atl::static_vector<g::vertex_id, 4> out;
		int const x = int(u) % W, y = int(u) / W;
		if (x > 0) out.push_back(u - 1);
		if (x + 1 < W) out.push_back(u + 1);
		if (y > 0) out.push_back(u - W);
		if (y + 1 < H) out.push_back(u + W);
		return out;
	};
	auto const grid = g::implicit_graph(std::size_t(W) * H, moves);

	std::vector<g::arc<>> arcs;
	arcs.reserve(std::size_t(4) * W * H);
	for (g::vertex_id u = 0; u < g::vertex_id(W * H); ++u)
		for (auto const v : moves(u)) arcs.push_back({u, v});
	g::csr const materialized(std::size_t(W) * H, arcs);

	traversal_rows("implicit grid", grid);
	traversal_rows("materialized grid", materialized);
	uint64 const grid_expected = uint64(W) * H * (W + H - 2) / 2;

	bfs_depth_row("bfs eager over implicit grid", grid);
	measure("bfs over implicit grid (no graph built)", grid_expected, [&] {
		uint64 acc = 0;
		for (auto const &[v, parent, depth] : g::bfs(grid, 0)) acc += depth;
		return acc;
	});

	bfs_depth_row("bfs eager over materialized csr grid", materialized);
	measure("bfs over materialized csr grid", grid_expected, [&] {
		uint64 acc = 0;
		for (auto const &[v, parent, depth] : g::bfs(materialized, 0)) acc += depth;
		return acc;
	});
}

TEST_CASE("bfs_visit queue", "[graph]") {
	{
		std::size_t const n = 1'000'000;
		std::vector<g::arc<>> arcs;
		for (uint32 v = 1; v < n; ++v) arcs.push_back({v - 1, v});
		bfs_visit_rows("path n=1e6", g::csr<g::vertex_id>(n, arcs));
	}
	auto const largest = random_digraph(4'000'000, 16'000'000);
	bfs_visit_rows("random n=4e6 m=1.6e7", largest);
	many_search_rows(largest);
}

TEST_CASE("bfs over tiny components", "[graph]") {
	std::size_t const n = 1'000'000;
	std::mt19937 rng(3);
	std::vector<g::arc<>> arcs;
	for (uint32 start = 0; start < n;) {
		uint32 const size = std::min<uint32>(uint32(1 + rng() % 4), uint32(n - start));
		for (uint32 v = start + 1; v < start + size; ++v) {
			arcs.push_back({v - 1, v});
			arcs.push_back({v, v - 1});
		}
		start += size;
	}
	g::csr<g::vertex_id> const h(n, arcs);
	traversal_rows("tiny components", h);
	auto bfs_by_reused_queue = [&] {
		g::epoch_marker marks(n);
		std::vector<uint32> queue, depth(n);
		uint64 acc = 0;
		for (uint32 s = 0; s < n; ++s) {
			marks.next_run();
			queue.clear();
			marks.try_visit(s);
			queue.push_back(s);
			depth[s] = 0;
			for (std::size_t head = 0; head < queue.size(); ++head) {
				uint32 const u = queue[head];
				acc += depth[u];
				for (uint32 const v : h.out_edges(u))
					if (marks.try_visit(v)) {
						depth[v] = depth[u] + 1;
						queue.push_back(v);
					}
			}
		}
		return acc;
	};
	uint64 const tiny_expected = bfs_by_reused_queue();

	for (bool const should_stop : {false, true}) {
		auto run = [&] {
			g::epoch_marker marks(n);
			uint64 acc = 0;
			for (uint32 source = 0; source < n; ++source) {
				marks.next_run();
				acc += bfs_by_id_queue(h, source, marks, false, should_stop ? source : g::none,
									   [](g::vertex_id, g::vertex_id, uint32 d) -> uint64 { return d; });
			}
			return acc;
		};
		measure(should_stop ? "tiny components | bfs eager epoch | early target=source" : "tiny components | bfs eager epoch | full",
				should_stop ? 0 : tiny_expected, run);
		if (should_stop) measure("tiny components | bfs view epoch | early target=source", 0, [&] {
			g::epoch_marker marks(n);
			uint64 acc = 0;
			for (uint32 source = 0; source < n; ++source) {
				marks.next_run();
				for (auto const node : g::bfs(h, source, marks)) {
					acc += node.depth;
					if (node.vertex == source) break;
				}
			}
			return acc;
		});
	}

	measure("tiny components | bfs view library", tiny_expected, [&] {
		g::epoch_marker marks(n);
		uint64 acc = 0;
		for (uint32 s = 0; s < n; ++s) {
			marks.next_run();
			for (auto const &[v, parent, depth] : g::bfs(h, s, marks)) acc += depth;
		}
		return acc;
	});
	measure("tiny components | bfs by allocated seeds", tiny_expected, [&] {
		g::epoch_marker marks(n);
		uint64 acc = 0;
		for (uint32 s = 0; s < n; ++s) {
			marks.next_run();
			for (auto const &[v, parent, depth] : g::bench_methods::bfs_by_allocated_seeds(h, s, marks)) acc += depth;
		}
		return acc;
	});
	measure("tiny components | bfs_visit library", tiny_expected, [&] {
		g::epoch_marker marks(n);
		uint64 acc = 0;
		for (uint32 s = 0; s < n; ++s) {
			marks.next_run();
			g::bfs_visit(h, s, marks, [&](g::vertex_id, g::vertex_id, uint32 d) { acc += d; });
		}
		return acc;
	});
	measure("tiny components | bfs_visit by record queue", tiny_expected, [&] {
		g::epoch_marker marks(n);
		uint64 acc = 0;
		for (uint32 s = 0; s < n; ++s) {
			marks.next_run();
			g::bench_methods::bfs_visit_by_record_queue(h, s, marks, [&](g::vertex_id, g::vertex_id, uint32 d) { acc += d; });
		}
		return acc;
	});
	measure("tiny components | bfs by reused queue", tiny_expected, [&] {
		g::epoch_marker marks(n);
		std::vector<uint32> queue, depth(n);
		uint64 acc = 0;
		for (uint32 s = 0; s < n; ++s) {
			marks.next_run();
			queue.clear();
			marks.try_visit(s);
			queue.push_back(s);
			depth[s] = 0;
			for (std::size_t head = 0; head < queue.size(); ++head) {
				uint32 const u = queue[head];
				acc += depth[u];
				for (uint32 const v : h.out_edges(u))
					if (marks.try_visit(v)) {
						depth[v] = depth[u] + 1;
						queue.push_back(v);
					}
			}
		}
		return acc;
	});
}

TEST_CASE("marker width", "[graph]") {
	marker_rows("n=1e5 m=4e5", random_digraph(100'000, 400'000));
	marker_rows("n=1e6 m=4e6", random_digraph(1'000'000, 4'000'000));
	marker_rows("n=4e6 m=1.6e7", random_digraph(4'000'000, 16'000'000));
}

#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
TEST_CASE("external traversal edge cases", "[graph]") {
	// Unsorted destinations, a loop, parallel arcs, an isolated source, and a separate component.
	for (auto const &arcs : {std::vector<g::arc<>>{{0, 3}, {0, 1}, {0, 3}, {0, 0}, {1, 2}, {3, 2}, {2, 0}, {4, 5}},
							 std::vector<g::arc<>>{{1, 2}}}) {
		g::csr<g::vertex_id> h(7, arcs);
		auto contenders = prepare_external(h);
		for (auto algorithm : {external::method::bfs, external::method::dfs})
			for (auto stop : {g::none, g::vertex_id(0), g::vertex_id(1), g::vertex_id(2), g::vertex_id(3), g::vertex_id(4), g::vertex_id(6)}) {
				external::result expected;
				std::vector<external::vertex> order;
				auto consume = [&](auto view) {
					for (auto node : view) {
						expected.discover(node.vertex, node.depth, stop, &order);
						if (node.vertex == stop) break;
					}
				};
				if (algorithm == external::method::bfs)
					consume(g::bfs(h, 0));
				else
					consume(g::dfs(h, 0));
				for (auto const &[library, prepared] : contenders) {
					INFO(library);
					check_external(*prepared, algorithm, stop, expected, order);
				}
			}
	}
}
#endif
