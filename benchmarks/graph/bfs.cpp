#include "traversal_bench.hpp"
#include "workload_inputs.hpp"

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

}

namespace {
	/** @brief Eager discovery-order BFS with an id queue and level boundaries. */
	template<g::adjacency_graph Graph, g::visit_marker Marker, typename Step>
	inline uint64 bfs_by_id_queue(Graph const &h, g::vertex_id source, Marker &marks, bool should_reserve,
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
				acc += step(g::vertex_id{v}, g::vertex_id{u}, uint32{depth});
				if (v == stop) return acc;
			}
		}
		return acc;
	}

	/** @brief Same graph, marker, discovery checksum and fixed target for every contender. */
	template<g::detail::scannable_graph Graph>
	inline void traversal_rows(std::string const &name, Graph const &h, bool full_only = false) {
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
			if (full_only && stop != g::none) continue;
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
			};
			marker_rows.template operator()<g::dense_marker>("owned bit");
			marker_rows.template operator()<visit_marker_by_bytes>("byte");
#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
			if constexpr (std::same_as<Graph, g::csr<g::vertex_id>>) external_rows(name, h, contenders, stop, suffix, external::method::bfs);
#endif
		}
	}

	/** @brief Hand-rolled BFS over raw csr spans: the baseline every row is held to. */
	inline uint64 bfs_by_raw_arrays(g::csr<g::vertex_id> const &h) {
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
	inline void bfs_depth_row(std::string const &name, Graph const &h) {
		g::dense_marker reference(g::vertex_count(h));
		auto value = [](g::vertex_id, g::vertex_id, uint32 d) -> uint64 { return d; };
		auto const expected = bfs_by_id_queue(h, 0, reference, true, g::none, value);
		measure(name, expected, [&] {
			g::dense_marker marks(g::vertex_count(h));
			return bfs_by_id_queue(h, 0, marks, true, g::none, value);
		});
	}

	/** @brief Compare the view and level-boundary queue with a raw-array BFS. */
	inline void bfs_queue_rows(std::string const &name, g::csr<g::vertex_id> const &h, bool full_only = false) {
		traversal_rows(name, h, full_only);
		measure(name + " | bfs by raw arrays", bfs_by_raw_arrays(h), [&] { return bfs_by_raw_arrays(h); });
		bfs_depth_row(name + " | bfs eager, bit marker, depths", h);
		measure(name + " | bfs view library", bfs_by_raw_arrays(h), [&] {
			uint64 acc = 0;
			for (auto const &[v, parent, depth] : g::bfs(h, 0)) acc += depth;
			return acc;
		});
	}

	/** @brief Full-search matrix plus the queue/depth and allocated-seed contenders. */
	void workload_rows(std::string const &name, g::csr<g::vertex_id> const &net) {
		bfs_queue_rows(name, net, true);
		auto const expected = bfs_by_raw_arrays(net);
		measure(name + " | bfs by allocated seeds, depths", expected, [&] {
			uint64 sum = 0;
			for (auto node : g::bench_methods::bfs_by_allocated_seeds(net, 0)) sum += node.depth;
			return sum;
		});
	}

	/** @brief The marker race: dense_marker (bit flags) vs byte flags under BFS and DFS. */
	inline void marker_rows(std::string const &name, g::csr<g::vertex_id> const &h) {
		traversal_rows(name, h);
	}
}

TEST_CASE("graph bfs benchmarks", "[graph]") {
	main_input input;
	auto const &[compressed, adj, off, heads] = input;
	constexpr auto n = main_input::n;
	traversal_rows("main csr", compressed);
	traversal_rows("main vector<vector>", adj);
	uint64 const bfs_expected = bfs_by_raw_arrays(compressed);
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

	bfs_depth_row("bfs eager over vector<vector>", adj);
	measure("bfs view over vector<vector>", bfs_expected, [&] {
		uint64 acc = 0;
		for (auto const &[v, parent, depth] : g::bfs(adj, 0)) acc += depth;
		return acc;
	});
}

TEST_CASE("bfs grid", "[graph]") {
	constexpr int W = 2000, H = 2000;
	auto grid = implicit_grid();
	auto materialized = materialized_grid();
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

TEST_CASE("BFS queue", "[graph]") {
	{
		std::size_t const n = 1'000'000;
		std::vector<g::arc<>> arcs;
		for (uint32 v = 1; v < n; ++v) arcs.push_back({v - 1, v});
		bfs_queue_rows("path n=1e6", g::csr<g::vertex_id>(n, arcs));
	}
	auto const largest = random_digraph(4'000'000, 16'000'000);
	bfs_queue_rows("random n=4e6 m=1.6e7", largest);
	many_search_rows(g::vertex_count(largest), "bfs", [&](auto source) { return g::bfs(largest, source); }, [&](auto &marks) { return g::bfs(largest, 0, marks); });
}

TEST_CASE("bfs over tiny components", "[graph]") {
	std::size_t const n = 1'000'000;
	auto h = tiny_components();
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
		for (auto algorithm : {external::method::bfs})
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

TEST_CASE("bfs R-MAT", "[workload][rmat]") {
	auto scale = GENERATE(16u, 20u);
	auto input = atl_bench::rmat(scale);
	g::csr<g::vertex_id> net(input.vertex_count, input.arcs);
	workload_rows("R-MAT scale=" + std::to_string(scale), net);
}

TEST_CASE("bfs real graphs", "[workload][real]") {
	auto file = GENERATE(from_range(atl_bench::real_graph_files));
	auto input = atl_bench::real_graph(file);
	atl_bench::reaching_source_first(input);
	g::csr<g::vertex_id> net(input.vertex_count, input.arcs);
	workload_rows(file, net);
}

TEST_CASE("R-MAT deterministic stream and multigraphs", "[inputs]") {
	for (bool dag : {false, true}) {
		auto input = atl_bench::rmat(3, dag);
		REQUIRE(input.vertex_count == 8);
		REQUIRE(input.arcs.size() == (dag ? 105u : 128u));
		std::uint64_t hash = 14695981039346656037ULL;
		bool has_loop = false, has_backward = false;
		std::vector<std::pair<g::vertex_id, g::vertex_id>> endpoints;
		for (auto const &arc : input.arcs) {
			REQUIRE(arc.from < input.vertex_count);
			REQUIRE(arc.to < input.vertex_count);
			has_loop = has_loop || arc.from == arc.to;
			has_backward = has_backward || arc.from > arc.to;
			endpoints.emplace_back(arc.from, arc.to);
			hash = (hash ^ arc.from) * 1099511628211ULL;
			hash = (hash ^ arc.to) * 1099511628211ULL;
		}
		REQUIRE(hash == (dag ? 3757544508215624572ULL : 8269908376303008025ULL));
		REQUIRE(has_loop == !dag);
		REQUIRE(has_backward);
		std::ranges::sort(endpoints);
		REQUIRE(std::ranges::adjacent_find(endpoints) != endpoints.end());
		if (dag) {
			// Independent tiny transitive closure detects cycles after relabeling.
			bool reachable[8][8]{};
			for (auto const &arc : input.arcs) reachable[arc.from][arc.to] = true;
			for (std::size_t k = 0; k < 8; ++k)
				for (std::size_t u = 0; u < 8; ++u)
					for (std::size_t v = 0; v < 8; ++v)
						reachable[u][v] = reachable[u][v] || (reachable[u][k] && reachable[k][v]);
			for (std::size_t u = 0; u < 8; ++u) REQUIRE_FALSE(reachable[u][u]);
		}
	}
	REQUIRE_THROWS_AS(atl_bench::rmat(0), std::invalid_argument);
	REQUIRE_THROWS_AS(atl_bench::rmat(27), std::invalid_argument);
}

TEST_CASE("SNAP compaction and malformed records", "[inputs]") {
	std::istringstream file("# comment\n \n42\t7\n7 9000000000\n42 7\n9000000000 9000000000\n");
	auto input = atl_bench::read_snap(file);
	REQUIRE(input);
	REQUIRE(input->vertex_count == 3);
	std::vector<std::pair<g::vertex_id, g::vertex_id>> endpoints;
	for (auto const &arc : input->arcs) endpoints.emplace_back(arc.from, arc.to);
	REQUIRE(endpoints == std::vector<std::pair<g::vertex_id, g::vertex_id>>{{0, 1}, {1, 2}, {0, 1}, {2, 2}});
	for (auto text : {"1", "-1 2", "1 -2", "1 2 3", "18446744073709551616 2", "words"}) {
		std::istringstream malformed(text);
		REQUIRE_THROWS_AS(atl_bench::read_snap(malformed), std::runtime_error);
	}
	std::istringstream empty("# comment only\n");
	REQUIRE(atl_bench::read_snap(empty)->vertex_count == 0);
	empty.setstate(std::ios::badbit);
	REQUIRE_FALSE(atl_bench::read_snap(empty));
	REQUIRE_FALSE(atl_bench::read_snap(std::filesystem::path(".inputs-missing-snap-file")));
}
