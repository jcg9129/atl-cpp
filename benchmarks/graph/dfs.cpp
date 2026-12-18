#include "generated_rows.hpp"
#include "traversal_bench.hpp"
#include "workload_inputs.hpp"

namespace {
	/** @brief Eager recursive-preorder DFS with saved row positions and no depth records. */
	template<g::detail::scannable_graph Graph, g::visit_marker Marker>
	inline uint64 dfs_by_saved_positions(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop) {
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
	inline uint64 dfs_by_retained_scan(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop, Step step) {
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
	inline void check_dfs_retained(Graph const &h, g::vertex_id source, g::vertex_id stop) {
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
	inline uint64 dfs_eager_enter(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop, Enter enter) {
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
	inline uint64 dfs_eager_enter_exit(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop, Enter enter, Exit exit) {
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
	inline uint64 dfs_eager_all(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop, Enter enter, SeenEdge seen_edge, Exit exit) {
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
	inline uint64 dfs_event_run(Graph const &h, g::vertex_id source, Marker &marks, g::vertex_id stop,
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
	inline void check_dfs_events(Graph const &h, g::vertex_id source, g::vertex_id stop) {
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
	inline void dfs_event_rows(std::string const &prefix, std::string const &suffix, Graph const &h, g::vertex_id stop) {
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
			if constexpr (std::same_as<Graph, g::csr<g::vertex_id>>) external_rows(name, h, contenders, stop, suffix, external::method::dfs);
#endif
		}
	}

	/** @brief The marker race: dense_marker (bit flags) vs byte flags under BFS and DFS. */
	inline void marker_rows(std::string const &name, g::csr<g::vertex_id> const &h) {
		std::size_t const n = h.vertex_count();
		traversal_rows(name, h);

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

TEST_CASE("graph dfs benchmarks", "[graph]") {
	main_input input;
	auto const &[compressed, adj, off, heads] = input;
	constexpr auto n = main_input::n;
	traversal_rows("main csr", compressed);
	traversal_rows("main vector<vector>", adj);
	uint64 const vertex_sum = uint64(n) * (n - 1) / 2;
	uint64 euler_expected = n;
	std::size_t discovery = 0;
	for (auto const &node : g::dfs(compressed, 0)) {
		if (node.vertex == n - 1) euler_expected += discovery;
		++discovery;
	}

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

TEST_CASE("dfs grid", "[graph]") {
	auto grid = implicit_grid();
	auto materialized = materialized_grid();
	traversal_rows("implicit grid", grid);
	traversal_rows("materialized grid", materialized);
}

TEST_CASE("DFS queue inputs", "[graph]") {
	std::vector<g::arc<>> arcs;
	for (uint32 v = 1; v < 1'000'000; ++v) arcs.push_back({v - 1, v});
	traversal_rows("path n=1e6", g::csr<g::vertex_id>(1'000'000, arcs));
	auto largest = random_digraph(4'000'000, 16'000'000);
	traversal_rows("random n=4e6 m=1.6e7", largest);
	many_search_rows(g::vertex_count(largest), "dfs", [&](auto source) { return g::dfs(largest, source); }, [&](auto &marks) { return g::dfs(largest, 0, marks); });
}

TEST_CASE("DFS tiny components", "[graph]") {
	auto h = tiny_components();
	traversal_rows("tiny components", h);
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
		for (auto algorithm : {external::method::dfs})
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

TEST_CASE("dfs R-MAT", "[workload][rmat]") {
	auto scale = GENERATE(16u, 20u);
	auto input = atl_bench::rmat(scale);
	g::csr<g::vertex_id> net(input.vertex_count, input.arcs);
	traversal_rows("R-MAT scale=" + std::to_string(scale), net, true);
}

TEST_CASE("dfs real graphs", "[workload][real]") {
	auto file = GENERATE(from_range(atl_bench::real_graph_files));
	auto input = atl_bench::real_graph(file);
	atl_bench::reaching_source_first(input);
	g::csr<g::vertex_id> net(input.vertex_count, input.arcs);
	traversal_rows(file, net, true);
}

TEST_CASE("dfs generated rows", "[graph][generated]") {
	atl_bench::generated_row_inputs(false, [](char const *name, auto const &stored, auto const &generated) {
		auto rows = [&](auto const &graph, std::string const &storage) {
			auto const prefix = std::string(name) + " | " + storage;
			uint64 const expected = uint64(g::vertex_count(graph)) * (g::vertex_count(graph) - 1) / 2;
			measure(prefix + " | dfs view", expected, [&] {
				uint64 sum = 0;
				for (auto node : g::dfs(graph, 0)) sum += node.vertex;
				return sum;
			});
			measure(prefix + " | dfs_visit", expected, [&] {
				uint64 sum = 0;
				g::dfs_visit(graph, 0, [&](auto v, auto, auto, auto) { sum += v; }, g::skip, g::skip);
				return sum;
			});
			measure(prefix + " | dfs_fold", expected, [&] {
				return g::dfs_fold(graph, 0, [](g::visit node) { return uint64(node.vertex); }, [](uint64 &sum, uint64 child, auto...) { sum += child; });
			});
		};
		rows(stored, "csr");
		rows(generated, "generated vectors");
	});
}
