#pragma once
#include <atl/graph/bipartite_matching.hpp>
#include <initializer_list>
#include <utility>
#include <vector>

// Exact adjacency orders from the matching reviews. Kept separate from the
// assertions so each family can exercise both the engine and its certificate.
namespace matching_review {
	using U = atl::uint32;
	using Vec = std::vector<U>;
	namespace g = atl::graph;

	struct Graph {
		U left = 0, right = 0;
		std::size_t expected = 0;
		std::vector<g::arc<>> edges;
		std::vector<std::pair<U, U>> dense_regions;
		U path_begin = g::none;

		void add(U u, U w) { edges.push_back({u, w}); }

		void dimensions(U l, U r, std::size_t size) {
			left = l;
			right = r;
			expected = size;
		}
	};

	struct Rows {
		Vec ro{0}, rt;

		void finish() { ro.push_back(U(rt.size())); }

		void row(std::initializer_list<U> a) {
			rt.insert(rt.end(), a);
			finish();
		}

		Graph graph(U left) const {
			Graph result;
			result.left = left;
			result.right = U(ro.size() - 1);
			for (U w = 0; w < result.right; ++w)
				for (U p = ro[w]; p < ro[w + 1]; ++p) result.add(rt[p], w);
			return result;
		}
	};

	// Connected multigraph from the round-six review: one costly bidder
	// precedes paths with distinct augmenting lengths.
	inline Graph uncapped_auction(U k) {
		constexpr U d = 64;
		Rows rows;
		Vec starts, core;
		U n = d + 1;
		U const escape = n++;
		for (U i = 0; i < d; ++i) core.push_back(n++);
		core.push_back(escape);
		for (U i = 0; i <= d; ++i) rows.row({core[i], i});
		for (U i = 0; i < d; ++i) {
			U a = core[i];
			for (U j = 0; j < i; ++j) {
				rows.row({a, n});
				a = n++;
			}
			starts.push_back(a);
		}
		U const count = n + 64 * k + k * (k - 1) / 2;
		rows.rt.insert(rows.rt.end(), core.begin(), core.end());
		rows.rt.insert(rows.rt.end(), 4 * count - 1, core[0]);
		rows.finish();
		for (U a : starts) rows.row({a});
		for (U i = 0; i < k; ++i) {
			U const length = 64 + i;
			for (U j = 0; j + 1 < length; ++j) rows.row({n + j, n + j + 1});
			rows.row({n, core[0]});
			n += length;
		}
		auto graph = rows.graph(count);
		graph.expected = count;
		return graph;
	}

	inline Graph longer_paths(U k) {
		Graph g;
		U b = 5 * k * (k + 1) / 2;
		U a = 0;

		auto path = [&](U length, U exit) {
			for (U j = 0; j < length; ++j, ++a) {
				g.add(a, a);
				g.add(a, j + 1 == length ? exit : a + 1);
			}
		};

		for (U i = 0; i < k; ++i) {
			// D_i's first path to e_i.
			g.add(b + i, a);
			path(k, b + i);

			// D_i's fallback path to f_i.
			U x = a;
			path(k, b + k + i);
			g.add(b + i, x);

			// C_i's short path to e_i.
			x = a;
			path(1, b + i);
			g.add(b + k + i, x);
		}

		// Shared alternatives of lengths 2 through k+1.
		for (U j = 0; j < k; ++j) {
			for (U i = 0; i < k; ++i)
				g.add(b + k + i, a);
			path(j + 2, b + 2 * k + j);
		}
		atl_assert(a == b);

		// Dense component that loses its last free left.
		U dense = b + 3 * k;
		for (U i = 0; i <= k; ++i)
			for (U j = 0; j < (i == k ? k : k + 2); ++j)
				g.add(b + 2 * k + i, dense + j);

		// Cheap surplus bidders.
		for (U i = 0; i <= 4 * k; ++i)
			g.add(b + 3 * k + 1, b + 4 * k + 2 + i);

		U R = b + 8 * k + 3;
		U L = R + 1;

		g.dimensions(L, R, b + 3 * k + 2);
		g.dense_regions.push_back({b + 2 * k, b + 3 * k + 1});
		return g;
	}

	inline Graph balanced(U k, unsigned mode) {
		Graph g;

		constexpr U t = 16;
		constexpr U gap = 64;
		constexpr U h = 384;

		U arm = k * (k + 1) / 2 + (h + 1) * k;
		U d = arm + 2 + t + gap * t * (t + 1) / 2;
		U a = 0, b = 0;

		// Right-first auction and left-first greedy see
		// opposite orientations of these chains.
		for (U j = 1; j <= k; ++j) {
			U n = h + j;
			for (U i = n; i != 0; --i) {
				g.add(a + i - 1, b + i);
				g.add(a + i - 1, b + i - 1);
			}
			for (U i = 0; i < k; ++i)
				g.add(arm - k + i, b);
			a += n;
			b += n + 1;
		}
		atl_assert(a == arm - k && b == arm);

		// Mode 0 makes the greedy matching one pair short.
		if (mode == 0) g.add(arm, arm);
		g.add(arm, arm + 1);
		g.add(arm + 1, arm);

		U c = arm + 2;
		U target[] = {
			0, 16 * d - 1, 16 * d, 64 * d, 64 * d + 1};

		U P = mode == 0
				? t * d
				: target[mode] - U(g.edges.size()) - d
					  - t * t - gap * t * (t + 1);

		// Singleton pairs.
		for (U i = 0; i < d; ++i)
			g.add(d + i, d + i);

		// The expensive bidders. Changing P by one
		// changes exactly one edge.
		for (U z = 0; z < t; ++z)
			for (U i = 0; t * i + z < P; ++i)
				g.add(d + i % d, c + z);

		a = c;
		b = c + t;

		for (U j = 1; j <= t; ++j) {
			U n = gap * j;

			for (U z = 0; z < t; ++z)
				g.add(a + n, c + z);

			for (U i = n; i != 0; --i) {
				g.add(a + i, b + i - 1);
				g.add(a + i - 1, b + i - 1);
			}

			a += n + 1;
			b += n;
		}

		atl_assert(a == d && b == d);
		atl_assert(mode == 0 || g.edges.size() == target[mode]);

		g.dimensions(2 * d, 2 * d, 2 * d);
		return g;
	}

	inline Graph b1(U k, int variant) {
		constexpr U t = 32, h = 255, a = 128;
		U d = k * k, b = 6 * k;
		U D = (82 * d + 1814 * k + 119502 + 126) / 127;
		atl_assert(D <= d);

		Vec ro{0}, rt;
		U first_path = 0;
		U L = 0;

		auto finish = [&] {
			ro.push_back(U(rt.size()));
		};

		auto row = [&](std::initializer_list<U> r) {
			rt.insert(rt.end(), r);
			finish();
		};

		// n lefts, with the free-end vertex numbered first.
		auto path = [&](U n, bool full) {
			L += n;
			for (U i = 1; i < n; ++i)
				row({L - i, L - i - 1});
			if (full) row({L - 1});
			return U(L - 1);
		};

		// Permanently occupied padding vertices.
		for (; L < d; ++L) row({L});

		// 32 escape paths of different lengths.
		Vec targets;
		for (U i = 1; i <= t; ++i)
			targets.push_back(path(32 * i + 1, false));

		// Delay the release of the expensive bidders.
		U p = L;
		for (U i = 0; i < t; ++i)
			path(h + 1, true);

		for (U i = 0; i < t; ++i) {
			rt.push_back(p + i * (h + 1));
			rt.insert(rt.end(), targets.begin(), targets.end());
			for (U j = 0; j < d; ++j) rt.push_back(j);
			finish();
		}

		first_path = L;
		// Independent augmenting paths.
		for (U i = 0; i < k; ++i)
			path(h + 128 + k + i, true);

		U core = L;
		// K_(b+1,b), with one permanently free left.
		for (U i = 0; i < b; ++i) {
			for (U j = 0; j <= b; ++j)
				rt.push_back(L + j);
			finish();
		}
		L += b + 1;

		if (variant == 1 || variant == 2 || variant == 3) {
			for (U w = U(ro.size() - 1) - b; w < ro.size() - 1; ++w) {
				// Add at row end while preserving every original row order.
				auto pos = ro[w + 1];
				rt.insert(rt.begin() + pos, first_path);
				for (U z = w + 1; z < ro.size(); ++z) ++ro[z];
			}
		}
		if (variant == 2) {
			for (U component = 1; component < 4; ++component) {
				U base = L;
				for (U i = 0; i < b; ++i) {
					for (U j = 0; j <= b; ++j) rt.push_back(base + j);
					rt.push_back(first_path + component * (h + 128 + k) + component * (component - 1) / 2);
					finish();
				}
				L += b + 1;
			}
		}
		if (variant == 3) {
			U end = path(h + 128 + k / 2, true);
			row({core + b, end - (h + 128 + k / 2) + 1});
		}
		if (variant != 4) {
			// A transient expensive bidder times the first relabel.
			U x = L + a + 1;
			L = x + 1;

			for (U i = 0; i <= a; ++i) rt.push_back(x - i);
			for (U i = 0; i < D; ++i) rt.push_back(i);
			finish();

			for (U i = 0; i < a; ++i) row({x - i});
			row({x - a, x - a - 1});
		}

		Rows x;
		x.ro = std::move(ro);
		x.rt = std::move(rt);
		auto result = x.graph(L);
		result.expected = result.right;
		result.path_begin = first_path;
		for (U c = 0; c < (variant == 2 ? 4u : 1u); ++c) result.dense_regions.push_back({core + c * (b + 1), core + (c + 1) * (b + 1)});
		return result;
	}

	inline Graph dying(U k, int v) {
		std::vector<std::pair<U, U>> dense_regions;
		Rows x;
		U L = 2048;
		for (U n = 2048; n > 0; --n) {
			for (U u = 0; u < n; ++u) x.rt.push_back(u);
			x.finish();
		}
		for (int component = 0; component < (v == 2 ? 4 : 1); ++component) {
			U b = 6 * k, base = L;
			dense_regions.push_back({base, base + b + 2});
			L += b + 2;
			U first_right = U(x.ro.size() - 1);
			for (U w = 0; w < b; ++w) {
				for (U j = 0; j < b + 2; ++j) x.rt.push_back(base + j);
				x.finish();
			}
			// Exit precedes the path rows: greedy gives it to the path.
			U p = L;
			L += 16384;
			x.row({base, p});
			for (U j = 0; j + 1 < 16384; ++j) x.row({p + j, p + j + 1});
			x.row({p + 16383});
			// Independent balanced alternating path.
			U second = L;
			L += 32768;
			for (U j = 1; j < 32768; ++j) x.row({second + j, second + j + 1 == L ? second : second + j + 1});
			x.row({second + 1});
			if (v) {
				for (U w = first_right; w < first_right + b; ++w) {
					auto pos = x.ro[w + 1];
					x.rt.insert(x.rt.begin() + pos, second);
					for (U z = w + 1; z < x.ro.size(); ++z) ++x.ro[z];
				}
			}
		}
		auto result = x.graph(L);
		result.expected = result.right;
		result.dense_regions = std::move(dense_regions);
		return result;
	}

	inline Graph handoff(bool different_lengths) {
		Rows rows;
		U constexpr triangle = 3072;
		for (U w = 0; w < triangle; ++w) {
			for (U l = 0; l < triangle - w; ++l) rows.rt.push_back(l);
			rows.finish();
		}
		U left = triangle;
		for (U w = 0; w < 64; ++w) {
			for (U l = 0; l < 65; ++l) rows.rt.push_back(left + l);
			rows.finish();
		}
		left += 65;
		for (U length : different_lengths ? std::initializer_list<U>{8192, 16384, 32768} : std::initializer_list<U>{16384}) {
			rows.row({left, left + length - 1});
			for (U i = 1; i + 1 < length; ++i) rows.row({left + i - 1, left + i});
			rows.row({left + length - 2});
			left += length;
		}
		rows.row({});
		rows.row({});
		auto graph = rows.graph(left);
		graph.expected = left - 1;
		graph.path_begin = triangle + 65;
		graph.dense_regions.push_back({triangle, triangle + 65});
		return graph;
	}

	inline Graph dying_during_hk(U k, bool connected) {
		Rows rows;
		U constexpr triangle = 2048;
		for (U w = 0; w < triangle; ++w) {
			for (U l = 0; l < triangle - w; ++l) rows.rt.push_back(l);
			rows.finish();
		}
		U const b = 6 * k, base = triangle, path_base = base + b + 2;
		for (U w = 0; w < b; ++w) {
			for (U l = 0; l < b + 2; ++l) rows.rt.push_back(base + l);
			if (connected) rows.rt.push_back(path_base + 16384 + 32767);
			rows.finish();
		}
		rows.row({base, path_base});
		U left = path_base;
		for (U length : {16384u, 32768u}) {
			rows.row({left, left + length - 1});
			for (U i = 1; i + 1 < length; ++i) rows.row({left + i - 1, left + i});
			rows.row({left + length - 2});
			left += length;
		}
		auto graph = rows.graph(left);
		graph.expected = left - 1;
		graph.path_begin = path_base;
		graph.dense_regions.push_back({base, base + b + 2});
		return graph;
	}

}
