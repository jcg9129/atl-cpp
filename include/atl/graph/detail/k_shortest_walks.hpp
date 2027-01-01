#pragma once
#include <atl/ds/persistent_heap.hpp>
#include <atl/graph/concepts.hpp>
#include <atl/graph/detail/edge_count.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/concepts.hpp>
#include <atl/utils/assert.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <queue>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph {
	/** @brief Flat owning walks. Walk i uses edge_ids[offsets[i]..offsets[i+1]);
	 * offsets has lengths.size()+1 entries, starts at zero, and ends at edge_ids.size(). */
	template<typename Length>
		requires(std::is_arithmetic_v<Length> || atl::integral<Length>) && std::same_as<Length, std::remove_cv_t<Length>>
	struct k_shortest_walks_result {
		std::vector<Length> lengths;		 ///< Nondecreasing walk lengths.
		std::vector<std::size_t> offsets{0}; ///< Boundaries of walking-order edge ID sequences.
		std::vector<vertex_id> edge_ids;	 ///< Input indices; duplicates represent repeated edges.
	};

	namespace detail {
		template<typename R>
		using walk_weight_t = std::remove_cvref_t<decltype(graph::weight(std::declval<std::ranges::range_reference_t<R const>>()))>;
		template<typename Sum, typename R>
		using walk_length_t = std::conditional_t<std::is_void_v<Sum>, walk_weight_t<R>, Sum>;
		template<typename Length>
		concept walk_length = (std::is_arithmetic_v<Length> || atl::integral<Length>) && std::same_as<Length, std::remove_cv_t<Length>>;
		template<typename R, typename Sum>
		concept walk_input = weighted_edge_list<R> && std::is_arithmetic_v<walk_weight_t<R>>
						  && walk_length<walk_length_t<Sum, R>> && std::constructible_from<walk_length_t<Sum, R>, walk_weight_t<R>>;

		// Nonnegative arithmetic also handles narrow integral promotion and bool.
		template<walk_length Length>
		[[nodiscard]] constexpr Length walk_add(Length a, Length b) {
			if constexpr (std::numeric_limits<Length>::is_signed) atl_assert(a >= 0 && b >= 0);
			atl_assert(b <= Length((std::numeric_limits<Length>::max)() - a));
			Length const result = Length(a + b);
			atl_assert(result - result == 0);
			return result;
		}

		/** @brief Convert a nonnegative finite input weight, asserting exact representation. */
		template<walk_length Length, typename Weight>
			requires std::is_arithmetic_v<Weight>
		[[nodiscard]] Length walk_cast(Weight weight) {
			if constexpr (std::numeric_limits<Length>::is_integer) {
				if constexpr (std::floating_point<Weight>)
					// Strict power-of-two bound avoids rounded max() at float-to-int conversion.
					atl_assert(weight < std::ldexp(Weight(1), std::numeric_limits<Length>::digits));
				else
					atl_assert(atl::uint128(weight) <= atl::uint128((std::numeric_limits<Length>::max)()));
			}
			Length const result = Length(weight);
			atl_assert(result - result == 0);
			if constexpr (std::floating_point<Weight>)
				atl_assert(Weight(result) == weight);
			else if constexpr (std::floating_point<Length>)
				atl_assert(atl::uint128(result) == atl::uint128(weight));
			return result;
		}

		template<walk_length Length>
		struct walk_sidetrack {
			Length extra{};
			vertex_id head{};
			vertex_id edge{};
		};

		template<walk_length Length>
		struct walk_cheaper {
			[[nodiscard]] constexpr bool operator()(walk_sidetrack<Length> const &a, walk_sidetrack<Length> const &b) const { return a.extra > b.extra; }
		};

		struct walk_prefix {
			std::size_t id{};
		};

		struct walk_no_prefix {};

		template<walk_length Length, bool RecordsWalks>
		struct walk_candidate {
			Length length{};
			uint32 at{};
#if defined(_MSC_VER)
			[[msvc::no_unique_address]]
#else
			[[no_unique_address]]
#endif
			std::conditional_t<RecordsWalks, walk_prefix, walk_no_prefix> prefix{};
		};

		template<bool RecordsWalks, typename Sum, typename R>
			requires walk_input<R, Sum>
		void enumerate_walks(vertex_id n, R const &input, vertex_id source, vertex_id target, std::size_t k,
							 std::vector<walk_length_t<Sum, R>> &lengths, [[maybe_unused]] std::vector<std::size_t> &offsets, [[maybe_unused]] std::vector<vertex_id> &ids) {
			using Length = walk_length_t<Sum, R>;
			using Track = walk_sidetrack<Length>;
			atl_assert(n < none && source < n && target < n);
			lengths.clear();
			if constexpr (RecordsWalks) {
				offsets.clear();
				offsets.push_back(0);
				ids.clear();
			}
			auto const m = detail::checked_edge_count(input, none - 1);
			std::vector<arc<Length>> edges;
			edges.reserve(m);
			std::vector<uint32> incoming_offset(std::size_t(n) + 1);
			for (auto it = std::ranges::begin(input); it != std::ranges::end(input); ++it) {
				auto const &e = *it;
				auto const w = graph::weight(e);
				atl_assert(graph::source(e) < n && graph::target(e) < n);
				if constexpr (std::numeric_limits<decltype(w)>::is_signed) atl_assert(w >= 0);
				// Subtraction rejects both infinities and NaNs without non-constexpr cmath.
				atl_assert(w - w == 0);
				Length const weight = detail::walk_cast<Length>(w);
				if constexpr (std::numeric_limits<Length>::is_signed) atl_assert(weight >= 0);
				atl_assert(weight - weight == 0);
				edges.push_back({graph::source(e), graph::target(e), weight});
				++incoming_offset[graph::target(e) + 1];
			}
			if (k == 0) return;
			for (vertex_id v = 0; v < n; ++v) incoming_offset[v + 1] += incoming_offset[v];
			std::vector<uint32> incoming(m);
			{
				auto fill = incoming_offset;
				for (uint32 i = 0; i < m; ++i) incoming[fill[edges[i].to]++] = i;
			}
			std::vector<Length> distance(n);
			std::vector<bool> reached(n), settled(n);
			std::vector<vertex_id> tree_edge(n, none), order;
			// Unlike dijkstra_view, this needs no max-value sentinel and supports bool
			// and atl extended integral length types. Strict relaxation keeps zero-cost
			// tree parents earlier in settlement order, hence the target tree is acyclic.
			using Entry = std::pair<Length, vertex_id>;
			std::priority_queue<Entry, std::vector<Entry>, std::greater<>> search;
			reached[target] = true;
			search.emplace(Length{}, target);
			while (!search.empty()) {
				auto const [d, v] = search.top();
				search.pop();
				if (settled[v]) continue;
				settled[v] = true;
				order.push_back(v);
				for (uint32 i = incoming_offset[v]; i < incoming_offset[v + 1]; ++i) {
					auto const id = incoming[i];
					auto const &e = edges[id];
					auto const candidate = detail::walk_add(d, e.weight);
					if (!reached[e.from] || candidate < distance[e.from]) {
						reached[e.from] = true;
						distance[e.from] = candidate;
						tree_edge[e.from] = id;
						search.emplace(candidate, e.from);
					}
				}
			}
			if (!reached[source]) return;
			std::vector<uint32> track_offset(std::size_t(n) + 1);
			auto const is_track = [&](uint32 i) {
				auto const &e = edges[i];
				return reached[e.from] && reached[e.to] && tree_edge[e.from] != i;
			};
			for (uint32 i = 0; i < m; ++i)
				if (is_track(i)) ++track_offset[edges[i].from + 1];
			for (vertex_id v = 0; v < n; ++v) track_offset[v + 1] += track_offset[v];
			std::vector<Track> tracks(track_offset[n]);
			{
				auto fill = track_offset;
				for (uint32 i = 0; i < m; ++i) {
					if (!is_track(i)) continue;
					auto const &e = edges[i];
					auto const route = detail::walk_add(e.weight, Length(distance[e.to]));
					atl_assert(route >= distance[e.from]);
					tracks[fill[e.from]++] = {Length(route - distance[e.from]), e.to, i};
				}
			}
			atl::persistent_heap_forest<Track, walk_cheaper<Length>> heaps;
			std::vector<uint32> roots(n);
			for (auto v : order) {
				auto const parent = v == target ? 0 : roots[edges[tree_edge[v]].to];
				roots[v] = heaps.push_range(parent, std::span<Track const>(tracks).subspan(track_offset[v], track_offset[v + 1] - track_offset[v]));
			}

			struct walk_link {
				std::size_t parent;
				vertex_id edge;
			};

			std::vector<walk_link> history;
			std::vector<vertex_id> reversed;
			auto const emit = [&]([[maybe_unused]] std::size_t chain) {
				if constexpr (RecordsWalks) {
					reversed.clear();
					while (chain != 0) {
						auto const &link = history[chain - 1];
						reversed.push_back(link.edge);
						chain = link.parent;
					}
					auto v = source;
					auto const follow = [&](vertex_id stop) {
						while (v != stop) {
							auto const edge = tree_edge[v];
							atl_assert(edge != none);
							ids.push_back(edge);
							v = edges[edge].to;
						}
					};
					for (auto it = reversed.rbegin(); it != reversed.rend(); ++it) {
						follow(edges[*it].from);
						ids.push_back(*it);
						v = edges[*it].to;
					}
					follow(target);
					offsets.push_back(ids.size());
				}
			};
			using Candidate = walk_candidate<Length, RecordsWalks>;
			auto const longer = [](Candidate const &a, Candidate const &b) { return a.length > b.length; };
			std::priority_queue<Candidate, std::vector<Candidate>, decltype(longer)> queue(longer);
			auto const enqueue = [&](Length length, uint32 at, [[maybe_unused]] std::size_t prefix) {
				Candidate candidate{length, at, {}};
				if constexpr (RecordsWalks) candidate.prefix.id = prefix;
				queue.push(candidate);
			};
			lengths.push_back(distance[source]);
			emit(0);
			if (k == 1) return;
			if (auto const h = roots[source]; !heaps.empty(h)) enqueue(detail::walk_add(Length(distance[source]), heaps.top(h).extra), h, 0);
			while (lengths.size() < k && !queue.empty()) {
				auto const c = queue.top();
				queue.pop();
				lengths.push_back(c.length);
				auto const here = heaps.top(c.at);
				std::size_t prefix = 0, chain = 0;
				if constexpr (RecordsWalks) {
					prefix = c.prefix.id;
					history.push_back({prefix, here.edge});
					chain = history.size();
				}
				emit(chain);
				if (lengths.size() == k) break;
				for (auto child : {heaps.left(c.at), heaps.right(c.at)})
					if (!heaps.empty(child)) enqueue(detail::walk_add(c.length, Length(heaps.top(child).extra - here.extra)), child, prefix);
				if (auto const h = roots[here.head]; !heaps.empty(h)) enqueue(detail::walk_add(c.length, heaps.top(h).extra), h, chain);
			}
		}
	}
}
