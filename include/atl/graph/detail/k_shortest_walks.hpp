#pragma once
#include <atl/ds/persistent_heap.hpp>
#include <atl/graph/concepts.hpp>
#include <atl/graph/detail/edge_count.hpp>
#include <atl/graph/detail/floating_key.hpp>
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
				if constexpr (std::floating_point<Weight>) {
					// No finite Weight reaches the bound when the integer covers its exponent range.
					// Otherwise a strict power-of-two bound avoids a rounded max() at conversion.
					if constexpr (std::numeric_limits<Length>::digits < std::numeric_limits<Weight>::max_exponent)
						atl_assert(weight < std::ldexp(Weight(1), std::numeric_limits<Length>::digits));
				} else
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

		template<walk_length Length, bool RecordsWalks>
		struct walk_sidetrack {
			Length extra{};
			vertex_id head{};
		};

		template<walk_length Length>
		struct walk_sidetrack<Length, true> {
			Length extra{};
			vertex_id head{}, edge{};
		};

		template<walk_length Length, bool RecordsWalks>
		struct walk_cheaper {
			[[nodiscard]] constexpr bool operator()(walk_sidetrack<Length, RecordsWalks> const &a, walk_sidetrack<Length, RecordsWalks> const &b) const { return a.extra > b.extra; }
		};

		template<typename Index>
		struct walk_prefix {
			Index id{};
		};

		struct walk_no_prefix {};

		template<walk_length Length, bool RecordsWalks, typename Index>
		struct walk_candidate {
			Length length{};
			uint32 at{};
#if defined(_MSC_VER)
			[[msvc::no_unique_address]]
#else
			[[no_unique_address]]
#endif
			std::conditional_t<RecordsWalks, walk_prefix<Index>, walk_no_prefix> prefix{};
		};

		template<bool RecordsWalks, typename Sum, typename Index, typename R>
			requires walk_input<R, Sum>
		void enumerate_walks_with_index(vertex_id n, R const &input, vertex_id source, vertex_id target, std::size_t k,
										std::vector<walk_length_t<Sum, R>> &lengths, [[maybe_unused]] std::vector<std::size_t> &offsets, [[maybe_unused]] std::vector<vertex_id> &ids) {
			using Length = walk_length_t<Sum, R>;
			using Key = std::conditional_t<std::floating_point<Length>, floating_key_t<Length>, Length>;
			using Track = walk_sidetrack<Key, RecordsWalks>;
			atl_assert(n < none && source < n && target < n);
			lengths.clear();
			if constexpr (RecordsWalks) {
				offsets.clear();
				offsets.push_back(0);
				ids.clear();
			}
			auto const m = detail::checked_edge_count(input, none - 1);
			auto const validate = [&](auto const &e) {
				auto const w = graph::weight(e);
				atl_assert(graph::source(e) < n && graph::target(e) < n);
				if constexpr (std::numeric_limits<decltype(w)>::is_signed) atl_assert(w >= 0);
				// Subtraction rejects both infinities and NaNs without non-constexpr cmath.
				atl_assert(w - w == 0);
				[[maybe_unused]] Length const weight = detail::walk_cast<Length>(w);
				if constexpr (std::numeric_limits<Length>::is_signed) atl_assert(weight >= 0);
			};
			if (k == 0) {
				for (auto it = std::ranges::begin(input); it != std::ranges::end(input); ++it) validate(*it);
				return;
			}
			// Only reconstruction needs random access to the original edge endpoints.
			std::vector<std::pair<vertex_id, vertex_id>> edges;
			if constexpr (RecordsWalks) edges.reserve(m);
			std::vector<vertex_id> tree_edge(n, none), next(n);
			atl::persistent_heap_forest<Track, walk_cheaper<Key, RecordsWalks>> heaps;
			std::vector<uint32> roots(n);
			Key base{};
			{
				std::vector<vertex_id> order;
				std::vector<uint32> track_offset(std::size_t(n) + 1);
				std::vector<Track> tracks;
				{
					std::vector<Key> distance(n);
					std::vector<bool> reached(n);
					{
						std::vector<uint32> incoming_offset(std::size_t(n) + 1);
						for (auto it = std::ranges::begin(input); it != std::ranges::end(input); ++it) {
							auto const &e = *it;
							validate(e);
							if constexpr (RecordsWalks) edges.emplace_back(graph::source(e), graph::target(e));
							++incoming_offset[graph::target(e) + 1];
						}
						for (vertex_id v = 0; v < n; ++v) incoming_offset[v + 1] += incoming_offset[v];

						struct incoming_edge {
							Key weight;
							vertex_id tail, id;
						};

						// Store weights beside reversed arcs, avoiding an indirect edge-list load
						// on every relaxation. Release all of this scratch before heap construction.
						std::vector<incoming_edge> incoming(m);
						{
							auto fill = incoming_offset;
							uint32 id = 0;
							for (auto it = std::ranges::begin(input); it != std::ranges::end(input); ++it) {
								auto const &e = *it;
								incoming[fill[graph::target(e)]++] = {Key(detail::walk_cast<Length>(graph::weight(e))), graph::source(e), id};
								++id;
							}
						}
						// No max-value sentinel: bool and extended integers are supported, and
						// max() is a valid distance. Strict relaxation keeps tree parents earlier
						// in settlement order, including zero-cost ties. Stale keys need no bitset.
						using Entry = std::pair<Key, vertex_id>;
						std::priority_queue<Entry, std::vector<Entry>, std::greater<>> search;
						reached[target] = true;
						search.emplace(Key{}, target);
						while (!search.empty()) {
							auto const [d, v] = search.top();
							search.pop();
							if (d != distance[v]) continue;
							order.push_back(v);
							for (uint32 i = incoming_offset[v]; i < incoming_offset[v + 1]; ++i) {
								auto const &e = incoming[i];
								auto const candidate = detail::walk_add(d, e.weight);
								if (!reached[e.tail] || candidate < distance[e.tail]) {
									reached[e.tail] = true;
									distance[e.tail] = candidate;
									tree_edge[e.tail] = e.id;
									next[e.tail] = v;
									search.emplace(candidate, e.tail);
								}
							}
						}
					}
					if (!reached[source]) return;
					auto const is_track = [&](auto const &e, uint32 id) {
						return reached[graph::source(e)] && reached[graph::target(e)] && tree_edge[graph::source(e)] != id;
					};
					{
						uint32 id = 0;
						for (auto it = std::ranges::begin(input); it != std::ranges::end(input); ++it) {
							if (is_track(*it, id)) ++track_offset[graph::source(*it) + 1];
							++id;
						}
					}
					for (vertex_id v = 0; v < n; ++v) track_offset[v + 1] += track_offset[v];
					tracks.resize(track_offset[n]);
					{
						auto fill = track_offset;
						uint32 id = 0;
						for (auto it = std::ranges::begin(input); it != std::ranges::end(input); ++it) {
							auto const &e = *it;
							if (is_track(e, id)) {
								auto const u = graph::source(e), v = graph::target(e);
								auto const route = detail::walk_add(Key(detail::walk_cast<Length>(graph::weight(e))), Key(distance[v]));
								atl_assert(route >= distance[u]);
								if constexpr (RecordsWalks)
									tracks[fill[u]++] = {Key(route - distance[u]), v, id};
								else
									tracks[fill[u]++] = {Key(route - distance[u]), v};
							}
							++id;
						}
					}
					base = distance[source];
				} // Distances and reachability are no longer needed by the heaps.
				for (auto v : order) {
					auto const parent = v == target ? 0 : roots[next[v]];
					roots[v] = heaps.push_range(parent, std::span<Track const>(tracks).subspan(track_offset[v], track_offset[v + 1] - track_offset[v]));
				}
			} // Enumeration retains only heap roots and reconstruction's tree links.

			struct walk_link {
				Index parent;
				vertex_id edge;
			};

			std::vector<walk_link> history;
			std::vector<vertex_id> reversed;
			auto const emit = [&]([[maybe_unused]] Index chain) {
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
							v = next[v];
						}
					};
					for (auto it = reversed.rbegin(); it != reversed.rend(); ++it) {
						follow(edges[*it].first);
						ids.push_back(*it);
						v = edges[*it].second;
					}
					follow(target);
					offsets.push_back(ids.size());
				}
			};
			using Candidate = walk_candidate<Key, RecordsWalks, Index>;
			auto const longer = [](Candidate const &a, Candidate const &b) { return a.length > b.length; };
			std::priority_queue<Candidate, std::vector<Candidate>, decltype(longer)> queue(longer);
			auto const enqueue = [&](Key length, uint32 at, [[maybe_unused]] Index prefix) {
				Candidate candidate{length, at, {}};
				if constexpr (RecordsWalks) candidate.prefix.id = prefix;
				queue.push(candidate);
			};
			auto const report = [&](Key length) {
				if constexpr (!std::floating_point<Length>) atl_assert(length <= Key((std::numeric_limits<Length>::max)()));
				Length const result = static_cast<Length>(length);
				// A widened key just above max() may still round to a finite Length.
				// Subtraction checks finiteness in constant evaluation too.
				if constexpr (std::floating_point<Length>) atl_assert(result - result == 0);
				lengths.push_back(result);
			};
			report(base);
			emit(0);
			if (k == 1) return;
			if (auto const h = roots[source]; !heaps.empty(h)) enqueue(detail::walk_add(base, heaps.top(h).extra), h, 0);
			while (lengths.size() < k && !queue.empty()) {
				auto const c = queue.top();
				queue.pop();
				report(c.length);
				auto const here = heaps.top(c.at);
				Index prefix = 0, chain = 0;
				if constexpr (RecordsWalks) {
					prefix = c.prefix.id;
					history.push_back({prefix, here.edge});
					chain = Index(history.size());
				}
				emit(chain);
				if (lengths.size() == k) break;
				for (auto child : {heaps.left(c.at), heaps.right(c.at)})
					if (!heaps.empty(child)) enqueue(detail::walk_add(c.length, Key(heaps.top(child).extra - here.extra)), child, prefix);
				if (auto const h = roots[here.head]; !heaps.empty(h)) enqueue(detail::walk_add(c.length, heaps.top(h).extra), h, chain);
			}
		}

		template<bool RecordsWalks, typename Sum, typename R>
			requires walk_input<R, Sum>
		void enumerate_walks(vertex_id n, R const &input, vertex_id source, vertex_id target, std::size_t k,
							 std::vector<walk_length_t<Sum, R>> &lengths, std::vector<std::size_t> &offsets, std::vector<vertex_id> &ids) {
			// There are at most k-1 history links. Keep common queues and links at
			// 16/8 bytes for int64 lengths, without limiting the public size_t count.
			if constexpr (!RecordsWalks)
				detail::enumerate_walks_with_index<false, Sum, uint32>(n, input, source, target, k, lengths, offsets, ids);
			else if (k <= (std::numeric_limits<uint32>::max)())
				detail::enumerate_walks_with_index<RecordsWalks, Sum, uint32>(n, input, source, target, k, lengths, offsets, ids);
			else
				detail::enumerate_walks_with_index<RecordsWalks, Sum, std::size_t>(n, input, source, target, k, lengths, offsets, ids);
		}
	}
}
