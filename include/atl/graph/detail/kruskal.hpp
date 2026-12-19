#pragma once
#include <atl/graph/detail/spanning_forest.hpp>
#include <array>
#include <cstddef>
#include <memory>
#include <ranges>

namespace atl::graph::detail {
	struct forest_builtin_sort {};

	// graph::weight copies scalar weights (so bit-fields work) and references the rest.
	template<typename E>
	constexpr decltype(auto) forest_project_weight(E const &e) {
		return graph::weight(e);
	}

	template<typename R>
	inline constexpr bool forest_reference_weight_v = std::is_lvalue_reference_v<
		decltype(detail::forest_project_weight(std::declval<std::ranges::range_reference_t<R const>>()))>;

	// The concept and invocation use this exact projection, including its iterator's
	// copy/assignment properties. Prvalue records must not expose dangling weights.
	template<typename R>
	struct forest_weight_projection {
		std::ranges::iterator_t<R const> first;
		using W = list_weight_t<R>;
		using result_type = std::conditional_t<std::is_lvalue_reference_v<std::ranges::range_reference_t<R const>> && forest_reference_weight_v<R>, W const &, W>;

		constexpr result_type operator()(vertex_id id) const {
			auto &&e = first[std::ranges::range_difference_t<R const>(id)];
			return detail::forest_project_weight(e);
		}
	};

	// Any random-access range is projected in place: weights are returned by value unless
	// both the record and graph::weight's result are lvalues.
	template<typename R>
	concept forest_projectable_range = std::ranges::random_access_range<R const>;

	template<typename R>
	using forest_materialized_t = std::vector<arc<list_weight_t<R>>>;

	template<typename Sorter, typename R>
	concept kruskal_sorter =
		std::invocable<Sorter &, std::span<vertex_id>, std::ranges::less, forest_weight_projection<forest_materialized_t<R>> &>
		&& (!forest_projectable_range<R>
			|| std::invocable<Sorter &, std::span<vertex_id>, std::ranges::less, forest_weight_projection<R> &>);

	template<typename R, typename Sum, typename Sorter>
	concept forest_sorter_input = forest_input<R, Sum, std::ranges::less> && kruskal_sorter<Sorter, R>;

	template<typename R>
	constexpr bool forest_valid_endpoints(vertex_id n, R const &edges) {
		auto it = std::ranges::begin(edges);
		auto last = std::ranges::end(edges);
		for (; it != last; ++it) {
			auto &&e = *it;
			if (graph::source(e) >= n || graph::target(e) >= n) return false;
		}
		return true;
	}
}

namespace atl::graph::detail {
	// Kruskal sorts with radix only for integral weights of at most 64 bits (not bool) under
	// exactly std::less<> or std::greater<>; every other weight or comparator, including extended
	// integers such as __int128, uses comparison sorting. Both give the same order.
	template<typename W, typename Compare>
	inline constexpr bool forest_radix_weight_v = std::integral<W> && !std::same_as<W, bool> && sizeof(W) <= sizeof(uint64)
											   && (std::same_as<Compare, std::less<>> || std::same_as<Compare, std::greater<>>);

	// Stable byte passes preserve increasing IDs among equivalent integral keys: one pass per byte
	// of W, skipping bytes that are equal in every key.
	template<typename W, typename Key>
	constexpr bool forest_radix(std::vector<vertex_id> &ids, Key const &key) {
		if (ids.size() < 2) return false;

		bool ordered = true, reversed = true;
		auto previous = key(ids.front());
		for (std::size_t i = 1; i < ids.size(); ++i) {
			auto value = key(ids[i]);
			if (value < previous) ordered = false;
			if (previous < value) reversed = false;
			if (!ordered && !reversed) break;
			previous = value;
		}
		if (ordered) return false;
		if (reversed) {
			std::size_t output = 0;
			for (std::size_t last = ids.size(); last != 0;) {
				auto first = last - 1;
				auto value = key(vertex_id(first));
				while (first != 0 && key(vertex_id(first - 1)) == value) --first;
				for (auto i = first; i < last; ++i) ids[output++] = vertex_id(i);
				last = first;
			}
			return false;
		}
		std::array<std::array<std::size_t, 256>, sizeof(W)> counts{};
		std::array<std::vector<uint8>, sizeof(W)> bytes;
		for (auto id : ids) {
			auto value = key(id);
			for (std::size_t pass = 0; pass < sizeof(W); ++pass)
				++counts[pass][std::size_t((value >> (pass * 8)) & 255U)];
		}
		std::size_t active = 0;
		for (auto const &count : counts)
			if (std::ranges::find(count, ids.size()) == count.end()) ++active;
		if (active == 1) {
			// The input permutation is still identity. Regenerate each source ID
			// instead of retaining a second m-element array for one scatter.
			for (std::size_t pass = 0; pass < sizeof(W); ++pass) {
				auto &count = counts[pass];
				if (std::ranges::find(count, ids.size()) != count.end()) continue;
				std::size_t offset = 0;
				for (auto &bucket : count) {
					auto size = bucket;
					bucket = offset;
					offset += size;
				}
				for (std::size_t i = 0; i < ids.size(); ++i) {
					auto id = vertex_id(i);
					ids[count[std::size_t((key(id) >> (pass * 8)) & 255U)]++] = id;
				}
				return true;
			}
		}
		if (ids.size() < 524288 && active > 1) {
			// Move separate contiguous key/ID arrays in lockstep. Each pass reads
			// keys sequentially instead of chasing IDs back into edge records.
			// Keys are stored only as wide as the highest varying byte needs.
			std::size_t highest = 0;
			for (std::size_t pass = 0; pass < sizeof(W); ++pass)
				if (std::ranges::find(counts[pass], ids.size()) == counts[pass].end()) highest = pass;
			auto lockstep = [&]<typename K>() {
				std::vector<K> keys(ids.size()), next_keys(ids.size());
				std::vector<vertex_id> next_ids(ids.size());
				for (std::size_t i = 0; i < ids.size(); ++i) keys[i] = K(key(ids[i]));
				for (std::size_t pass = 0; pass <= highest; ++pass) {
					auto &count = counts[pass];
					if (std::ranges::find(count, ids.size()) != count.end()) continue;
					std::size_t offset = 0;
					for (auto &bucket : count) {
						auto size = bucket;
						bucket = offset;
						offset += size;
					}
					for (std::size_t i = 0; i < ids.size(); ++i) {
						auto destination = count[std::size_t((keys[i] >> (pass * 8)) & 255U)]++;
						next_keys[destination] = keys[i];
						next_ids[destination] = ids[i];
					}
					keys.swap(next_keys);
					ids.swap(next_ids);
				}
			};
			// Bytes above `highest` are equal across all keys, so truncation keeps the order.
			if (highest < 2)
				lockstep.template operator()<uint16>();
			else if constexpr (sizeof(W) <= 4)
				lockstep.template operator()<uint32>();
			else if (highest < 4)
				lockstep.template operator()<uint32>();
			else
				lockstep.template operator()<uint64>();
			return true;
		}
		std::size_t first_pass = sizeof(W);
		for (std::size_t pass = 0; pass < sizeof(W); ++pass) {
			if (std::ranges::find(counts[pass], ids.size()) != counts[pass].end()) continue;
			if (first_pass == sizeof(W))
				first_pass = pass;
			else
				bytes[pass].resize(ids.size());
		}
		if (first_pass == sizeof(W)) return false;
		std::vector<vertex_id> buffer(ids.size());
		{
			auto &count = counts[first_pass];
			std::size_t offset = 0;
			for (auto &bucket : count) {
				auto size = bucket;
				bucket = offset;
				offset += size;
			}
			// Identity input lets the first scatter share the remaining-plane pass.
			for (std::size_t i = 0; i < ids.size(); ++i) {
				auto id = vertex_id(i);
				auto value = key(id);
				buffer[count[std::size_t((value >> (first_pass * 8)) & 255U)]++] = id;
				for (std::size_t pass = first_pass + 1; pass < sizeof(W); ++pass)
					if (!bytes[pass].empty()) bytes[pass][id] = uint8((value >> (pass * 8)) & 255U);
			}
			ids.swap(buffer);
		}

		for (std::size_t pass = first_pass + 1; pass < sizeof(W); ++pass) {
			auto &count = counts[pass];
			if (std::ranges::find(count, ids.size()) != count.end()) continue;
			std::size_t offset = 0;
			for (auto &bucket : count) {
				auto size = bucket;
				bucket = offset;
				offset += size;
			}
			// A byte plane keeps each indirect read independent of record size.
			auto const &row = bytes[pass];
			for (auto id : ids) buffer[count[row[id]]++] = id;
			ids.swap(buffer);
		}
		return true;
	}

	template<typename R, typename Compare, typename Scan, typename Sorter>
	constexpr void forest_sorted_indexed(vertex_id n, R const &edges, std::size_t count, Compare const &comp, Scan const &scan, Sorter &sorter) {
		auto const first = std::ranges::begin(edges);
		auto at = [first](vertex_id id) -> decltype(auto) { return first[std::ranges::range_difference_t<R const>(id)]; };
		atl_assert(detail::forest_valid_endpoints(n, edges));
		std::vector<vertex_id> ids(n <= 1 ? 0 : count);
		for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = vertex_id(i);
		using W = list_weight_t<R>;
		bool indirect = true;
		auto const less = [&](vertex_id a, vertex_id b) {
			auto &&ea = at(a);
			auto &&eb = at(b);
			W const &wa = graph::weight(ea);
			W const &wb = graph::weight(eb);
			if (std::invoke(comp, wa, wb)) return true;
			return !std::invoke(comp, wb, wa) && a < b;
		};
		if constexpr (!std::same_as<std::remove_cvref_t<Sorter>, detail::forest_builtin_sort>) {
			if (!ids.empty()) {
				auto weight_of = detail::forest_weight_projection<R>{first};
				// The sorter gets its own copy: the debug check below must not depend on what it did to it.
				auto sorter_projection = weight_of;
				std::invoke(sorter, std::span<vertex_id>(ids), std::ranges::less{}, sorter_projection);
				atl_assert(([&] {
					std::vector<bool> seen(ids.size());
					for (auto id : ids) {
						if (std::size_t(id) >= ids.size() || seen[id]) return false;
						seen[id] = true;
					}
					for (std::size_t i = 1; i < ids.size(); ++i)
						if (std::ranges::less{}(weight_of(ids[i]), weight_of(ids[i - 1]))) return false;
					return true;
				})());
			}
		} else {
			if constexpr (detail::forest_radix_weight_v<W, Compare>) {
				if (ids.size() < 256)
					std::ranges::sort(ids, less);
				else {
					using U = std::make_unsigned_t<W>;
					auto key = [&](vertex_id id) {
						U value = static_cast<U>(graph::weight(at(id)));
						if constexpr (std::is_signed_v<W>) value ^= U(U(1) << (sizeof(W) * 8 - 1));
						if constexpr (std::same_as<Compare, std::greater<>>) value = U(~value);
						return value;
					};
					indirect = detail::forest_radix<W>(ids, key);
				}
			} else
				std::ranges::sort(ids, less);
		}
		std::invoke(scan, ids, at, indirect && std::ranges::contiguous_range<R const>);
	}

	template<typename Size>
	constexpr std::size_t forest_checked_count(Size size) {
		if constexpr (std::numeric_limits<Size>::is_signed) atl_assert(size >= Size(0));
		using Count = std::common_type_t<Size, uint64>;
		atl_assert(Count(size) <= Count(none));
		return std::size_t(size);
	}

	// Materialized vectors enter the indexed body directly, including on 32-bit hosts.
	template<typename R, typename Compare, typename Scan, typename Sorter = detail::forest_builtin_sort>
	constexpr void forest_sorted(vertex_id n, R const &edges, Compare const &comp, Scan const &scan, Sorter &&sorter = {}) {
		using Difference = std::ranges::range_difference_t<R const>;
		std::size_t count = 0;
		if (n <= 1) {
			if constexpr (std::ranges::sized_range<R const>) {
				static_cast<void>(detail::forest_checked_count(std::ranges::size(edges)));
				atl_assert(detail::forest_valid_endpoints(n, edges));
			} else {
				// Debug-only traversal: release builds do not walk an unsized range they will not use.
				atl_assert(([&] {
					std::size_t seen = 0;
					auto const last = std::ranges::end(edges);
					for (auto it = std::ranges::begin(edges); it != last; ++it, ++seen) {
						auto &&e = *it;
						if (seen >= std::size_t(none) || graph::source(e) >= n || graph::target(e) >= n) return false;
					}
					return true;
				})());
			}
			detail::forest_materialized_t<R> empty;
			detail::forest_sorted_indexed(n, empty, 0, comp, scan, sorter);
			return;
		}
		if constexpr (std::ranges::sized_range<R const>) {
			count = detail::forest_checked_count(std::ranges::size(edges));
			if constexpr (std::ranges::random_access_range<R const>
						  && (std::same_as<std::remove_cvref_t<Sorter>, detail::forest_builtin_sort> || forest_projectable_range<R>)) {
				if (uint64(count) <= uint64((std::numeric_limits<Difference>::max)())) {
					detail::forest_sorted_indexed(n, edges, count, comp, scan, sorter);
					return;
				}
			}
		} else if constexpr (std::ranges::random_access_range<R const>
							 && (std::same_as<std::remove_cvref_t<Sorter>, detail::forest_builtin_sort> || forest_projectable_range<R>) && (std::numeric_limits<Difference>::digits >= std::numeric_limits<vertex_id>::digits)) {
			count = detail::forest_checked_count(std::ranges::distance(edges));
			detail::forest_sorted_indexed(n, edges, count, comp, scan, sorter);
			return;
		}
		std::vector<arc<list_weight_t<R>>> records;
		if constexpr (std::ranges::sized_range<R const>) records.reserve(count);
		auto it = std::ranges::begin(edges);
		auto last = std::ranges::end(edges);
		for (; it != last; ++it) {
			auto const &e = *it;
			atl_assert(records.size() < none);
			records.push_back({graph::source(e), graph::target(e), graph::weight(e)});
		}
		detail::forest_sorted_indexed(n, records, records.size(), comp, scan, sorter);
	}
}
