#pragma once
#include <atl/graph/detail/spanning_forest.hpp>
#include <array>
#include <cstddef>
#include <ranges>

namespace atl::graph::detail {
	// Stable byte passes preserve increasing IDs among equivalent integral keys.
	template<typename W, typename Key>
	constexpr void forest_radix(std::vector<vertex_id> &ids, Key const &key) {
		if (ids.size() < 2) return;
		std::vector<vertex_id> buffer(ids.size());
		std::array<std::array<std::size_t, 256>, sizeof(W)> counts{};
		std::array<std::vector<uint8>, sizeof(W)> bytes;
		bool const cache = ids.size() >= 65536;
		if (cache)
			for (auto &row : bytes) row.resize(ids.size());
		// Count all bytes while the input is still in sequential ID order.
		for (auto id : ids) {
			auto value = key(id);
			for (std::size_t pass = 0; pass < sizeof(W); ++pass) {
				auto byte = uint8((value >> (pass * 8)) & 255U);
				++counts[pass][byte];
				if (cache) bytes[pass][id] = byte;
			}
		}
		for (std::size_t pass = 0; pass < sizeof(W); ++pass) {
			auto &count = counts[pass];
			if (std::ranges::find(count, ids.size()) != count.end()) continue;
			std::size_t offset = 0;
			for (auto &bucket : count) {
				auto size = bucket;
				bucket = offset;
				offset += size;
			}
			if (cache) {
				// A byte plane keeps each indirect read independent of record size.
				auto const &row = bytes[pass];
				for (auto id : ids) buffer[count[row[id]]++] = id;
			} else {
				for (auto id : ids) buffer[count[std::size_t((key(id) >> (pass * 8)) & 255U)]++] = id;
			}
			ids.swap(buffer);
		}
	}

	template<typename R, typename Compare, typename Accept>
	constexpr void forest_sorted(vertex_id n, R const &edges, Compare const &comp, Accept &&accept) {
		if constexpr (std::ranges::random_access_range<R const>) {
			auto const distance = std::ranges::distance(edges);
			using Count = std::common_type_t<decltype(distance), uint64>;
			atl_assert(distance >= 0 && Count(distance) <= Count(none));
			auto const first = std::ranges::begin(edges);
			auto at = [&](vertex_id id) -> decltype(auto) { return first[std::ranges::range_difference_t<R const>(id)]; };
			atl_assert(std::ranges::all_of(edges, [n](auto const &e) { return graph::source(e) < n && graph::target(e) < n; }));
			std::vector<vertex_id> ids(static_cast<std::size_t>(distance));
			for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = vertex_id(i);
			using W = list_weight_t<R>;
			auto comparison_sort = [&] {
				std::ranges::sort(ids, [&](vertex_id a, vertex_id b) {
					auto &&ea = at(a);
					auto &&eb = at(b);
					decltype(auto) wa = graph::weight(ea);
					decltype(auto) wb = graph::weight(eb);
					if (std::invoke(comp, wa, wb)) return true;
					if (std::invoke(comp, wb, wa)) return false;
					return a < b;
				});
			};
			if constexpr (std::integral<W> && !std::same_as<W, bool>
						  && (std::same_as<Compare, std::less<>> || std::same_as<Compare, std::greater<>>)) {
				if (ids.size() < 256)
					comparison_sort();
				else {
					using U = std::make_unsigned_t<W>;
					auto key = [&](vertex_id id) {
						U value = static_cast<U>(graph::weight(at(id)));
						if constexpr (std::is_signed_v<W>) value ^= U(U(1) << (sizeof(W) * 8 - 1));
						if constexpr (std::same_as<Compare, std::greater<>>) value = U(~value);
						return value;
					};
					forest_radix<W>(ids, key);
				}
			} else
				comparison_sort();
			for (auto id : ids)
				if (!std::invoke(accept, id, at(id))) break;
		} else {
			std::vector<arc<list_weight_t<R>>> records;
			for (auto const &e : edges) {
				atl_assert(records.size() < none);
				records.push_back({graph::source(e), graph::target(e), graph::weight(e)});
			}
			forest_sorted(n, records, comp, std::forward<Accept>(accept));
		}
	}
}
