#pragma once
#include <atl/types/alias.hpp>
#include <atl/types/concepts.hpp>
#include <atl/types/vertex.hpp>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace atl::graph {
	/** @brief Flat owning paths or walks. Sequence i uses edge_ids[offsets[i]..offsets[i+1]);
	 * offsets has lengths.size()+1 entries, starts at zero, and ends at edge_ids.size(). */
	template<typename Length>
		requires(std::is_arithmetic_v<Length> || atl::integral<Length>) && std::same_as<Length, std::remove_cv_t<Length>>
	struct k_shortest_walks_result {
		std::vector<Length> lengths{};		 ///< Nondecreasing lengths.
		std::vector<std::size_t> offsets{0}; ///< Boundaries of walking-order edge ID sequences.
		std::vector<vertex_id> edge_ids{};	 ///< Input indices; duplicates represent repeated edges.
	};

	/** @brief Neutral alias for the shared paths/walks result; the original struct name is preserved. */
	template<typename Length>
	using k_shortest_result = k_shortest_walks_result<Length>;
}
