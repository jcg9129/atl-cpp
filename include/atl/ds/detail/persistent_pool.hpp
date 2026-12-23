#pragma once

#include <atl/config.hpp>
#include <memory>

namespace atl::detail {
	/** @brief Allocate only on first reuse; keep allocation and exception cleanup off the update path. */
	template<typename Pool>
	ATL_COLD_NOINLINE
		std::shared_ptr<Pool>
		make_empty_persistent_pool() {
		return std::make_shared<Pool>();
	}

	/** @brief Materialize the default pool when an empty version first needs storage. */
	template<typename Pool>
	void ensure_persistent_pool(std::shared_ptr<Pool> &shared) {
		if (!shared) [[unlikely]]
			shared = atl::detail::make_empty_persistent_pool<Pool>();
	}
}
