#pragma once

#include <ranges>

namespace audit_ranges {
	// range-for accepts this member sentinel. The ranges CPO rejects it and finds the ADL end instead.
	template<typename T>
	struct split_range {
		T value; ///< Single element selected by the ranges CPOs.

		T const *begin() const { return &value; }

		struct sentinel {
			explicit sentinel(int) {}

			friend bool operator==(T const *, sentinel) { return true; }
		};

		sentinel end() const { return sentinel(0); }

		friend T const *end(split_range const &range) { return &range.value + 1; }
	};

	static_assert(std::ranges::input_range<split_range<int> const>);
}
