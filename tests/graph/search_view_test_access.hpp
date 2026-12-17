#pragma once
#include <atl/types/alias.hpp>
#include <cstddef>

namespace atl::graph::detail {
	// Inspect retained run storage without adding a public diagnostic API.
	struct search_view_test_access {
		/** @brief Inspect the domain or marked count after a marker move. */
		template<typename Marker>
		static constexpr std::size_t marker_size(Marker const &marks) {
			if constexpr (requires { marks.size_; })
				return marks.size_;
			else if constexpr (requires { marks.stamp_; })
				return marks.stamp_.size();
			else
				return marks.seen_.size();
		}

		/** @brief Position the generation immediately before the 32-bit boundary. */
		template<typename View>
		static constexpr void before_32bit_wrap(View &view) { view.run_ = (atl::uint64(1) << 32) - 1; }

		/** @brief Read the retained iterator generation. */
		template<typename View>
		static constexpr auto generation(View const &view) { return view.run_; }

		/** @brief Read the number of current-run borrowing iterators. */
		template<typename View>
		static constexpr std::size_t cursor_count(View const &view) { return view.state_->cursors_; }

		template<typename View>
		static constexpr bool dense_run(View const &view) {
			if constexpr (requires { view.dense_reset_; })
				return view.dense_reset_;
			else
				return view.state_ && view.state_->dense_reset_;
		}

		template<typename View>
		static constexpr std::size_t touched_capacity(View const &view) {
			if constexpr (requires { view.touched_; })
				return view.touched_.capacity();
			else
				return view.state_ ? view.state_->touched_.capacity() : 0;
		}

		template<typename View>
		static constexpr std::size_t touched_size(View const &view) {
			if constexpr (requires { view.touched_; })
				return view.touched_.size();
			else if (!view.state_)
				return 0;
			else if constexpr (requires { view.state_->order_; })
				return view.state_->order_.size();
			else
				return view.state_->touched_.size();
		}

		template<typename View>
		static constexpr auto storage(View const &view) {
			if constexpr (requires { view.touched_; })
				return view.touched_.data();
			else if constexpr (requires { view.state_->order_; })
				return view.state_->order_.data();
			else
				return view.state_->touched_.data();
		}
	};
}
