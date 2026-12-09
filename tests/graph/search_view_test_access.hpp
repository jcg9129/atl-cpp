#pragma once
#include <cstddef>

namespace atl::graph::detail {
	// Inspect retained run storage without adding a public diagnostic API.
	struct search_view_test_access {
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
