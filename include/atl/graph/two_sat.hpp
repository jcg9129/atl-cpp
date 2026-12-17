#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/scc.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace atl::graph {
	/**
	 * @brief Incremental clause builder with a fresh linear SCC solve on each call.
	 * Auxiliary variables for at_most_one are internal; results cover only user variables.
	 * @pre Twice the total variable count is below `none`; twice the clause
	 * count fits `uint32` (asserted). Allocation failures propagate.
	 */
	class two_sat {
	public:
		/** @brief The proposition that a zero-based user variable equals a boolean value. */
		struct literal {
			std::size_t variable; ///< Zero-based user variable index.
			bool is_positive;	  ///< True for the variable itself, false for its negation.

			/** @brief Negate this proposition. */
			[[nodiscard]] constexpr literal operator~() const noexcept { return {variable, !is_positive}; }
		};

		/** @brief One byte per user variable, 0 for false and 1 for true. */
		using assignment = std::vector<uint8>;

	private:
		std::size_t variables_;
		std::size_t total_variables_;
		std::vector<arc<>> clauses_;

		[[nodiscard]] constexpr vertex_id encode(literal a) const {
			atl_assert(a.variable < variables_);
			return vertex_id(2 * a.variable + std::size_t(a.is_positive));
		}

		constexpr void clause(vertex_id a, vertex_id b) {
			atl_assert(clauses_.size() < none / 2);
			clauses_.push_back({a, b});
		}

		[[nodiscard]] constexpr vertex_id auxiliary() {
			atl_assert(total_variables_ < none / 2);
			return vertex_id(2 * total_variables_++ + 1);
		}

	public:
		/** @brief Create an unconstrained formula on variables `[0, variables)`.
		 * @pre `variables <= none / 2` (asserted). @complexity O(1)
		 */
		constexpr explicit two_sat(std::size_t variables) : variables_(variables), total_variables_(variables) {
			atl_assert(variables <= none / 2);
		}

		/** @brief Independent copy of the formula. */
		constexpr two_sat(two_sat const &) = default;

		/** @brief Transfer the formula, leaving an empty source. */
		constexpr two_sat(two_sat &&other) noexcept
			: variables_(std::exchange(other.variables_, 0)), total_variables_(std::exchange(other.total_variables_, 0)), clauses_(std::move(other.clauses_)) { other.clauses_.clear(); }

		/** @brief Copy with the basic exception guarantee; failure leaves an empty formula. */
		constexpr two_sat &operator=(two_sat const &other) {
			if (this == std::addressof(other)) return *this;
			try {
				clauses_ = other.clauses_;
				variables_ = other.variables_;
				total_variables_ = other.total_variables_;
			} catch (...) {
				clauses_.clear();
				variables_ = 0;
				total_variables_ = 0;
				throw;
			}
			return *this;
		}

		/** @brief Transfer the formula, leaving an empty source. */
		constexpr two_sat &operator=(two_sat &&other) noexcept {
			if (this == std::addressof(other)) return *this;
			clauses_ = std::move(other.clauses_);
			other.clauses_.clear();
			variables_ = std::exchange(other.variables_, 0);
			total_variables_ = std::exchange(other.total_variables_, 0);
			return *this;
		}

		/** @brief Add `(a or b)`. @pre Both variables are user indices (asserted).
		 * @complexity Amortized O(1), as for every fixed-size constraint helper.
		 */
		constexpr void add_clause(literal a, literal b) { clause(encode(a), encode(b)); }

		/** @brief Add `a implies b`, including its contrapositive. */
		constexpr void add_implication(literal a, literal b) { add_clause(~a, b); }

		/** @brief Require a to be true. */
		constexpr void force(literal a) { add_clause(a, a); }

		/** @brief Require a and b to have equal truth values. */
		constexpr void add_equal(literal a, literal b) {
			add_implication(a, b);
			add_implication(b, a);
		}

		/** @brief Require a and b to have different truth values. */
		constexpr void add_different(literal a, literal b) { add_equal(a, ~b); }

		/**
		 * @brief Require at most one supplied literal occurrence to be true.
		 * Uses k-1 auxiliary prefix variables and at most 3k-4 binary clauses
		 * (Sinz sequential encoding); k=0 or 1 adds no constraints.
		 * @pre Every literal names a user variable (asserted). Duplicates count separately.
		 * @complexity Amortized O(k) time and O(k) stored clauses/auxiliaries; O(m+k) worst-case
		 * time when the existing m clauses need reallocation. O(1) temporary storage excludes reallocation.
		 */
		template<std::ranges::input_range R>
			requires std::convertible_to<std::ranges::range_reference_t<R>, literal>
		constexpr void at_most_one(R &&literals) {
			auto it = std::ranges::begin(literals);
			auto const end = std::ranges::end(literals);
			if (it == end) return;
			vertex_id previous = encode(*it);
			++it;
			if (it == end) return;
			vertex_id prefix = auxiliary();
			clause(previous ^ 1U, prefix);
			for (;;) {
				auto const current = encode(*it);
				++it;
				clause(current ^ 1U, prefix ^ 1U);
				if (it == end) break;
				auto const next = auxiliary();
				clause(current ^ 1U, next);
				clause(prefix ^ 1U, next);
				prefix = next;
			}
		}

		/**
		 * @brief Solve all clauses added so far; the builder remains reusable.
		 * @return A byte assignment on user variables, or nullopt if unsatisfiable.
		 * @complexity O(n + m) time and storage for n total variables and m clauses.
		 */
		[[nodiscard]] constexpr std::optional<assignment> solve() const {
			std::vector<arc<>> implications;
			implications.reserve(2 * clauses_.size());
			for (auto const &c : clauses_) {
				implications.push_back({c.from ^ 1U, c.to});
				implications.push_back({c.to ^ 1U, c.from});
			}
			auto const partition = graph::scc(csr(2 * total_variables_, implications));
			for (std::size_t v = 0; v < total_variables_; ++v)
				if (partition.component[2 * v] == partition.component[2 * v + 1]) return std::nullopt;
			assignment result(variables_);
			for (std::size_t v = 0; v < variables_; ++v)
				result[v] = uint8(partition.component[2 * v + 1] > partition.component[2 * v]);
			return result;
		}
	};
}
