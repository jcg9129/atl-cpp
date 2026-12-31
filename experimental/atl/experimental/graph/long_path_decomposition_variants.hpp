#pragma once
#include <atl/graph/long_path_decomposition.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <bit>
#include <cstddef>
#include <utility>
#include <vector>

namespace atl::experimental::detail {
	/** @brief Leaf-only jump rows; every vertex redirects through its long-chain bottom. */
	struct long_path_leaf_jumps {
		graph::detail::long_path_ladders ladders;
		graph::detail::long_path_jump_rows jumps;
		std::vector<uint32> leaf_row;

		constexpr void build(graph::detail::long_path_layout const &layout) {
			ladders.build(layout);
			leaf_row.assign(layout.size(), graph::none);
			uint32 leaves = 0;
			for (uint32 const v : layout.order())
				if (layout.long_child(v) == graph::none) leaf_row[v] = leaves++;
			jumps.build(layout, leaf_row, leaves);
			for (std::size_t i = layout.size(); i-- > 0;) {
				uint32 const v = layout.order()[i], child = layout.long_child(v);
				if (child != graph::none) leaf_row[v] = leaf_row[child];
			}
		}

		[[nodiscard]] constexpr graph::vertex_id ancestor(graph::detail::long_path_layout const &layout, graph::vertex_id v, uint32 k) const {
			uint32 const distance = k + layout.height(v) - 1;
			return distance == 0 ? v : jumps.ancestor(ladders, leaf_row[v], distance);
		}

		constexpr void swap(long_path_leaf_jumps &other) noexcept {
			ladders.swap(other.ladders);
			jumps.swap(other.jumps);
			leaf_row.swap(other.leaf_row);
		}
	};

	/**
	 * @brief Linear-space macro jumps with bit-mask micro subtrees. This is a
	 * size-pruned macro/micro implementation, not a transcription of Alstrup-Holm.
	 * Set b = bit_width(n). Vertices with subtree size >= b form the macro
	 * skeleton. Its leaves have disjoint subtrees of size >= b, so there are
	 * at most n/b leaves and fewer branch vertices. Mark roots, branches,
	 * branch children, and every b-th vertex of unary paths as jump nodes:
	 * m <= 4n/b. Full jump rows at those nodes cost m*bit_width(max_depth)
	 * <= 4n words. Micro components have < b <= 31 vertices. Root-path masks
	 * answer local ancestors by five popcount/select steps, with no table of
	 * tree shapes. Unary macro paths use a filtered preorder array. Queries
	 * cross at most one micro boundary and one unary path, then use one jump
	 * and one ladder lookup. Build and space O(n), query O(1) on 32-bit words.
	 */
	struct long_path_macro_micro {
		graph::detail::long_path_ladders ladders;
		graph::detail::long_path_jump_rows jumps;
		std::vector<uint32> anchor, position, mask, jump_row, macro_order;

		/** @brief Zero-based select from the low end of a nonzero 32-bit mask. */
		[[nodiscard]] static constexpr uint32 select(uint32 bits, uint32 rank) {
			uint32 offset = 0;
			for (uint32 width = 16; width != 0; width >>= 1) {
				uint32 const lower = bits & ((uint32(1) << width) - 1);
				uint32 const count = uint32(std::popcount(lower));
				if (rank >= count) {
					rank -= count;
					offset += width;
					bits >>= width;
				} else {
					bits = lower;
				}
			}
			return offset;
		}

		constexpr void build(graph::detail::long_path_layout const &layout) {
			std::size_t const n = layout.size();
			uint32 const block = uint32(std::bit_width(n));
			ladders.build(layout);
			anchor.resize(n);
			position.resize(n);
			mask.assign(n, 0);
			jump_row.assign(n, graph::none);
			std::vector<uint32> macro_children(n, 0);
			for (uint32 const v : layout.order()) {
				uint32 const p = layout.parent(v);
				if (p != graph::none && layout.exit_slot(v) - layout.slot(v) >= block) ++macro_children[p];
			}
			uint32 rows = 0;
			macro_order.clear();
			macro_order.reserve(n);
			for (uint32 const v : layout.order()) {
				uint32 const p = layout.parent(v);
				if (layout.exit_slot(v) - layout.slot(v) < block) {
					bool const is_micro_root = p == graph::none || mask[p] == 0;
					anchor[v] = is_micro_root ? v : anchor[p];
					uint32 const bit = layout.slot(v) - layout.slot(anchor[v]);
					atl_assert(bit < 31);
					mask[v] = (is_micro_root ? 0 : mask[p]) | (uint32(1) << bit);
					continue;
				}
				position[v] = uint32(macro_order.size());
				macro_order.push_back(v);
				bool const is_jump = p == graph::none || macro_children[v] > 1 || macro_children[p] != 1
								  || layout.depth(v) - layout.depth(anchor[p]) >= block;
				anchor[v] = is_jump ? v : anchor[p];
				if (is_jump) jump_row[v] = rows++;
			}
			jumps.build(layout, jump_row, rows);
		}

		[[nodiscard]] constexpr graph::vertex_id ancestor(graph::detail::long_path_layout const &layout, graph::vertex_id v, uint32 k) const {
			if (mask[v] != 0) {
				uint32 const r = anchor[v], distance = layout.depth(v) - layout.depth(r);
				if (k <= distance) return layout.order()[layout.slot(r) + select(mask[v], distance - k)];
				k -= distance + 1;
				v = layout.parent(r); // finite query beyond a micro root implies a macro parent
			}
			uint32 const r = anchor[v], distance = layout.depth(v) - layout.depth(r);
			if (k <= distance) return macro_order[position[v] - k];
			k -= distance;
			return jumps.ancestor(ladders, jump_row[r], k);
		}

		constexpr void swap(long_path_macro_micro &other) noexcept {
			ladders.swap(other.ladders);
			jumps.swap(other.jumps);
			anchor.swap(other.anchor);
			position.swap(other.position);
			mask.swap(other.mask);
			jump_row.swap(other.jump_row);
			macro_order.swap(other.macro_order);
		}
	};
}

namespace atl::experimental {
	/**
	 * @brief Same constructors, layout and ownership contract as long_path_decomposition;
	 * stores jump rows only at leaves. O(n + leaves*log n) build/storage,
	 * O(1) queries. At most 13n + leaves*bit_width(max_depth) 32-bit words.
	 */
	class long_path_decomposition_by_leaf_jumps : public graph::detail::long_path_index<detail::long_path_leaf_jumps> {
		using base = graph::detail::long_path_index<detail::long_path_leaf_jumps>;

	public:
		using base::base;
	};

	/**
	 * @brief Same constructors, layout and ownership contract as long_path_decomposition;
	 * macro jump nodes and bit-mask micro subtrees use O(n) build/storage and
	 * O(1) queries. At most 17n + m*bit_width(max_depth) <= 21n 32-bit words.
	 * See detail::long_path_macro_micro and docs/long-path-decomposition.md.
	 */
	class long_path_decomposition_by_macro_micro : public graph::detail::long_path_index<detail::long_path_macro_micro> {
		using base = graph::detail::long_path_index<detail::long_path_macro_micro>;

	public:
		using base::base;
	};
}
