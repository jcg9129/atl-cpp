/** @file
 * @brief GNU pb_ds RB/splay trees, native order statistics and custom sum metadata.
 * GNU libstdc++ is distributed under GPLv3 with the GCC Runtime Library Exception.
 */
#include <ext/pb_ds/assoc_container.hpp>
#include <ext/pb_ds/tree_policy.hpp>
#include <functional>
#include <type_traits>
#include "ds.hpp"

namespace ds_bench {
	namespace pb = __gnu_pbds;

	struct sum_metadata {
		value sum = 0;
	};

	template<typename ConstIterator, typename Iterator, typename Compare, typename Allocator>
	struct sum_update {
		using metadata_type = sum_metadata;

		void operator()(Iterator it, ConstIterator end) const {
			value total = (*it)->second;
			auto left = it.get_l_child(), right = it.get_r_child();
			if (left != end) total += left.get_metadata().sum;
			if (right != end) total += right.get_metadata().sum;
			const_cast<metadata_type &>(it.get_metadata()).sum = total;
		}
	};

	template<typename Tag, bool Sum>
	struct pbds_map {
		using tree_type = pb::tree<int, value, std::less<int>, Tag, pb::tree_order_statistics_node_update>;
		using sum_tree_type = pb::tree<int, value, std::less<int>, Tag, sum_update>;
		std::conditional_t<Sum, sum_tree_type, tree_type> tree;

		void assign(int key, value v) {
			if constexpr (Sum) {
				// pb_ds does not refresh metadata on mapped-value writes. Reinsertion
				// invokes node_update along the affected paths; this cost is timed.
				tree.erase(key);
				tree.insert({key, v});
			} else
				tree[key] = v;
		}

		bool erase(int key) { return tree.erase(key); }

		value find(int key) {
			auto it = tree.find(key);
			return it == tree.end() ? 0 : it->second;
		}

		std::size_t size() const { return tree.size(); }

		std::size_t rank(int key) { return tree.order_of_key(key); }

		value select(std::size_t index) {
			auto it = tree.find_by_order(index);
			return value(it->first) + it->second;
		}

		value prefix(int key) const {
			value total = 0;
			auto it = tree.node_begin(), end = tree.node_end();
			while (it != end) {
				if ((*it)->first < key) {
					auto left = it.get_l_child();
					if (left != end) total += left.get_metadata().sum;
					total += (*it)->second;
					it = it.get_r_child();
				} else
					it = it.get_l_child();
			}
			return total;
		}

		value fold(int lo, int hi) const { return prefix(hi) - prefix(lo); }

		template<typename Visit>
		void visit(Visit fn) const {
			for (auto const &[key, v] : tree) fn(key, v);
		}
	};

	template<typename Tag>
	checksum run(std::vector<operation> const &ops, map_workload work) {
		if (work == map_workload::sum) {
			pbds_map<Tag, true> tree;
			return replay_map<map_workload::sum>(tree, ops);
		}
		pbds_map<Tag, false> tree;
		if (work == map_workload::basic) return replay_map<map_workload::basic>(tree, ops);
		return replay_map<map_workload::order>(tree, ops);
	}

	checksum pbds_run(std::vector<operation> const &ops, map_workload work, bool splay) {
		return splay ? run<pb::splay_tree_tag>(ops, work) : run<pb::rb_tree_tag>(ops, work);
	}

	std::string pbds_version() { return " [libstdc++ " + std::to_string(__GLIBCXX__) + "]"; }
}
