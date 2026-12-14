/** @file
 * @brief GNU rope common sequence operations; no aggregate, lazy tags or reversal.
 * GNU libstdc++ is distributed under GPLv3 with the GCC Runtime Library Exception.
 */
#include <ext/rope>
#include "ds.hpp"

namespace ds_bench {
	struct rope_sequence {
		__gnu_cxx::rope<value> tree;

		explicit rope_sequence(std::vector<value> const &values) : tree(values.data(), values.size()) {}

		explicit rope_sequence(__gnu_cxx::rope<value> values) : tree(std::move(values)) {}

		std::size_t size() const { return tree.size(); }

		void insert(std::size_t pos, value v) { tree.insert(pos, v); }

		void erase(std::size_t pos) { tree.erase(pos, 1); }

		value at(std::size_t pos) const { return tree[pos]; }

		rope_sequence split(std::size_t pos) {
			auto tail = tree.substr(pos, size() - pos);
			tree = tree.substr(0, pos);
			return rope_sequence(std::move(tail));
		}

		void concat(rope_sequence &&other) {
			tree += other.tree;
			other.tree.clear();
		}

		template<typename Visit>
		void visit(Visit fn) const {
			for (value v : tree) fn(v);
		}
	};

	checksum rope_run(std::vector<value> const &initial, std::vector<operation> const &ops, sequence_workload work) {
		rope_sequence tree(initial);
		if (work == sequence_workload::edit) return replay_sequence<sequence_workload::edit>(tree, ops);
		return replay_sequence<sequence_workload::splice>(tree, ops);
	}

	std::string rope_version() { return " [libstdc++ " + std::to_string(__GLIBCXX__) + "]"; }
}
