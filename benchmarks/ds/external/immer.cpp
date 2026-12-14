/** @file
 * @brief immer vector/flex_vector retained versions; Boost Software License 1.0.
 */
// immer's default memory policy, free lists included: they hold at most
// immer::default_free_list_size nodes per size, so the census barely moves.
#include <immer/flex_vector.hpp>
#include <immer/vector.hpp>
#include "ds.hpp"
#include "persistent_workloads.hpp"

namespace ds_bench {
	template<typename Container>
	struct immer_indexed {
		Container tree;

		explicit immer_indexed(std::vector<value> const &initial) : tree(initial.begin(), initial.end()) {}

		explicit immer_indexed(Container data) : tree(std::move(data)) {}

		std::size_t size() const { return tree.size(); }

		value at(std::size_t pos) const { return tree.at(pos); }

		immer_indexed push_back(value v) const { return immer_indexed(tree.push_back(v)); }

		immer_indexed set(std::size_t pos, value v) const { return immer_indexed(tree.set(pos, v)); }
	};

	struct immer_sequence : immer_indexed<immer::flex_vector<value>> {
		using immer_indexed::immer_indexed;

		immer_sequence insert(std::size_t pos, value v) const { return immer_sequence(tree.insert(pos, v)); }

		immer_sequence erase(std::size_t pos) const { return immer_sequence(tree.erase(pos)); }

		std::pair<immer_sequence, immer_sequence> split(std::size_t pos) const {
			return {immer_sequence(tree.take(pos)), immer_sequence(tree.drop(pos))};
		}

		immer_sequence concat(immer_sequence const &other) const { return immer_sequence(tree + other.tree); }
	};

	checksum immer_indexed_run(std::vector<value> const &initial, std::vector<operation> const &ops, indexed_workload work, bool exhaustive) {
		using tree = immer_indexed<immer::vector<value>>;
		if (work == indexed_workload::push) return replay_indexed<indexed_workload::push, tree>(initial, ops, exhaustive);
		return replay_indexed<indexed_workload::set, tree>(initial, ops, exhaustive);
	}

	checksum immer_sequence_run(std::vector<value> const &initial, std::vector<operation> const &ops, bool exhaustive) {
		return replay_persistent_sequence<immer_sequence>(initial, ops, exhaustive);
	}

	// immer 0.8.1 provides no public version macros or version header.
	std::string immer_version() { return " [immer 0.8.1]"; }
}
