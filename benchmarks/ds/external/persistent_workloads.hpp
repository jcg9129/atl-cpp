/** @file
 * @brief Shared persistent scripts: identical retained versions and old-version reads.
 */
#pragma once
#include <string>
#include "workloads.hpp"

namespace ds_bench {
	enum class indexed_workload { push,
								  set };

	inline std::vector<operation> make_persistent_operations(std::size_t count, std::uint32_t seed) {
		std::mt19937 rng(seed);
		std::vector<operation> ops(count);
		for (auto &o : ops) o = {std::uint32_t(rng() % 4), std::uint32_t(rng()), std::uint32_t(rng()), value(rng() % 1000)};
		return ops;
	}

	// Keep every produced handle until replay ends. Small oracle checks hash every
	// element of every version; large runs sample old versions and scan the last.
	template<typename Tree>
	void hash_versions(checksum &acc, std::vector<Tree> const &versions, bool exhaustive) {
		for (auto const &tree : versions) {
			hash_value(acc, value(tree.size()));
			if (exhaustive) {
				for (std::size_t i = 0; i < tree.size(); ++i) hash_value(acc, tree.at(i));
			} else if (tree.size() != 0) {
				hash_value(acc, tree.at(0));
				hash_value(acc, tree.at(tree.size() / 2));
				hash_value(acc, tree.at(tree.size() - 1));
			}
		}
		for (std::size_t i = 0; i < versions.back().size(); ++i) hash_value(acc, versions.back().at(i));
	}

	template<indexed_workload Work, typename Tree>
	checksum replay_indexed(std::vector<value> const &initial, std::vector<operation> const &ops, bool exhaustive = false) {
		std::vector<Tree> versions;
		versions.reserve(ops.size() + 1);
		versions.emplace_back(initial);
		checksum acc = 0;
		for (auto const &o : ops) {
			// Push grows the latest version; point updates fork arbitrary old ones.
			auto const &source = Work == indexed_workload::push ? versions.back() : versions[o.y % versions.size()];
			if constexpr (Work == indexed_workload::push)
				versions.push_back(source.push_back(o.v));
			else if (source.size() != 0)
				versions.push_back(source.set(o.x % source.size(), o.v));
			auto const &old = versions[o.y % versions.size()];
			if (old.size() != 0) hash_value(acc, old.at(o.x % old.size()));
		}
		hash_versions(acc, versions, exhaustive);
		return acc;
	}

	template<typename Tree>
	checksum replay_persistent_sequence(std::vector<value> const &initial, std::vector<operation> const &ops, bool exhaustive = false) {
		std::vector<Tree> versions;
		versions.reserve(3 * ops.size() + 1);
		versions.emplace_back(initial);
		checksum acc = 0;
		for (auto const &o : ops) {
			// Copy the handle: vector growth must never invalidate a source.
			auto const source = versions.back();
			if (o.kind == 0)
				versions.push_back(source.insert(o.x % (source.size() + 1), o.v));
			else if (o.kind == 1 && source.size() != 0)
				versions.push_back(source.erase(o.x % source.size()));
			else if (o.kind == 2) {
				auto halves = source.split(o.x % (source.size() + 1));
				versions.push_back(halves.first);
				versions.push_back(halves.second);
				versions.push_back(halves.second.concat(halves.first));
			}
			auto const &old = versions[o.y % versions.size()];
			if (old.size() != 0) hash_value(acc, old.at(o.x % old.size()));
		}
		hash_versions(acc, versions, exhaustive);
		return acc;
	}

	checksum immer_indexed_run(std::vector<value> const &, std::vector<operation> const &, indexed_workload, bool exhaustive = false);
	checksum immer_sequence_run(std::vector<value> const &, std::vector<operation> const &, bool exhaustive = false);
	std::string immer_version();
}
