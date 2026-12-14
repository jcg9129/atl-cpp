/** @file
 * @brief Abseil btree_map common insert/erase/find operations; Apache-2.0.
 */
#include <absl/base/config.h>
#include <absl/container/btree_map.h>
#include "ds.hpp"

namespace ds_bench {
	struct absl_map {
		absl::btree_map<int, value> tree;

		void assign(int key, value v) { tree.insert_or_assign(key, v); }

		bool erase(int key) { return tree.erase(key) != 0; }

		value find(int key) const {
			auto it = tree.find(key);
			return it == tree.end() ? 0 : it->second;
		}

		template<typename Visit>
		void visit(Visit fn) const {
			for (auto const &[key, v] : tree) fn(key, v);
		}
	};

	checksum absl_run(std::vector<operation> const &ops) {
		absl_map tree;
		return replay_map<map_workload::basic>(tree, ops);
	}

	std::string absl_version() {
#ifdef ABSL_LTS_RELEASE_VERSION
		return " [Abseil " + std::to_string(ABSL_LTS_RELEASE_VERSION) + "." + std::to_string(ABSL_LTS_RELEASE_PATCH_LEVEL) + "]";
#else
		return " [Abseil non-LTS]";
#endif
	}
}
