/** @file
 * @brief Identical common-operation streams for atl and external adapters.
 */
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace ds_bench {
	using value = long long;
	using checksum = std::uint64_t;
	enum class map_workload { basic,
							  order,
							  sum };
	enum class sequence_workload { edit,
								   splice };

	struct operation {
		std::uint32_t kind, x, y;
		value v;
	};

	inline std::vector<operation> make_operations(std::size_t count, std::uint32_t seed) {
		std::mt19937 rng(seed);
		std::vector<operation> result(count);
		for (auto &o : result) o = {std::uint32_t(rng() % 4), std::uint32_t(rng() % 100'000), std::uint32_t(rng() % 100'000), value(rng() % 1000)};
		return result;
	}

	// Construction, mutations, queries, final ordered hash and destruction are timed.
	// The final hash checks both keys/positions and values, including unqueried writes.
	inline void hash_value(checksum &acc, value v) { acc = acc * 1'000'003 + checksum(v); }

	template<map_workload Work, typename Tree>
	checksum replay_map(Tree &tree, std::vector<operation> const &ops) {
		checksum acc = 0;
		for (auto const &o : ops) {
			int const key = int(o.x);
			if (o.kind == 0)
				tree.assign(key, o.v);
			else if (o.kind == 1)
				acc += checksum(tree.erase(key));
			else if constexpr (Work == map_workload::basic)
				acc += checksum(tree.find(key));
			else if constexpr (Work == map_workload::order) {
				if (o.kind == 2)
					acc += tree.rank(key);
				else if (tree.size() != 0)
					acc += checksum(tree.select(o.y % tree.size()));
			} else
				acc += checksum(tree.fold((std::min)(key, int(o.y)), (std::max)(key, int(o.y))));
		}
		tree.visit([&](int key, value v) { hash_value(acc, key); hash_value(acc, v); });
		return acc;
	}

	template<sequence_workload Work, typename Sequence>
	checksum replay_sequence(Sequence &tree, std::vector<operation> const &ops) {
		checksum acc = 0;
		for (auto const &o : ops) {
			auto const size = tree.size();
			if constexpr (Work == sequence_workload::edit) {
				if (o.kind == 0)
					tree.insert(o.x % (size + 1), o.v);
				else if (size != 0) {
					auto const pos = o.x % size;
					if (o.kind == 1)
						tree.erase(pos);
					else
						acc += checksum(tree.at(pos));
				}
			} else {
				// Rotate via a destructive split and concat; rope uses two substrings.
				auto tail = tree.split(o.x % (size + 1));
				tail.concat(std::move(tree));
				tree = std::move(tail);
				if (size != 0) acc += checksum(tree.at(o.y % size));
			}
		}
		tree.visit([&](value v) { hash_value(acc, v); });
		return acc;
	}
}
