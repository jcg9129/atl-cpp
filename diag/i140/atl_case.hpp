#pragma once

#include <map>
#include "support.hpp"
#if defined(I140_SPLAY) && I140_SPLAY
#include <atl/ds/splay_map.hpp>
#else
#include <atl/ds/btree_map.hpp>
#endif

namespace i140 {
#if defined(I140_SPLAY) && I140_SPLAY
	using map_type = atl::splay_map<std::string, std::string>;
	inline constexpr auto map_name = "atl::splay_map";
#else
	using map_type = atl::btree_map<std::string, std::string>;
	inline constexpr auto map_name = "atl::btree_map";
#endif
	using model_type = std::map<std::string, std::string, std::less<>>;

	inline model_type model() {
		model_type old;
		for (unsigned index = 0; index < 4; ++index) old.emplace(value(index), value(100 + index));
		return old;
	}

	// Populate from a separately created model, just like populate(count).
	inline map_type populate() {
		map_type result;
		for (auto const &[key, payload] : model()) require(result.insert(key, payload), "populate");
		return result;
	}

	inline void check(map_type &values, model_type const &expected) {
		require(values.size() == expected.size(), "map size");
		auto it = expected.begin();
		values.for_each([&](std::string const &key, std::string const &payload) {
			require(it != expected.end(), "unexpected map entry");
			require(key == it->first && payload == it->second, "map contents/order");
			++it;
		});
		require(it == expected.end(), "missing map entry");
	}

	// Match the sweep's check callback, retry, clear, and reuse sequence.
	inline void verify(map_type &values, model_type const &old, std::string const &key,
					   std::string const &payload, std::string const &inserted, bool failed) {
		auto expected = old;
		if (!failed) expected.emplace(key, inserted);
		check(values, expected);
		std::puts("contents verified");
		if (failed) {
			values.insert_or_assign(key, payload);
			expected.insert_or_assign(key, payload);
			check(values, expected);
			std::puts("retry on original object verified");
		}
		values.clear();
		require(values.insert(key, payload), "insert after clear");
		check(values, model_type{{key, payload}});
		std::puts("clear/reuse verified; destroying map");
	}
}
