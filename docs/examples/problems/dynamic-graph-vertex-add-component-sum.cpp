// Dynamic Graph Vertex Add Component Sum
#include <atl/ds/rollback_dsu.hpp>
#include <atl/ds/time_divide_and_conquer.hpp>
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/types/alias.hpp>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

struct component_sums {
	atl::rollback_dsu components;
	std::vector<atl::int64> sums;
	std::vector<std::pair<std::size_t, atl::int64>> history;

	auto time() const { return std::pair{components.time(), history.size()}; }

	void rollback(std::pair<std::size_t, std::size_t> token) {
		while (history.size() > token.second) {
			auto const [root, value] = history.back();
			history.pop_back();
			sums[root] = value;
		}
		components.rollback(token.first);
	}

	void add(atl::uint32 u, atl::int64 delta) {
		auto const root = components.find(u);
		history.emplace_back(root, sums[root]);
		sums[root] += delta;
	}

	void unite(atl::uint32 u, atl::uint32 v) {
		auto a = components.find(u), b = components.find(v);
		if (a == b) return;
		if (components.size(a) < components.size(b)) std::swap(a, b);
		history.emplace_back(a, sums[a]);
		components.unite(a, b);
		sums[a] += sums[b];
	}
};

int main() {
	auto const [n, q] = atl::io::read<atl::uint32, atl::uint32>();
	component_sums state{atl::rollback_dsu(n), atl::io::read_n<atl::int64>(n), {}};

	struct item {
		atl::uint32 u, v;
		atl::int64 delta;
	};

	std::vector<item> items;
	std::vector<atl::item_lifetime> lifetimes;
	std::map<std::pair<atl::uint32, atl::uint32>, std::size_t> live;
	std::vector<atl::uint32> queries(q, n);
	for (atl::uint32 t = 0; t < q; ++t) {
		auto const [type, u] = atl::io::read<int, atl::uint32>();
		if (type <= 1) {
			auto const v = atl::io::read<atl::uint32>();
			auto const key = u < v ? std::pair{u, v} : std::pair{v, u};
			if (type == 0) {
				live[key] = items.size();
				items.push_back({u, v, 0});
				lifetimes.push_back({t, q});
			} else {
				auto const it = live.find(key);
				lifetimes[it->second].end = t;
				live.erase(it);
			}
		} else if (type == 2) {
			items.push_back({u, n, atl::io::read<atl::int64>()});
			lifetimes.push_back({t, q});
		} else {
			queries[t] = u;
		}
	}
	atl::time_divide_and_conquer(
		state, q, lifetimes,
		[&](component_sums &s, atl::uint32 i) {
			auto const [u, v, delta] = items[i];
			if (v == n)
				s.add(u, delta);
			else
				s.unite(u, v);
		},
		[&](component_sums &s, atl::uint32 t) {
			atl::io::writeln(s.sums[s.components.find(queries[t])]);
		},
		[&](atl::uint32 t) { return queries[t] != n; });
}
