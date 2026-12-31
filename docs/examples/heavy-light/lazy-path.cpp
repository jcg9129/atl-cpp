#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/graph/lca.hpp>
#include <array>
#include <iostream>
#include <vector>

struct aggregate {
	long long sum, width;
};

int main() {
	using atl::graph::vertex_id;
	atl::graph::lca const tree(std::array<vertex_id, 6>{atl::graph::none, 0, 0, 1, 1, 2});
	std::vector<aggregate> ordered(tree.size());
	for (vertex_id v = 0; v < tree.size(); ++v) ordered[tree.entry_time(v)] = {v + 1, 1};
	atl::lazy_segment_tree sums(
		ordered, aggregate{0, 0}, 0LL,
		[](aggregate a, aggregate b) { return aggregate{a.sum + b.sum, a.width + b.width}; },
		[](long long added, aggregate a) { return aggregate{a.sum + added * a.width, a.width}; },
		[](long long newer, long long older) { return newer + older; });
	tree.path(3, 5, [&](atl::uint32 l, atl::uint32 r, bool) { sums.apply(l, r, 10); });
	long long answer = 0;
	tree.path(4, 5, [&](atl::uint32 l, atl::uint32 r, bool) { answer += sums.fold(l, r).sum; });
	std::cout << answer << '\n';
	std::cout << sums.fold(tree.entry_time(1), tree.exit_time(1)).sum << '\n';
}
