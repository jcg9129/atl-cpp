#include <atl/ds/segment_tree.hpp>
#include <atl/graph/lca.hpp>
#include <array>
#include <iostream>
#include <string>
#include <vector>

struct directions {
	std::string forward, backward;
};

int main() {
	using atl::graph::vertex_id;
	atl::graph::lca const tree(std::array<vertex_id, 6>{atl::graph::none, 0, 0, 1, 1, 2});
	std::vector<directions> ordered(tree.size());
	for (vertex_id v = 0; v < tree.size(); ++v) {
		std::string const letter(1, char('A' + v));
		ordered[tree.entry_time(v)] = {letter, letter};
	}
	atl::segment_tree strings(ordered, directions{}, [](directions const &a, directions const &b) {
		return directions{a.forward + b.forward, b.backward + a.backward};
	});
	for (auto const &[u, v] : std::array<std::array<vertex_id, 2>, 2>{{{3, 5}, {5, 3}}}) {
		std::string answer;
		tree.path(u, v, [&](atl::uint32 l, atl::uint32 r, bool reversed) {
			auto const part = strings.fold(l, r);
			answer += reversed ? part.backward : part.forward;
		});
		std::cout << answer << '\n';
	}
}
