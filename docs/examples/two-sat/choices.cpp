#include <atl/graph/two_sat.hpp>
#include <array>
#include <cstddef>
#include <iostream>

int main() {
	using atl::graph::two_sat;
	two_sat choices(3);
	std::array const selected{two_sat::literal{0, true}, two_sat::literal{1, true}, two_sat::literal{2, true}};
	choices.at_most_one(selected);
	choices.force(selected[1]);
	auto const answer = choices.solve();
	if (!answer) return 1;
	for (std::size_t i = 0; i < answer->size(); ++i) {
		if (i != 0) std::cout << ' ';
		std::cout << unsigned((*answer)[i]);
	}
	std::cout << '\n';
	choices.force(selected[0]);
	std::cout << (choices.solve() ? "satisfiable" : "unsatisfiable") << '\n';
}
