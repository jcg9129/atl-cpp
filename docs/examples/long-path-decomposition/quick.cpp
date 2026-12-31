#include <atl/graph/long_path_decomposition.hpp>
#include <array>
#include <iostream>

int main() {
	atl::graph::long_path_decomposition const tree(std::array{-1, 0, 0, 1, 1, 3});
	std::cout << tree.ancestor(5, 0) << ' ' << tree.ancestor(5, 2) << ' ' << tree.ancestor(5, 3) << '\n';
	std::cout << (tree.ancestor(5, 4) == atl::graph::none) << '\n';
	std::cout << tree.depth(5) << ' ' << tree.height(0) << '\n';
}
