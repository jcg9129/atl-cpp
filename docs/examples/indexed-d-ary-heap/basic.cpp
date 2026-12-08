#include <atl/ds/indexed_d_ary_heap.hpp>
#include <iostream>

int main() {
	atl::indexed_d_ary_heap<double> queue(3);
	queue.push(7, 1);
	queue.push(4, 2);
	queue.push(1.5, 1);
	auto [key, id] = queue.pop();
	std::cout << id << ' ' << key << '\n';
	queue.reset(5);
	std::cout << queue.empty() << '\n';
}
