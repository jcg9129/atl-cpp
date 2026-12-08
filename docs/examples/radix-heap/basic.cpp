#include <atl/ds/radix_heap.hpp>
#include <iostream>
#include <string>

int main() {
	atl::radix_heap<int, std::string> queue;
	queue.push(-3, "first");
	queue.push(8, "last");
	auto [key, value] = queue.pop();
	std::cout << key << ' ' << value << '\n';
	queue.push(0, "next");
	std::cout << queue.top().first << '\n';
}
