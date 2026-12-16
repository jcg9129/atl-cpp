#include <atl/ds/btree_map.hpp>
#include <iostream>

int main() {
	atl::btree_map<int, long long> values;
	values.insert_or_assign(7, 70);
	values.update(9, [](long long value) { return value + 5; });
	std::cout << values.at(7) << ' ' << values.rank(9) << '\n';
	std::cout << values.kth(1).key << ' ' << values.prev(7)->key << '\n';
	values.for_each(0, 10, [](int key, long long value) { std::cout << key << ':' << value << '\n'; });
}
