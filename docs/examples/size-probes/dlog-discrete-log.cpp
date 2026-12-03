#include <atl/nt/discrete_log.hpp>
#include <iostream>

int main() { std::cout << *atl::discrete_log(3, 13, 17) << '\n'; }
