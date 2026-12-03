#include <atl/geometry/delaunay.hpp>
#include <array>
#include <iostream>

int main() {
	namespace geo = atl::geometry;
	std::array const p{geo::point{0, 0}, geo::point{4, 0}, geo::point{0, 4}};
	std::cout << geo::delaunay(p).triangles.size() << '\n';
}
