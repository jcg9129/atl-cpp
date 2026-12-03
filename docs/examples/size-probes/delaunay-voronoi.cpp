#include <atl/geometry/delaunay.hpp>
#include <array>
#include <iostream>

int main() {
	namespace geo = atl::geometry;
	std::array const p{geo::point{0, 0}, geo::point{4, 0}, geo::point{0, 4}};
	auto const t = geo::delaunay(p);
	std::cout << geo::voronoi_from_delaunay(p, t).edges.size() << '\n';
}
