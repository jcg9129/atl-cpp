#include <atl/geometry/convex_polygon_contains_core.hpp>
#include <atl/geometry/convex_polygon_tangents_core.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon_core.hpp>
#include <iostream>
#include <vector>

int main() {
	namespace geo = atl::geometry;
	std::vector<geo::point<int>> const vertices{{0, 0}, {3, 0}, {6, 0}, {6, 6}, {0, 6}};
	auto const poly = geo::normalized_polygon(vertices);
	std::cout << "inside: " << int(geo::contains_convex(poly, {2, 2})) << '\n';
	for (geo::point<int> const q : {geo::point{12, 0}, {0, 3}, {6, 6}, {2, 2}}) {
		auto const result = geo::tangents_from(poly, q);
		std::cout << int(result.where) << ": " << result.first << ' ' << result.last << '\n';
	}
}
