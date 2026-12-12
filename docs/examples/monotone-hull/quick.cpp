#include <atl/geometry/monotone_hull_core.hpp>
#include <initializer_list>
#include <iostream>

int main() {
	atl::geometry::monotone_hull<int> hull;
	for (atl::geometry::point<int> const p : {atl::geometry::point{0, 2}, {0, 0}, {1, 1}, {2, 2}, {2, 0}}) hull.push(p);
	for (auto const p : hull.polygon()) std::cout << p.x << ' ' << p.y << '\n';
	auto const i = hull.extreme({1, 0});
	std::cout << "right support id: " << hull.polygon_ids()[i] << '\n';
	std::cout << "inside: " << int(hull.contains({1, 1})) << '\n';
	auto const t = hull.tangents({3, 0});
	std::cout << "tangent ids: " << hull.polygon_ids()[t.first] << ' ' << hull.polygon_ids()[t.last] << '\n';
}
