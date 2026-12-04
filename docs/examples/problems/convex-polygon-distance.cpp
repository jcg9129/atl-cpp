// Convex polygon distance: https://en.wikipedia.org/wiki/Distance_between_sets
#include <atl/geometry/calipers_core.hpp>
#include <atl/geometry/point.hpp>
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/types/alias.hpp>
#include <vector>

int main() {
	namespace geo = atl::geometry;
	auto const read_polygon = [] {
		auto const n = atl::io::read<atl::uint32>();
		std::vector<geo::point<atl::int64>> polygon(n);
		for (auto &p : polygon) atl::io::read(p.x, p.y);
		return polygon;
	};
	auto const a = read_polygon();
	auto const b = read_polygon();
	atl::io::writeln_fixed(geo::distance_between_convex_hulls(a, b), 10);
}
