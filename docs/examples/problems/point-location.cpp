// Planar subdivision point location: https://en.wikipedia.org/wiki/Point_location
// Input: s q (1<=s,q<=200000); s lines x1 y1 x2 y2 left right; q lines x y; |coordinates|<=1e9.
// Nonzero segments meet only at shared endpoints; consistent region IDs: exterior 0; output region ID, or -1 on any segment.
#include <atl/geometry/arrangement_core.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/point_location_integral.hpp>
#include <atl/geometry/segment_core.hpp>
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/types/alias.hpp>
#include <utility>
#include <vector>

int main() {
	namespace geo = atl::geometry;
	auto const [s, q] = atl::io::read<atl::uint32, atl::uint32>();
	std::vector<geo::segment<atl::int64>> segments(s);
	std::vector<std::pair<int, int>> sides(s);
	for (atl::uint32 i = 0; i < s; ++i) {
		auto &[a, b] = segments[i];
		atl::io::read(a.x, a.y, b.x, b.y, sides[i].first, sides[i].second);
		if (b < a) std::swap(sides[i].first, sides[i].second);
	}
	std::vector<geo::point<atl::int64>> queries(q);
	for (auto &p : queries) atl::io::read(p.x, p.y);
	auto const arr = geo::arrangement_of(segments);
	std::vector<int> regions(arr.faces.size());
	for (atl::uint32 e = 0; e < arr.edge_count(); ++e) {
		auto const [left, right] = sides[arr.supporting[e].front()];
		regions[arr.face[2 * e]] = left;
		regions[arr.face[2 * e + 1]] = right;
	}
	for (auto const location : geo::locations_of(arr, segments, queries))
		atl::io::writeln(location.kind == geo::location_kind::face ? regions[location.index] : -1);
}
