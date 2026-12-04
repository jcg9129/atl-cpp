// Euclidean minimum spanning tree: https://en.wikipedia.org/wiki/Euclidean_minimum_spanning_tree
#include <atl/ds/dsu.hpp>
#include <atl/geometry/delaunay.hpp>
#include <atl/geometry/point.hpp>
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

int main() {
	namespace geo = atl::geometry;
	auto const n = atl::io::read<atl::uint32>();
	std::vector<geo::point<atl::int64>> points(n);
	for (auto &p : points) atl::io::read(p.x, p.y);
	std::ranges::sort(points);
	points.erase(std::ranges::unique(points).begin(), points.end());

	struct edge {
		atl::int128 squared_length;
		atl::uint32 u, v;
	};

	std::vector<edge> edges;
	for (auto const &[u, v] : geo::delaunay_edges(points))
		edges.push_back({geo::squared_distance(points[u], points[v]), u, v});
	std::ranges::sort(edges, {}, &edge::squared_length);
	atl::dsu components(points.size());
	long double total = 0;
	for (auto const &e : edges)
		if (components.unite(e.u, e.v)) total += std::sqrt(static_cast<long double>(e.squared_length));
	atl::io::writeln_fixed(total, 10);
}
