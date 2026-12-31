#include <atl/geometry/delaunay.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <ranges>
#include <set>
#include <span>
#include <utility>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;
	using triangle_list = std::vector<std::array<geo::vertex_index, 3>>;
	using edge_list = std::vector<std::array<geo::vertex_index, 2>>;

	template<geo::coordinate Coord>
	std::vector<geo::vertex_index> representatives(std::vector<geo::point<Coord>> const &points) {
		std::vector<geo::vertex_index> result;
		for (std::size_t index = 0; index < points.size(); ++index)
			if (std::ranges::find(points, points[index]) == points.begin() + std::ptrdiff_t(index)) result.push_back(geo::vertex_index(index));
		return result;
	}

	template<geo::coordinate Coord>
	gf::mesh_incidence certify_delaunay(std::vector<geo::point<Coord>> const &points, triangle_list const &triangles) {
		auto const boundary = gf::hull_ids(points, true);
		auto const area = gf::area2(gf::hull(points));
		if (gf::sign(area) == 0) {
			REQUIRE(triangles.empty());
			return {};
		}
		auto const unique = representatives(points);
		REQUIRE(triangles.size() == 2 * unique.size() - 2 - boundary.size());
		auto const incidence = gf::mesh(points, triangles, area);
		std::set<geo::vertex_index> used;
		for (auto const &triangle : triangles) {
			for (auto vertex : triangle) {
				used.insert(vertex);
				REQUIRE(std::ranges::find(unique, vertex) != unique.end());
			}
			for (auto vertex : unique) {
				// Direct exact 4x4 determinant; zero permits all cocircular ties.
				if (std::ranges::find(triangle, vertex) != triangle.end()) continue;
				REQUIRE(gf::incircle(std::array{points[triangle[0]], points[triangle[1]], points[triangle[2]], points[vertex]}) <= 0);
			}
		}
		REQUIRE(used.size() == unique.size());
		std::set<gf::mesh_edge> hull_edges;
		for (std::size_t index = 0; index < boundary.size(); ++index) {
			auto const first = boundary[index], second = boundary[(index + 1) % boundary.size()];
			hull_edges.insert(gf::undirected(first, second));
			auto const found = incidence.find(gf::undirected(first, second));
			REQUIRE(found != incidence.end());
			REQUIRE(found->second.size() == 1);
			auto const owner = found->second[0];
			REQUIRE(triangles[owner[0]][owner[1]] == first);
			REQUIRE(triangles[owner[0]][(owner[1] + 1) % 3] == second);
		}
		for (auto const &[edge, owners] : incidence) REQUIRE(owners.size() == (hull_edges.contains(edge) ? 1u : 2u));
		return incidence;
	}

	template<geo::coordinate Coord>
	void verify_delaunay(std::vector<geo::point<Coord>> const &points, geo::delaunay_result const &result) {
		REQUIRE(result.neighbors.size() == result.triangles.size());
		for (auto const &[edge, owners] : certify_delaunay(points, result.triangles)) {
			for (std::size_t index = 0; index < owners.size(); ++index) {
				auto const [triangle, slot] = owners[index];
				auto const expected = owners.size() == 1 ? geo::delaunay_result::no_neighbor : geo::triangle_index(owners[1 - index][0]);
				REQUIRE(result.neighbors[triangle][slot] == expected);
			}
		}
	}

	template<geo::coordinate Coord>
	void verify_edges(std::vector<geo::point<Coord>> const &points, edge_list const &edges) {
		auto unique = representatives(points);
		std::set<gf::mesh_edge> actual;
		for (auto const &edge : edges) {
			REQUIRE(edge[0] != edge[1]);
			for (auto vertex : edge) REQUIRE(std::ranges::find(unique, vertex) != unique.end());
			bool const inserted = actual.insert(gf::undirected(edge[0], edge[1])).second;
			REQUIRE(inserted);
		}
		if (gf::sign(gf::area2(gf::hull(points))) == 0) {
			std::ranges::sort(unique, [&](auto first, auto second) { return points[first] < points[second]; });
			std::set<gf::mesh_edge> expected;
			for (std::size_t index = 1; index < unique.size(); ++index) expected.insert(gf::undirected(unique[index - 1], unique[index]));
			REQUIRE(actual == expected);
			return;
		}
		// Independently recover the bounded triangular faces: a three-cycle
		// is a face exactly when its closed interior contains no other site.
		// This accepts different valid diagonals on cocircular inputs.
		triangle_list faces;
		for (std::size_t one = 0; one < unique.size(); ++one)
			for (std::size_t two = one + 1; two < unique.size(); ++two)
				for (std::size_t three = two + 1; three < unique.size(); ++three) {
					std::array triangle{unique[one], unique[two], unique[three]};
					if (!actual.contains(gf::undirected(triangle[0], triangle[1])) || !actual.contains(gf::undirected(triangle[1], triangle[2])) || !actual.contains(gf::undirected(triangle[2], triangle[0]))) continue;
					int const direction = gf::sign(gf::turn(points[triangle[0]], points[triangle[1]], points[triangle[2]]));
					if (direction == 0) continue;
					if (direction < 0) std::swap(triangle[1], triangle[2]);
					bool empty = true;
					for (auto vertex : unique) {
						if (std::ranges::find(triangle, vertex) != triangle.end()) continue;
						bool inside = true;
						for (std::size_t slot = 0; slot < 3; ++slot)
							inside &= gf::sign(gf::turn(points[triangle[slot]], points[triangle[(slot + 1) % 3]], points[vertex])) >= 0;
						empty &= !inside;
					}
					if (empty) faces.push_back(triangle);
				}
		auto const incidence = certify_delaunay(points, faces);
		std::set<gf::mesh_edge> recovered;
		for (auto const &[edge, owners] : incidence) recovered.insert(edge);
		REQUIRE(actual == recovered);
	}

	bool near(long double actual, long double expected) {
		return std::abs(actual - expected) <= 128 * std::numeric_limits<double>::epsilon() * (1 + std::abs(expected));
	}

	template<geo::coordinate Coord>
	void verify_voronoi(std::vector<geo::point<Coord>> const &points, geo::delaunay_result const &triangulation, geo::voronoi_diagram const &diagram) {
		REQUIRE(diagram.vertices.size() == triangulation.triangles.size());
		for (std::size_t index = 0; index < diagram.vertices.size(); ++index) {
			auto const &triangle = triangulation.triangles[index];
			auto const center = gf::circumcenter(std::array{points[triangle[0]], points[triangle[1]], points[triangle[2]]});
			REQUIRE(near(diagram.vertices[index].x, gf::quotient(center.x, center.denominator)));
			REQUIRE(near(diagram.vertices[index].y, gf::quotient(center.y, center.denominator)));
		}
		auto incidence = gf::mesh(points, triangulation.triangles, gf::area2(gf::hull(points)));
		REQUIRE(diagram.edges.size() == incidence.size());
		for (auto const &edge : diagram.edges) {
			auto const found = incidence.find(gf::undirected(edge.site_a, edge.site_b));
			REQUIRE(found != incidence.end());
			auto const &owners = found->second;
			REQUIRE(edge.is_unbounded == (owners.size() == 1));
			auto const first = diagram.vertices[owners[0][0]];
			if (edge.is_unbounded) {
				REQUIRE(edge.from == first);
				auto const owner = owners[0];
				auto const &triangle = triangulation.triangles[owner[0]];
				auto const delta = gf::lift(points[triangle[(owner[1] + 1) % 3]]) - gf::lift(points[triangle[owner[1]]]);
				REQUIRE(near(edge.direction.x, gf::rounded(delta.y)));
				REQUIRE(near(edge.direction.y, -gf::rounded(delta.x)));
			} else {
				auto const second = diagram.vertices[owners[1][0]];
				REQUIRE(((edge.from == first && edge.to == second) || (edge.from == second && edge.to == first)));
			}
			incidence.erase(found);
		}
		REQUIRE(incidence.empty());
	}

	template<geo::coordinate Coord>
	void verify_euclidean(std::vector<geo::point<Coord>> const &points, edge_list const &edges) {
		auto actual = gf::tree_keys(points, edges, false);
		auto const expected = gf::kruskal_keys(points, false);
		std::ranges::sort(actual, [](auto const &first, auto const &second) { return gf::sign(first - second) < 0; });
		for (std::size_t index = 0; index < actual.size(); ++index) REQUIRE(gf::equal(actual[index], expected[index]));
		// Every repeated position is chained in increasing original-index order.
		std::set<gf::mesh_edge> actual_edges;
		for (auto const &edge : edges) actual_edges.insert(gf::undirected(edge[0], edge[1]));
		for (std::size_t index = 0; index < points.size(); ++index)
			for (std::size_t next = index + 1; next < points.size(); ++next)
				if (points[index] == points[next]) {
					REQUIRE(actual_edges.contains(gf::undirected(geo::vertex_index(index), geo::vertex_index(next))));
					break;
				}
	}

	template<geo::coordinate Coord>
	gf::dyadic closest_key(std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second) {
		auto best = gf::metric_key(first[0], second[0], false);
		for (auto one : first)
			for (auto two : second) {
				auto const key = gf::metric_key(one, two, false);
				if (gf::sign(key - best) < 0) best = key;
			}
		return best;
	}

	template<geo::coordinate Coord>
	void verify_closest(std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second, std::array<geo::vertex_index, 2> const &indices) {
		REQUIRE(indices[0] < first.size());
		REQUIRE(indices[1] < second.size());
		REQUIRE(gf::equal(gf::metric_key(first[indices[0]], second[indices[1]], false), closest_key(first, second)));
	}

	template<geo::coordinate Coord>
	void verify_closest_points(std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second, std::array<geo::point<Coord>, 2> const &pair) {
		REQUIRE(std::ranges::find(first, pair[0]) != first.end());
		REQUIRE(std::ranges::find(second, pair[1]) != second.end());
		REQUIRE(gf::equal(gf::metric_key(pair[0], pair[1], false), closest_key(first, second)));
	}

	// Exhaustive construction model for small, well-conditioned integer grids.
	// No Delaunay/Voronoi data is used: enumerate ALL triple circumcenters and
	// ALL pair bisectors intersected with hull edges, then scan every site's
	// distance. Long double is sufficient here; only constructed outputs get
	// a tolerance. Exact topology is checked separately above.
	template<geo::coordinate Coord>
	void verify_empty_circle(std::vector<geo::point<Coord>> const &points, geo::circle<double> const &circle) {
		auto const hull = gf::hull(points);
		REQUIRE(!hull.empty());
		auto const x = [](auto vertex) { return static_cast<long double>(vertex.x); };
		auto const y = [](auto vertex) { return static_cast<long double>(vertex.y); };
		auto const inside = [&](long double qx, long double qy) {
			if (hull.size() == 1) return std::hypot(qx - x(hull[0]), qy - y(hull[0])) <= 1e-8L;
			if (hull.size() == 2) {
				auto const dx = x(hull[1]) - x(hull[0]), dy = y(hull[1]) - y(hull[0]);
				return std::abs(dx * (qy - y(hull[0])) - dy * (qx - x(hull[0]))) <= 1e-8L
					&& (qx - x(hull[0])) * (qx - x(hull[1])) + (qy - y(hull[0])) * (qy - y(hull[1])) <= 1e-8L;
			}
			for (std::size_t index = 0; index < hull.size(); ++index) {
				auto const first = hull[index], second = hull[(index + 1) % hull.size()];
				if ((x(second) - x(first)) * (qy - y(first)) - (y(second) - y(first)) * (qx - x(first)) < -1e-8L) return false;
			}
			return true;
		};
		auto const nearest = [&](long double qx, long double qy) {
			long double best = (std::numeric_limits<long double>::max)();
			for (auto site : points) best = (std::min)(best, std::hypot(qx - x(site), qy - y(site)));
			return best;
		};
		long double optimum = 0;
		auto const consider = [&](long double qx, long double qy) {
			if (inside(qx, qy)) optimum = (std::max)(optimum, nearest(qx, qy));
		};
		for (auto site : hull) consider(x(site), y(site));
		if (hull.size() == 2) {
			auto sorted = points;
			std::ranges::sort(sorted);
			for (std::size_t index = 1; index < sorted.size(); ++index)
				consider((x(sorted[index - 1]) + x(sorted[index])) / 2, (y(sorted[index - 1]) + y(sorted[index])) / 2);
		} else {
			for (std::size_t one = 0; one < points.size(); ++one)
				for (std::size_t two = one + 1; two < points.size(); ++two) {
					auto const dx = x(points[two]) - x(points[one]), dy = y(points[two]) - y(points[one]);
					auto const rhs = dx * (x(points[two]) + x(points[one])) + dy * (y(points[two]) + y(points[one]));
					for (std::size_t edge = 0; edge < hull.size(); ++edge) {
						auto const first = hull[edge], last = hull[(edge + 1) % hull.size()];
						auto const ex = x(last) - x(first), ey = y(last) - y(first), denominator = 2 * (dx * ex + dy * ey);
						if (denominator == 0) continue;
						auto const parameter = (rhs - 2 * (dx * x(first) + dy * y(first))) / denominator;
						if (parameter >= 0 && parameter <= 1) consider(x(first) + parameter * ex, y(first) + parameter * ey);
					}
					for (std::size_t three = two + 1; three < points.size(); ++three) {
						if (gf::sign(gf::turn(points[one], points[two], points[three])) == 0) continue;
						auto const center = gf::circumcenter(std::array{points[one], points[two], points[three]});
						consider(gf::quotient(center.x, center.denominator), gf::quotient(center.y, center.denominator));
					}
				}
		}
		REQUIRE(std::isfinite(circle.center.x));
		REQUIRE(std::isfinite(circle.center.y));
		REQUIRE(std::isfinite(circle.radius));
		REQUIRE(circle.radius >= 0);
		REQUIRE(inside(circle.center.x, circle.center.y));
		REQUIRE(std::abs(static_cast<long double>(circle.radius) - nearest(circle.center.x, circle.center.y)) <= 1e-8L);
		REQUIRE(std::abs(static_cast<long double>(circle.radius) - optimum) <= 1e-8L);
	}
}

TEMPLATE_TEST_CASE("Delaunay fuzz: exact empty circles, hull tiling, original indices and adjacency", "[geometry][fuzz][delaunay]", short, int, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, std::uint64_t step) {
		auto const points = gf::cloud<TestType>(random, step, 8, true, 61);
		verify_delaunay(points, geo::delaunay(points));
		verify_edges(points, geo::delaunay_edges(points));
	},
							 1000);
}

TEMPLATE_TEST_CASE("Delaunay fuzz: derived queries against independent all-pairs models", "[geometry][fuzz][delaunay]", int, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, std::uint64_t step) {
		// Small integer grids make floating squared-length keys exact as well.
		auto const grid = gf::cloud<int>(random, step, 6, false);
		std::vector<geo::point<TestType>> points;
		for (auto site : grid) points.push_back({static_cast<TestType>(site.x), static_cast<TestType>(site.y)});
		if (points.empty()) points.push_back({});
		auto const triangulation = geo::delaunay(points);
		verify_voronoi(points, triangulation, geo::voronoi_from_delaunay(points, triangulation));
		verify_euclidean(points, geo::euclidean_mst(points));
		verify_empty_circle(points, geo::largest_empty_circle(points));
		auto second = points;
		if (step % 2 == 0)
			for (auto &site : second) {
				site.x += TestType(17);
				site.y -= TestType(9);
			}
		else
			std::ranges::reverse(second); // Includes cross-set duplicates.
		verify_closest(points, second, geo::closest_pair_between_indices(points, second));
		verify_closest_points(points, second, geo::closest_pair_between(points, second));
	},
							 1000);
}

TEMPLATE_TEST_CASE("Delaunay fuzz: coordinate boundaries and accepted range forms", "[geometry][fuzz][delaunay]", short, int, long long, float, double) {
	using vertex = geo::point<TestType>;
	TestType high, low;
	if constexpr (std::signed_integral<TestType>) {
		if constexpr (sizeof(TestType) == 8) {
			high = TestType((std::uint64_t(1) << 61) - 1);
			low = TestType(-high);
		} else {
			high = (std::numeric_limits<TestType>::max)();
			low = (std::numeric_limits<TestType>::min)();
		}
	} else {
		high = TestType(1024);
		low = TestType(-1024);
	}
	std::array<vertex, 7> const array{{{low, low}, {high, low}, {high, high}, {low, high}, {0, 0}, {low, low}, {0, 0}}};
	std::vector<vertex> const points(array.begin(), array.end());
	std::deque<vertex> const deque(points.begin(), points.end());
	verify_delaunay(points, geo::delaunay(array));
	verify_delaunay(points, geo::delaunay(deque));
	verify_delaunay(points, geo::delaunay(std::vector(points)));
	verify_edges(points, geo::delaunay_edges(std::span(points)));
	auto values = points | std::views::transform([](auto value) { return value; });
	verify_delaunay(points, geo::delaunay(values));
	auto non_common = std::ranges::subrange(std::counted_iterator(points.begin(), std::ptrdiff_t(points.size())), std::default_sentinel);
	verify_delaunay(points, geo::delaunay(non_common));
	if constexpr (std::signed_integral<TestType>) verify_euclidean(points, geo::euclidean_mst(non_common));
}

TEST_CASE("Delaunay fuzz: larger grid, circle and collinear cases, then smaller reused storage", "[geometry][fuzz][delaunay]") {
	std::vector<geo::point<int>> points;
	for (int index = 0; index < 48; ++index) points.push_back({index % 8, index / 8});
	auto result = geo::delaunay(points);
	verify_delaunay(points, result);
	auto diagram = geo::voronoi_from_delaunay(points, result);
	verify_voronoi(points, result, diagram);
	auto edges = geo::delaunay_edges(points);
	verify_edges(points, edges);
	// Every integer lattice position on this circle is exactly cocircular.
	points.clear();
	for (int horizontal = -25; horizontal <= 25; ++horizontal)
		for (int vertical = -25; vertical <= 25; ++vertical)
			if (horizontal * horizontal + vertical * vertical == 625) points.push_back({horizontal, vertical});
	result = geo::delaunay(points);
	verify_delaunay(points, result);
	verify_edges(points, geo::delaunay_edges(points));
	points.clear();
	for (int index = 80; index >= 0; --index) points.push_back({index / 2, index / 2});
	result = geo::delaunay(points);
	verify_delaunay(points, result);
	verify_edges(points, geo::delaunay_edges(points));
	for (std::size_t count : {2u, 1u, 0u}) {
		points.erase(points.begin() + std::ptrdiff_t(count), points.end());
		result = geo::delaunay(points);
		edges = geo::delaunay_edges(points);
		verify_delaunay(points, result);
		verify_edges(points, edges);
		diagram = geo::voronoi_from_delaunay(points, result);
		verify_voronoi(points, result, diagram);
	}
}

TEMPLATE_TEST_CASE("Delaunay fuzz: floating expansion envelope and ulp perturbations", "[geometry][fuzz][delaunay]", float, double) {
	for (int exponent : {-100, 98}) {
		TestType const scale = std::ldexp(TestType(1), exponent);
		std::vector<geo::point<TestType>> points{{0, 0}, {4 * scale, 0}, {4 * scale, 4 * scale}, {0, 4 * scale}, {scale, scale}};
		points[2].x = std::nextafter(points[2].x, TestType(0));
		verify_delaunay(points, geo::delaunay(points));
		verify_edges(points, geo::delaunay_edges(points));
	}
}

TEST_CASE("Delaunay fuzz: derived entries accept spans, value views and non-common ranges", "[geometry][fuzz][delaunay]") {
	std::vector<geo::point<int>> const points{{0, 0}, {6, 0}, {6, 6}, {0, 6}, {2, 1}};
	std::vector<geo::point<int>> const second{{8, 2}, {7, 7}};
	auto values = points | std::views::transform([](auto value) { return value; });
	auto non_common = std::ranges::subrange(std::counted_iterator(points.begin(), std::ptrdiff_t(points.size())), std::default_sentinel);
	auto const triangulation = geo::delaunay(values);
	verify_voronoi(points, triangulation, geo::voronoi_from_delaunay(non_common, triangulation));
	verify_euclidean(points, geo::euclidean_mst(values));
	verify_closest(points, second, geo::closest_pair_between_indices(non_common, std::span(second)));
	verify_closest_points(points, second, geo::closest_pair_between(std::span(points), second | std::views::transform([](auto value) { return value; })));
	verify_empty_circle(points, geo::largest_empty_circle(non_common));
}

TEST_CASE("Delaunay fuzz: allocation sweeps for every allocating public entry", "[geometry][fuzz][delaunay][allocation]") {
	std::vector<geo::point<int>> const points{{0, 0}, {6, 0}, {6, 6}, {0, 6}, {2, 1}, {0, 0}};
	std::vector<geo::point<int>> const second{{8, 2}, {7, 7}, {10, -1}};
	auto const original = points, original_second = second;
	auto const triangulation = geo::delaunay(points);
	gf::allocation_result([&] { return geo::delaunay(points); }, [&](auto const &result) { verify_delaunay(points, result); });
	gf::allocation_result([&] { return geo::delaunay_edges(points); }, [&](auto const &result) { verify_edges(points, result); });
	gf::allocation_result([&] { return geo::voronoi_from_delaunay(points, triangulation); }, [&](auto const &result) { verify_voronoi(points, triangulation, result); });
	gf::allocation_result([&] { return geo::euclidean_mst(points); }, [&](auto const &result) { verify_euclidean(points, result); });
	gf::allocation_result([&] { return geo::closest_pair_between_indices(points, second); }, [&](auto const &result) { verify_closest(points, second, result); });
	gf::allocation_result([&] { return geo::closest_pair_between(points, second); }, [&](auto const &result) { verify_closest_points(points, second, result); });
	gf::allocation_result([&] { return geo::largest_empty_circle(points); }, [&](auto const &result) { verify_empty_circle(points, result); });
	// Shared positions take a separate allocation path in both closest APIs.
	gf::allocation_result([&] { return geo::closest_pair_between_indices(points, points); }, [&](auto const &result) { verify_closest(points, points, result); });
	gf::allocation_result([&] { return geo::closest_pair_between(points, points); }, [&](auto const &result) { verify_closest_points(points, points, result); });
	std::vector<geo::point<int>> const triangle{{0, 0}, {4, 0}, {0, 4}};
	atl_test::fuzz::allocation_sweep([&] { return geo::delaunay(triangle); },
									 [&](auto &state) { auto local = geo::delaunay(points); state = std::move(local); },
									 [&](auto &state, bool failed) {
										 verify_delaunay(failed ? triangle : points, state);
										 auto local = geo::delaunay(points);
										 state = std::move(local);
										 verify_delaunay(points, state);
									 });
	REQUIRE(points == original);
	REQUIRE(second == original_second);
	verify_delaunay(points, triangulation);
}
