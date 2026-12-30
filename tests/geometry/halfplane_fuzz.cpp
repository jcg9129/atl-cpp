#include <atl/geometry/halfplane.hpp>
#include <atl/geometry/halfplane_intersection.hpp>
#include <deque>
#include <span>
#include "../geometry_fuzz_support.hpp"

namespace gf = atl_test::geometry_fuzz;
namespace geo = atl::geometry;

namespace {
	template<typename Constraint>
	gf::dyadic halfplane_residual_model(Constraint const &constraint, gf::rational_point const &query) {
		return gf::number(constraint.r) * query.denominator - gf::number(constraint.p) * query.x - gf::number(constraint.q) * query.y;
	}

	template<typename Constraint>
	gf::rational_point halfplane_crossing_model(Constraint const &first, Constraint const &second) {
		return gf::positive_denominator({gf::number(first.r) * gf::number(second.q) - gf::number(second.r) * gf::number(first.q),
										 gf::number(first.p) * gf::number(second.r) - gf::number(second.p) * gf::number(first.r),
										 gf::number(first.p) * gf::number(second.q) - gf::number(second.p) * gf::number(first.q)});
	}

	struct model_region {
		geo::region_kind kind;
		std::vector<gf::rational_point> vertices;
	};

	template<typename Constraint>
	model_region model(std::vector<Constraint> const &input) {
		std::vector<gf::rational_point> candidates{{gf::number(0), gf::number(0), gf::number(1)}}, corners;
		for (std::size_t first = 0; first < input.size(); ++first) {
			auto const &constraint = input[first];
			// Parallel-only feasible sets need a witness even without corners:
			// the origin or a perpendicular foot on a carrying line suffices.
			auto const normal = gf::exact_point{gf::number(constraint.p), gf::number(constraint.q)};
			candidates.push_back({normal.x * gf::number(constraint.r), normal.y * gf::number(constraint.r), gf::norm(normal)});
			for (std::size_t second = first + 1; second < input.size(); ++second) {
				auto value = halfplane_crossing_model(constraint, input[second]);
				if (gf::sign(value.denominator) != 0) {
					corners.push_back(value);
					candidates.push_back(std::move(value));
				}
			}
		}
		std::erase_if(candidates, [&](auto const &value) { return std::ranges::any_of(input, [&](auto const &constraint) { return gf::sign(halfplane_residual_model(constraint, value)) < 0; }); });
		if (candidates.empty()) return {geo::region_kind::empty, {}};
		// A nontrivial planar recession cone contains a direction along one
		// input line (or all directions for empty input). Test both tangents.
		bool unbounded = input.empty();
		for (auto const &constraint : input)
			for (int const direction : {-1, 1}) {
				auto const tangent = gf::exact_point{-gf::number(constraint.q) * gf::number(direction), gf::number(constraint.p) * gf::number(direction)};
				unbounded |= std::ranges::all_of(input, [&](auto const &other) { return gf::sign(gf::inner(tangent, {gf::number(other.p), gf::number(other.q)})) <= 0; });
			}
		if (unbounded) {
			std::erase_if(corners, [&](auto const &value) { return std::ranges::any_of(input, [&](auto const &constraint) { return gf::sign(halfplane_residual_model(constraint, value)) < 0; }); });
			gf::unique_points(corners);
			return {geo::region_kind::unbounded, std::move(corners)};
		}
		auto vertices = gf::rational_hull(std::move(candidates));
		auto const kind = vertices.size() == 1 ? geo::region_kind::point : vertices.size() == 2 ? geo::region_kind::segment
																								: geo::region_kind::polygon;
		return {kind, std::move(vertices)};
	}

	template<typename Constraint>
	void verify(geo::halfplane_region const &actual, std::vector<Constraint> const &input, model_region const &expected) {
		REQUIRE(actual.kind == expected.kind);
		if (actual.kind == geo::region_kind::empty) {
			REQUIRE(actual.boundary.empty());
			REQUIRE(actual.vertices.empty());
			return;
		}
		REQUIRE(actual.vertices.size() == expected.vertices.size());
		if (actual.kind == geo::region_kind::point || actual.kind == geo::region_kind::segment) REQUIRE(actual.boundary.size() == 2);
		for (auto const index : actual.boundary) {
			REQUIRE(index < input.size());
			for (std::size_t earlier = 0; earlier < index; ++earlier) {
				auto const &first = input[index], &second = input[earlier];
				bool const same_normal = gf::sign(gf::number(first.p) * gf::number(second.q) - gf::number(first.q) * gf::number(second.p)) == 0;
				bool const same_direction = gf::sign(gf::number(first.p) * gf::number(second.p) + gf::number(first.q) * gf::number(second.q)) > 0;
				bool const same_offset = gf::sign(gf::number(first.r) * gf::number(second.p) - gf::number(second.r) * gf::number(first.p)) == 0
									  && gf::sign(gf::number(first.r) * gf::number(second.q) - gf::number(second.r) * gf::number(first.q)) == 0;
				REQUIRE_FALSE((same_normal && same_direction && same_offset));
			}
		}
		std::vector<gf::rational_point> reconstructed;
		for (std::size_t index = 0; index < actual.vertices.size(); ++index) {
			if (actual.kind == geo::region_kind::segment) {
				// The two carriers are parallel; endpoints come from other inputs.
				auto const found = std::ranges::find_if(expected.vertices, [&](auto const &value) {
					return std::abs(static_cast<long double>(actual.vertices[index].x) - gf::quotient(value.x, value.denominator)) < 1e-10L
						&& std::abs(static_cast<long double>(actual.vertices[index].y) - gf::quotient(value.y, value.denominator)) < 1e-10L;
				});
				REQUIRE(found != expected.vertices.end());
				reconstructed.push_back(*found);
				continue;
			}
			std::size_t const first = actual.kind == geo::region_kind::polygon ? (index + actual.boundary.size() - 1) % actual.boundary.size() : index;
			std::size_t const second = actual.kind == geo::region_kind::polygon ? index : index + 1;
			REQUIRE(second < actual.boundary.size());
			auto value = halfplane_crossing_model(input[actual.boundary[first]], input[actual.boundary[second]]);
			if (gf::sign(value.denominator) == 0) {
				// A ray carries two coincident antiparallel boundary lines;
				// its apex is cut out by a third, nonparallel input line.
				REQUIRE(actual.kind == geo::region_kind::unbounded);
				REQUIRE(actual.boundary.size() == 2);
				REQUIRE(actual.vertices.size() == 1);
				bool found = false;
				for (auto const &constraint : input) {
					auto const candidate = halfplane_crossing_model(input[actual.boundary[0]], constraint);
					if (gf::sign(candidate.denominator) == 0) continue;
					if (!std::ranges::all_of(input, [&](auto const &other) { return gf::sign(halfplane_residual_model(other, candidate)) >= 0; })) continue;
					value = candidate;
					found = true;
					break;
				}
				REQUIRE(found);
			}
			REQUIRE(gf::sign(value.denominator) > 0);
			for (auto const &constraint : input) REQUIRE(gf::sign(halfplane_residual_model(constraint, value)) >= 0);
			gf::close(actual.vertices[index].x, gf::quotient(value.x, value.denominator), 64);
			gf::close(actual.vertices[index].y, gf::quotient(value.y, value.denominator), 64);
			reconstructed.push_back(value);
		}
		if (actual.kind == geo::region_kind::segment) {
			auto const &first_carrier = input[actual.boundary[0]], &last_carrier = input[actual.boundary[1]];
			REQUIRE(gf::sign(gf::number(first_carrier.p) * gf::number(last_carrier.q) - gf::number(first_carrier.q) * gf::number(last_carrier.p)) == 0);
			REQUIRE(gf::sign(gf::number(first_carrier.p) * gf::number(last_carrier.p) + gf::number(first_carrier.q) * gf::number(last_carrier.q)) < 0);
			for (auto const &endpoint : reconstructed) {
				REQUIRE(gf::sign(halfplane_residual_model(first_carrier, endpoint)) == 0);
				REQUIRE(gf::sign(halfplane_residual_model(last_carrier, endpoint)) == 0);
			}
			auto const direction = gf::exact_point{-gf::number(first_carrier.q), gf::number(first_carrier.p)};
			REQUIRE(gf::sign(gf::inner(gf::rational_delta(reconstructed[1], reconstructed[0]), direction)) > 0);
		}
		{
			gf::unique_points(reconstructed);
			auto vertices = expected.vertices;
			gf::unique_points(vertices);
			REQUIRE(reconstructed.size() == vertices.size());
			for (std::size_t index = 0; index < vertices.size(); ++index) REQUIRE(gf::rational_equal(reconstructed[index], vertices[index]));
		}
		if (actual.kind == geo::region_kind::polygon) {
			REQUIRE(actual.boundary.size() == actual.vertices.size());
			for (std::size_t index = 1; index < actual.boundary.size(); ++index) {
				auto const &previous = input[actual.boundary[index - 1]], &current = input[actual.boundary[index]];
				bool const previous_upper = previous.p > 0 || (previous.p == 0 && previous.q < 0);
				bool const current_upper = current.p > 0 || (current.p == 0 && current.q < 0);
				if (previous_upper != current_upper)
					REQUIRE(previous_upper);
				else
					REQUIRE(gf::sign(gf::number(previous.p) * gf::number(current.q) - gf::number(previous.q) * gf::number(current.p)) > 0);
			}
			gf::close(double(gf::rounded(gf::area2(actual.vertices)) / 2), gf::rational_area(expected.vertices), 4096, 256);
		}
	}
}

TEMPLATE_TEST_CASE("halfplane fuzz: candidate vertices, recession cones and exact residuals", "[geometry][fuzz]", long long, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using constraint_type = geo::halfplane<TestType>;
		std::vector<constraint_type> input;
		if (step % 2 == 0) input = {{1, 0, 8}, {-1, 0, 8}, {0, 1, 8}, {0, -1, 8}};
		for (std::size_t index = 0, count = std::size_t(random() % 5); index < count; ++index) {
			int const normal_x = int(gf::small(random, 3)), normal_y = int(gf::small(random, 3));
			if (normal_x == 0 && normal_y == 0) continue;
			using coefficient_type = typename constraint_type::coefficient_type;
			input.push_back(constraint_type::at_most(coefficient_type(normal_x), coefficient_type(normal_y), coefficient_type(gf::small(random))));
		}
		if (!input.empty() && step % 3 == 0) input.push_back(input.front());
		auto const expected = model(input);
		auto const actual = geo::halfplane_intersection(std::span(input));
		verify(actual, input, expected);
		auto const first_endpoint = gf::grid_point<TestType>(random), last_endpoint = gf::grid_point<TestType>(random);
		if (first_endpoint != last_endpoint) {
			auto const directed = constraint_type::left_of(first_endpoint, last_endpoint);
			auto const sample = gf::grid_point<TestType>(random);
			REQUIRE(int(directed.contains(sample)) == gf::sign(gf::turn(first_endpoint, last_endpoint, sample)));
		}
		for (auto const &constraint : input) {
			auto const query = gf::grid_point<TestType>(random);
			int const expected_side = gf::sign(halfplane_residual_model(constraint, gf::rational(gf::lift(query))));
			REQUIRE(int(constraint.contains(query)) == expected_side);
			REQUIRE(int(geo::contains(constraint, query)) == expected_side);
		}
	},
							 1000);
}

TEST_CASE("halfplane fuzz: degeneracies, floating ties, allocation sweeps and smaller results", "[geometry][fuzz][allocation]") {
	using constraint_type = geo::halfplane<long long>;
	for (auto const &input : {std::vector<constraint_type>{}, {{1, 0, 0}}, {{1, 0, 0}, {-1, 0, 0}}, {{1, 0, 0}, {-1, 0, -1}}, {{1, 0, 0}, {-1, 0, 0}, {0, -1, 0}}, {{1, 0, 0}, {-1, 0, 0}, {0, 1, 2}, {0, -1, 0}}, {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}}, {{1, 0, 4}, {-1, 0, 4}, {0, 1, 4}, {0, -1, 4}, {2, 0, 8}}}) {
		auto const expected = model(input);
		gf::allocation_result([&] { return geo::halfplane_intersection(input); }, [&](auto const &actual) { verify(actual, input, expected); });
	}
	double const above = std::nextafter(1.0, 2.0);
	std::vector<geo::halfplane<double>> const thin{{1, 0, above}, {-1, 0, -1}, {0, 1, 1}, {0, -1, 0}, {1, 1, above}};
	auto const thin_expected = model(thin);
	gf::allocation_result([&] { return geo::halfplane_intersection(thin); }, [&](auto const &actual) { verify(actual, thin, thin_expected); });
	std::deque<constraint_type> const large{{1, 0, 8}, {-1, 0, 8}, {0, 1, 8}, {0, -1, 8}};
	auto buffer = geo::halfplane_intersection(large);
	std::array<constraint_type, 1> const smaller{{{1, 0, 1}}};
	buffer = geo::halfplane_intersection(smaller);
	REQUIRE(buffer.kind == geo::region_kind::unbounded);
	REQUIRE(buffer.boundary == std::vector<atl::uint32>{0});
	REQUIRE(buffer.vertices.empty());
}

TEST_CASE("halfplane fuzz: coefficient limits and binary residual cancellation", "[geometry][fuzz]") {
	using constraint_type = geo::halfplane<long long>;
	long long const normal_limit = static_cast<long long>((std::uint64_t(1) << 31) - 1), offset_limit = static_cast<long long>((std::uint64_t(1) << 62) - 1);
	std::array<constraint_type, 3> const input{{{normal_limit, -normal_limit, offset_limit}, {-normal_limit, normal_limit - 1, -offset_limit}, {1, 0, 0}}};
	for (auto const &constraint : input)
		for (auto const query : {geo::point<long long>{0, 0}, {(std::numeric_limits<long long>::max)(), (std::numeric_limits<long long>::min)()}}) {
			auto const expected = gf::sign(halfplane_residual_model(constraint, gf::rational(gf::lift(query))));
			REQUIRE(int(constraint.contains(query)) == expected);
		}
	for (double const value : {1.0 / 3.0, std::nextafter(1.0 / 3.0, 1.0)}) {
		geo::halfplane<double> const constraint{3, 0, 1};
		geo::point<double> const query{value, 0};
		REQUIRE(int(constraint.contains(query)) == gf::sign(halfplane_residual_model(constraint, gf::rational(gf::lift(query)))));
	}
}
