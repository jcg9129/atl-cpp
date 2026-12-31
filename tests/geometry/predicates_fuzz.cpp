#include <atl/geometry/delaunay.hpp>
#include <atl/geometry/predicates.hpp>
#include <atl/geometry/segment.hpp>
#include <array>
#include <cstdint>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;

	template<geo::coordinate Coord>
	void check_exact(std::array<geo::point<Coord>, 4> const &points) {
		auto const [origin, first, second, fourth] = points;
		int const expected = gf::sign(gf::turn(origin, first, second));
		REQUIRE(geo::orientation(origin, first, second) == expected);
		REQUIRE(geo::exact{}.orientation(origin, first, second) == expected);
		REQUIRE(geo::orientation(origin, second, first) == -expected);
		REQUIRE(geo::orientation(first, second, origin) == expected);
		REQUIRE(geo::orientation(second, origin, first) == expected);
		int const edge_sign = gf::sign(gf::edge_cross(origin, first, second, fourth));
		REQUIRE(geo::exact{}.cross_sign(origin, first, second, fourth) == edge_sign);
		REQUIRE(geo::exact{}.cross_sign(first, origin, second, fourth) == -edge_sign);
		REQUIRE(geo::exact{}.cross_sign(second, fourth, origin, first) == -edge_sign);
		auto const inner = gf::inner(gf::lift(first) - gf::lift(origin), gf::lift(fourth) - gf::lift(second));
		REQUIRE(geo::detail::dot_sign(origin, first, second, fourth) == gf::sign(inner));
		REQUIRE(geo::exact{}.equal(origin, second) == (origin == second));
		REQUIRE(geo::fast{}.equal(origin, second) == (origin == second));
		if constexpr (std::signed_integral<Coord>) {
#if ATL_HAS_INT128
			__extension__ typedef __int128 ReferenceInteger;
			ReferenceInteger const ax = ReferenceInteger(first.x) - origin.x, ay = ReferenceInteger(first.y) - origin.y;
			ReferenceInteger const bx = ReferenceInteger(second.x) - origin.x, by = ReferenceInteger(second.y) - origin.y;
			auto const native_turn = ax * by - ay * bx;
			REQUIRE(gf::equal(gf::turn(origin, first, second), gf::number(native_turn)));
#endif
			REQUIRE(geo::orientation(origin, first, second, geo::fast{}) == expected);
			REQUIRE(geo::fast{}.cross_sign(origin, first, second, fourth) == edge_sign);
			REQUIRE(gf::equal(gf::number(geo::cross(origin, first, second)), gf::turn(origin, first, second)));
			REQUIRE(gf::equal(gf::number(geo::squared_distance(origin, first)), gf::norm(gf::lift(first) - gf::lift(origin))));
			REQUIRE(gf::equal(gf::number(geo::cross(origin, first)), gf::determinant(gf::lift(origin), gf::lift(first))));
			// The all-minimum dot product is the sole excluded raw input.
			Coord const minimum = (std::numeric_limits<Coord>::min)();
			if (origin != geo::point<Coord>{minimum, minimum} || first != origin)
				REQUIRE(gf::equal(gf::number(geo::dot(origin, first)), gf::inner(gf::lift(origin), gf::lift(first))));
		}
	}
}

TEMPLATE_TEST_CASE("predicates fuzz: exact signs across coordinate limits and degeneracies", "[geometry][fuzz][predicates]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto const points = gf::shape<TestType>(random, step);
		check_exact(points);
	});
}

TEMPLATE_TEST_CASE("predicates fuzz: incircle against a four by four exact determinant", "[geometry][fuzz][incircle]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		// The incircle integer envelope is tighter than orientation: <2^61.
		auto const points = gf::shape<TestType>(random, step, 61);
		auto const [first, second, third, query] = points;
		int const expected = gf::incircle(points);
		REQUIRE(geo::detail::incircle_sign(first, second, third, query) == expected);
		REQUIRE(geo::detail::incircle_sign(second, third, first, query) == expected);
		REQUIRE(geo::detail::incircle_sign(first, third, second, query) == -expected);
		if constexpr (std::signed_integral<TestType>)
			REQUIRE(geo::detail::incircle_sign_int256(first, second, third, query) == expected);
	});
}

TEMPLATE_TEST_CASE("predicates fuzz: fast and approximate policies on exactly evaluated grids", "[geometry][fuzz][policies]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto) {
		auto const first = gf::grid_point<TestType>(random), second = gf::grid_point<TestType>(random);
		auto const third = gf::grid_point<TestType>(random), fourth = gf::grid_point<TestType>(random);
		auto const turn = gf::turn(first, second, third), edges = gf::edge_cross(first, second, third, fourth);
		double const tolerance = double(random() % 17) / 2;
		geo::approx const policy{tolerance};
		auto const dead_sign = [&](gf::dyadic const &value) { auto const scalar = gf::rounded(value); return int(scalar > tolerance) - int(scalar < -tolerance); };
		REQUIRE(geo::fast{}.orientation(first, second, third) == gf::sign(turn));
		REQUIRE(geo::fast{}.cross_sign(first, second, third, fourth) == gf::sign(edges));
		REQUIRE(policy.orientation(first, second, third) == dead_sign(turn));
		REQUIRE(policy.cross_sign(first, second, third, fourth) == dead_sign(edges));
		auto const squared_distance = gf::rounded(gf::norm(gf::lift(first) - gf::lift(second)));
		CAPTURE(double(first.x), double(first.y), double(second.x), double(second.y), tolerance, double(squared_distance));
		REQUIRE(policy.equal(first, second) == (squared_distance <= tolerance * tolerance));
		double const scalar = double(gf::small(random));
		REQUIRE(policy.sign(scalar) == (int(scalar > tolerance) - int(scalar < -tolerance)));
		REQUIRE(geo::exact{}.sign(scalar) == (int(scalar > 0) - int(scalar < 0)));
		REQUIRE(geo::fast{}.sign(scalar) == (int(scalar > 0) - int(scalar < 0)));
		REQUIRE(policy.equal(scalar, double(first.x)) == (std::abs(scalar - double(first.x)) <= tolerance));
	});
}

TEST_CASE("geometry fuzz oracle: limb carries, binary64 decoding and native integer agreement", "[geometry][fuzz][oracle]") {
	STATIC_REQUIRE_FALSE(geo::coordinate<long double>);
	STATIC_REQUIRE_FALSE(geo::coordinate<atl::int128>);
	auto const one = gf::number(1), two32 = gf::number(std::uint64_t(1) << 32);
	auto const two64 = two32 * two32;
	REQUIRE(gf::equal((two64 - one) + one, two64));
	REQUIRE(gf::equal((two64 - one) * (two64 + one), two64 * two64 - one));
	REQUIRE(gf::equal(gf::number(0.1) * gf::number(0x1p55), gf::number(std::int64_t(3602879701896397LL))));
	REQUIRE(gf::sign(gf::number(-0.0)) == 0);
	REQUIRE(gf::equal(gf::number(std::numeric_limits<double>::denorm_min()) * gf::number(0x1p1023), gf::number(0x1p-51)));
	atl_test::fuzz::sequence([](auto &random, auto) {
		auto const first = gf::grid_point<int>(random), second = gf::grid_point<int>(random), third = gf::grid_point<int>(random);
#if ATL_HAS_INT128
		__extension__ typedef __int128 ReferenceInteger;
#else
		// The small-grid products also fit int64 on the software/32-bit path.
		using ReferenceInteger = std::int64_t;
#endif
		ReferenceInteger const ax = first.x, ay = first.y, bx = second.x, by = second.y, cx = third.x, cy = third.y;
		auto const determinant = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
		REQUIRE(gf::equal(gf::turn(first, second, third), gf::number(determinant)));
#if ATL_HAS_INT128
		// Independently check random two-limb products, carries and negative
		// differences against a native product, where signed 128 bits suffice.
		std::int64_t const left = std::bit_cast<std::int64_t>(random()), right = std::bit_cast<std::int64_t>(random());
		auto const product = ReferenceInteger(left) * right;
		REQUIRE(gf::equal(gf::number(left) * gf::number(right), gf::number(product)));
		REQUIRE(gf::equal(gf::number(left) - gf::number(right), gf::number(ReferenceInteger(left) - right)));
#endif
	});
}

TEMPLATE_TEST_CASE("predicates fuzz: integral approximate dead zones retain wide translated differences", "[geometry][fuzz][policies]", short, int, long, long long) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto const points = gf::shape<TestType>(random, step);
		auto const [first, second, third, fourth] = points;
		auto const turn = gf::turn(first, second, third), edges = gf::edge_cross(first, second, third, fourth);
		double const tolerance = double(random() % 9);
		geo::approx const policy{tolerance};
		auto const dead_sign = [&](gf::dyadic const &value) { auto const scalar = gf::rounded(value); return int(scalar > tolerance) - int(scalar < -tolerance); };
		// Tolerances are small exact integers, far below the conversion ulp
		// when determinants are large, so rounded conversion cannot cross a
		// dead-zone boundary in this comparison.
		REQUIRE(policy.orientation(first, second, third) == dead_sign(turn));
		REQUIRE(policy.cross_sign(first, second, third, fourth) == dead_sign(edges));
		long double const square = gf::rounded(gf::norm(gf::lift(first) - gf::lift(third)));
		REQUIRE(policy.equal(first, third) == (square <= tolerance * tolerance));
	});
}
