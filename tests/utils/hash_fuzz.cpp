#include <atl/ds/flat_hash_map.hpp>
#include <atl/types/int128.hpp>
#include <atl/utils/hash.hpp>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#include "../fuzz_support.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;

	// Restore the previous process seed even if a REQUIRE throws.
	struct SeedRestorer {
		atl::uint64 saved = atl::detail::hash_seed();

		~SeedRestorer() { atl::detail::hash_seed_value = saved; }
	};

	template<typename HashKey>
	std::size_t check_equal_hash(HashKey const &first, HashKey const &second) {
		REQUIRE(first == second);
		atl::hash<HashKey> const hasher;
		auto const result = hasher(first);
		REQUIRE(result == hasher(second));
		REQUIRE(result == hasher(first));
		return result;
	}

	enum class HashEnum : std::uint64_t {};

	template<typename HashKey>
	struct ConstantModelHash {
		std::size_t operator()([[maybe_unused]] HashKey const &key) const noexcept { return 0; }
	};

	template<typename MakeKey>
	void container_sequence(MakeKey make_key) {
		using HashKey = std::invoke_result_t<MakeKey, std::uint64_t>;
		atl::flat_hash_map<HashKey, int> actual;
		// A deliberately trivial independent hasher tests equality and lookup,
		// without making any assertions about hash distribution.
		std::unordered_map<HashKey, int, ConstantModelHash<HashKey>> expected;
		fuzz::sequence([&](auto &random, [[maybe_unused]] auto step) {
			auto const key = make_key(random() % 33);
			auto const number = int(random() % 1000);
			switch (random() % 5) {
			case 0:
				actual.insert_or_assign(key, number);
				expected.insert_or_assign(key, number);
				break;
			case 1: {
				auto const removed = actual.erase(key);
				auto const model_removed = expected.erase(key) != 0;
				REQUIRE(removed == model_removed);
				break;
			}
			case 2:
				actual[key] += number;
				expected[key] += number;
				break;
			case 3:
				actual.reserve(std::size_t(random() % 64));
				break;
			default: {
				auto const inserted = actual.try_emplace(key, number);
				auto const model_inserted = expected.try_emplace(key, number).second;
				REQUIRE(inserted == model_inserted);
				break;
			}
			}
			REQUIRE(actual.size() == expected.size());
			REQUIRE(actual.contains(key) == expected.contains(key));
			for (auto const &[stored_key, stored_value] : expected) {
				auto const found = actual.find(stored_key);
				REQUIRE(found != actual.end());
				REQUIRE(found->second == stored_value);
			}
		});
	}
}

TEMPLATE_TEST_CASE("hash fuzz: scalar determinism and seed replay", "[utils][hash][fuzz]",
				   bool, char, signed char, unsigned char, wchar_t, char8_t, char16_t, char32_t,
				   short, unsigned short, int, unsigned, long, unsigned long, long long, unsigned long long,
				   std::size_t, atl::int128, atl::uint128, atl::detail::software_int128, atl::detail::software_uint128) {
	using HashKey = TestType;
	SeedRestorer const restore;
	fuzz::sequence([](auto &random, [[maybe_unused]] auto step) {
		auto const seed = random();
		HashKey value = static_cast<HashKey>(random());
		if constexpr (sizeof(HashKey) > 8) {
			using UnsignedKey = atl::traits::make_unsigned_t<HashKey>;
			value = HashKey((UnsignedKey(random()) << 64) | UnsignedKey(random()));
		}
		atl::set_hash_seed(seed);
		auto const before = check_equal_hash(value, HashKey(value));
		REQUIRE(atl::identity_hash{}(value) == static_cast<std::size_t>(value));
		atl::set_hash_seed(random());
		atl::set_hash_seed(seed);
		REQUIRE(atl::hash<HashKey>{}(value) == before);
	});
}

TEMPLATE_TEST_CASE("hash fuzz: floating equality and canonical representations", "[utils][hash][fuzz]", float, double, long double) {
	using FloatingKey = TestType;
	SeedRestorer const restore;
	fuzz::sequence([](auto &random, [[maybe_unused]] auto step) {
		atl::set_hash_seed(random());
		auto const numerator = std::int64_t(random() % 2000001) - 1000000;
		auto const exponent = int(random() % 61) - 30;
		auto const first = std::ldexp(static_cast<FloatingKey>(numerator), exponent);
		auto const second = std::ldexp(static_cast<FloatingKey>(numerator * 2), exponent - 1);
		check_equal_hash(first, second);
		check_equal_hash(FloatingKey(0), -FloatingKey(0));
		check_equal_hash(std::pair<FloatingKey, int>{first, 7}, std::pair<FloatingKey, int>{second, 7});
		check_equal_hash(std::vector<FloatingKey>{first, -FloatingKey(0)}, std::vector<FloatingKey>{second, FloatingKey(0)});
		check_equal_hash(std::array<FloatingKey, 2>{first, -FloatingKey(0)}, std::array<FloatingKey, 2>{second, FloatingKey(0)});
		atl::hash<FloatingKey> const hasher;
		REQUIRE(hasher(std::numeric_limits<FloatingKey>::quiet_NaN()) == hasher(-std::numeric_limits<FloatingKey>::quiet_NaN()));
		for (auto const edge : {std::numeric_limits<FloatingKey>::min(), std::numeric_limits<FloatingKey>::denorm_min(),
								(std::numeric_limits<FloatingKey>::max)(), std::numeric_limits<FloatingKey>::infinity(), -std::numeric_limits<FloatingKey>::infinity()}) check_equal_hash(edge, FloatingKey(edge));
	});
}

TEST_CASE("hash fuzz: strings, nested composites, enums and pointers", "[utils][hash][fuzz]") {
	SeedRestorer const restore;
	std::array<int, 16> storage{};
	fuzz::sequence([&](auto &random, auto step) {
		atl::set_hash_seed(random());
		std::string text;
		for (std::size_t index = 0, length = std::size_t(step % 65); index < length; ++index) text += char(random() % 256);
		std::string const copy(text.data(), text.size());
		auto const string_hash = check_equal_hash(text, copy);
		REQUIRE(string_hash == check_equal_hash(std::string_view(text), std::string_view(copy)));
		auto const number = random();
		auto const enumeration = static_cast<HashEnum>(number);
		REQUIRE(atl::hash<HashEnum>{}(enumeration) == atl::hash<std::uint64_t>{}(number));
		int *const pointer = step % 7 == 0 ? nullptr : &storage[std::size_t(number % storage.size())];
		check_equal_hash(pointer, pointer);
		check_equal_hash(std::pair<int, unsigned>{int(number % 23), unsigned(number % 31)}, std::pair<int, unsigned>{int(number % 23), unsigned(number % 31)});
		check_equal_hash(std::pair<std::string, std::uint64_t>{text, number}, std::pair<std::string, std::uint64_t>{copy, number});
		check_equal_hash(std::tuple<>{}, std::tuple<>{});
		check_equal_hash(std::tuple{text, std::vector<std::uint64_t>{number, 0}, std::pair{true, -0.0}},
						 std::tuple{copy, std::vector<std::uint64_t>{number, 0}, std::pair{true, 0.0}});
		check_equal_hash(std::vector<bool>{true, false, bool(number % 2)}, std::vector<bool>{true, false, bool(number % 2)});
		check_equal_hash(std::array<std::string, 2>{text, ""}, std::array<std::string, 2>{copy, ""});
		check_equal_hash(std::array<unsigned, 0>{}, std::array<unsigned, 0>{});
		int referenced = int(number % 31);
		REQUIRE(atl::hash<std::tuple<int &>>{}(std::tie(referenced)) == atl::hash<std::tuple<int>>{}(std::tuple{referenced}));
	});
}

TEST_CASE("hash fuzz: containers with scalar and composite hashes match equality models", "[utils][hash][fuzz]") {
	SeedRestorer const restore;
	atl::set_hash_seed(fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
	container_sequence([](std::uint64_t number) { return std::to_string(number); });
	container_sequence([](std::uint64_t number) { return std::pair{int(number % 7), int(number / 7)}; });
	container_sequence([](std::uint64_t number) { return std::tuple{std::to_string(number), std::vector<unsigned>{unsigned(number), 1u}}; });
}

TEST_CASE("hash fuzz: prebuilt composite hashing does not allocate", "[utils][hash][fuzz][allocation]") {
	// Hash headers expose no allocating entry points. Even nested hashing must
	// succeed with the very first allocation forbidden.
	auto const key = std::tuple{std::string(128, 'x'), std::vector<std::string>{std::string(64, 'y'), "z"}, std::array{1.25L, -0.0L}};
	// Remove const from the key type, as a normal container does.
	using CompositeKey = std::remove_cv_t<decltype(key)>;
	auto const hash_value = atl::hash<CompositeKey>{}(key);
	auto const allocations = fuzz::allocation_sweep([] { return std::size_t(0); }, [&](auto &result) { result = atl::hash<CompositeKey>{}(key); }, [&](auto result, bool failed) {
		REQUIRE_FALSE(failed);
		REQUIRE(result == hash_value); });
	REQUIRE(allocations == 0);
}

TEST_CASE("hash fuzz: allocating composite-key container entry points", "[utils][hash][fuzz][allocation]") {
	SeedRestorer const restore;
	atl::set_hash_seed(fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
	using CompositeKey = std::tuple<std::string, std::vector<unsigned>>;
	CompositeKey const old_key{std::string(80, 'a'), {1u, 2u}}, new_key{std::string(80, 'b'), {3u, 4u}};
	for (unsigned operation : {0u, 1u, 2u, 3u}) {
		fuzz::allocation_sweep([&] {
			atl::flat_hash_map<CompositeKey, int> values;
			values.try_emplace(old_key, 7);
			return values; }, [&](auto &values) {
			switch (operation) {
			case 0: values.reserve(128); break;
			case 1: values.try_emplace(new_key, 9); break;
			case 2: values.insert_or_assign(new_key, 9); break;
			default: values[new_key] = 9; break;
			} }, [&](auto const &values, bool failed) {
			bool const inserted = !failed && operation != 0;
			REQUIRE(values.size() == (inserted ? 2u : 1u));
			REQUIRE(values.at(old_key) == 7);
			REQUIRE(values.contains(new_key) == inserted);
			if (inserted) REQUIRE(values.at(new_key) == 9); });
	}
}
