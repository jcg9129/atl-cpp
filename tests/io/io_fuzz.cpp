#include <atl/io/fast_io.hpp>
#include <atl/nt/dynamic_mod_int.hpp>
#include <atl/nt/mod_int.hpp>
#include <atl/types/int128.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "../fuzz_support.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	constexpr std::size_t io_capacity = std::size_t(1) << 18;

	struct CloseTestFile {
		void operator()(std::FILE *stream) const { std::fclose(stream); }
	};

	using TestFile = std::unique_ptr<std::FILE, CloseTestFile>;
	using IoStaticMod32 = atl::mod_int<atl::uint32, 998244353>;
	using IoStaticMod64 = atl::mod_int<atl::uint64, (std::uint64_t(1) << 61) + 3>;

	TestFile temporary_file() {
		TestFile result(std::tmpfile());
		REQUIRE(result != nullptr);
		return result;
	}

	void fill_file(std::FILE *stream, std::string const &text) {
		REQUIRE(std::fwrite(text.data(), 1, text.size(), stream) == text.size());
		std::rewind(stream);
	}

	std::string file_contents(std::FILE *stream) {
		std::rewind(stream);
		std::string result;
		std::array<char, 4096> buffer{};
		for (;;) {
			auto const count = std::fread(buffer.data(), 1, buffer.size(), stream);
			result.append(buffer.data(), count);
			if (count < buffer.size()) break;
		}
		return result;
	}

	template<atl::integral Integer>
	std::string decimal_model(Integer value) {
		if constexpr (sizeof(Integer) <= 8) {
			std::array<char, 32> buffer{};
			auto const converted = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
			REQUIRE(converted.ec == std::errc{});
			return {buffer.data(), converted.ptr};
		} else {
			// Independently divide four 32-bit limbs by ten; no wide division.
			auto const bits = atl::detail::software_uint128(value);
			std::array<std::uint32_t, 4> limbs{std::uint32_t(bits.low), std::uint32_t(bits.low >> 32), std::uint32_t(bits.high), std::uint32_t(bits.high >> 32)};
			bool negative = false;
			if constexpr (atl::signed_integral<Integer>) negative = value < 0;
			if (negative) {
				std::uint64_t carry = 1;
				for (auto &limb : limbs) {
					auto const sum = std::uint64_t(std::uint32_t(~limb)) + carry;
					limb = std::uint32_t(sum);
					carry = sum >> 32;
				}
			}
			std::string result;
			do {
				std::uint64_t remainder = 0;
				for (std::size_t index = 4; index-- > 0;) {
					auto const current = (remainder << 32) | limbs[index];
					limbs[index] = std::uint32_t(current / 10);
					remainder = current % 10;
				}
				result += char('0' + remainder);
			} while (limbs != std::array<std::uint32_t, 4>{});
			if (negative) result += '-';
			std::ranges::reverse(result);
			return result;
		}
	}

	template<atl::integral Integer>
	Integer integer_sample(std::mt19937_64 &random, std::uint64_t step) {
		switch (step % 8) {
		case 0:
			return (std::numeric_limits<Integer>::min)();
		case 1:
			return (std::numeric_limits<Integer>::max)();
		case 2:
			return Integer(0);
		case 3:
			return Integer(1);
		case 4:
			return Integer(-1);
		default: {
			using UnsignedInteger = atl::traits::make_unsigned_t<Integer>;
			UnsignedInteger bits = UnsignedInteger(random());
			if constexpr (sizeof(Integer) > 8) bits = (UnsignedInteger(random()) << 64) | bits;
			bits = UnsignedInteger(bits >> unsigned(random() % (sizeof(Integer) * 8)));
			return Integer(bits);
		}
		}
	}

	struct IoSweepState {
		TestFile file = temporary_file();
		std::optional<atl::io::reader> input;
		std::optional<atl::io::writer> output;
		std::string text = "unchanged";
		std::vector<int> numbers{99};
		std::vector<std::string> tokens{"unchanged"};
		double real = -17;
	};
}

TEMPLATE_TEST_CASE("io fuzz: integer charconv models, round trips and reusable streams", "[io][fuzz]",
				   signed char, unsigned char, short, unsigned short, int, unsigned, long, unsigned long,
				   long long, unsigned long long, std::size_t, atl::int128, atl::uint128,
				   atl::detail::software_int128, atl::detail::software_uint128) {
	using Integer = TestType;
	std::vector<Integer> values;
	std::string expected(io_capacity - 1, ' ');
	auto file = temporary_file();
	{
		atl::io::writer output(file.get());
		// Put the first numeric value at the end of the initial input buffer.
		output.put(expected);
		fuzz::sequence([&](auto &random, auto step) {
			auto const value = integer_sample<Integer>(random, step);
			values.push_back(value);
			auto const text = decimal_model(value);
			if constexpr (sizeof(Integer) <= 8) {
				Integer parsed{};
				auto const converted = std::from_chars(text.data(), text.data() + text.size(), parsed);
				REQUIRE(converted.ec == std::errc{});
				REQUIRE(converted.ptr == text.data() + text.size());
				REQUIRE(parsed == value);
			}
			output << value << '\n';
			expected += text + '\n';
			if (step % 17 == 0) output.flush();
		});
	}
	REQUIRE(file_contents(file.get()) == expected);
	std::rewind(file.get());
	{
		atl::io::reader input(file.get());
		for (std::size_t index = 0; index < values.size(); ++index) {
			INFO("roundtrip index=" << index << " seed=" << fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
			Integer actual{};
			REQUIRE(input.try_read(actual));
			REQUIRE(actual == values[index]);
		}
		Integer untouched = Integer(17);
		REQUIRE_FALSE(input.try_read(untouched));
		REQUIRE(untouched == Integer(17));
		REQUIRE(input.eof());
		REQUIRE(input.read_one<Integer>() == Integer(0));
	}
	// Recreate a reader on the borrowed file after rewinding it.
	std::rewind(file.get());
	{
		atl::io::reader input(file.get());
		auto const actual = input.read_n<Integer>(values.size() + 2);
		REQUIRE(actual.size() == values.size() + 2);
		for (std::size_t index = 0; index < values.size(); ++index) REQUIRE(actual[index] == values[index]);
		REQUIRE(actual[values.size()] == Integer(0));
		REQUIRE(actual.back() == Integer(0));
	}
}

TEMPLATE_TEST_CASE("io fuzz: floating output and input match charconv", "[io][fuzz]", float, double, long double) {
	using Floating = TestType;
	if constexpr (atl::io::detail::charconv_floating<Floating>) {
		auto file = temporary_file();
		std::vector<Floating> values;
		std::string expected;
		{
			atl::io::writer output(file.get());
			fuzz::sequence([&](auto &random, auto step) {
				Floating value = std::ldexp(static_cast<Floating>(std::int64_t(random() % 2000001) - 1000000), int(random() % 121) - 60);
				if constexpr (sizeof(Floating) == 4) {
					auto const candidate = std::bit_cast<Floating>(std::uint32_t(random()));
					if (std::isfinite(candidate)) value = candidate;
				} else if constexpr (sizeof(Floating) == 8) {
					auto const candidate = std::bit_cast<Floating>(std::uint64_t(random()));
					if (std::isfinite(candidate)) value = candidate;
				}
				if (step % 8 == 0) value = Floating(0);
				if (step % 8 == 1) value = -Floating(0);
				if (step % 8 == 2) value = (std::numeric_limits<Floating>::max)();
				if (step % 8 == 3) value = std::numeric_limits<Floating>::min();
				if (step % 8 == 4) value = std::numeric_limits<Floating>::denorm_min();
				std::array<char, 128> buffer{};
				auto const converted = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
				REQUIRE(converted.ec == std::errc{});
				expected.append(buffer.data(), converted.ptr);
				expected += '\n';
				values.push_back(value);
				output.writeln(value);
			});
		}
		REQUIRE(file_contents(file.get()) == expected);
		std::rewind(file.get());
		{
			atl::io::reader input(file.get());
			std::size_t position = 0;
			for (auto const value : values) {
				auto const end = expected.find('\n', position);
				Floating model{};
				auto const parsed = std::from_chars(expected.data() + position, expected.data() + end, model);
				REQUIRE(parsed.ptr == expected.data() + end);
				auto const actual = input.read<Floating>();
				REQUIRE(actual == model);
				if (parsed.ec == std::errc{}) {
					REQUIRE(actual == value);
					REQUIRE(std::signbit(actual) == std::signbit(value));
				} else {
					// Follow charconv's error-to-zero contract too: some standard
					// libraries report underflow for long-double subnormal tokens.
					REQUIRE(parsed.ec == std::errc::result_out_of_range);
					REQUIRE(actual == Floating(0));
				}
				position = end + 1;
			}
			REQUIRE(input.eof());
		}
		// Fixed output is allowed to be longer than the 64-byte numeric input contract.
		// Compare its raw bytes, rather than feeding long fixed tokens to reader.
		auto fixed_file = temporary_file();
		expected.clear();
		{
			atl::io::writer output(fixed_file.get());
			fuzz::sequence([&](auto &random, [[maybe_unused]] auto step) {
				auto const value = static_cast<Floating>(std::int64_t(random() % 2000001) - 1000000) / Floating(128);
				auto const precision = int(random() % 17) - 1;
				std::array<char, 128> buffer{};
				auto const converted = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, std::chars_format::fixed, precision);
				REQUIRE(converted.ec == std::errc{});
				expected.append(buffer.data(), converted.ptr);
				expected += '\n';
				output.writeln_fixed(value, precision);
			});
		}
		REQUIRE(file_contents(fixed_file.get()) == expected);
		auto special_file = temporary_file();
		std::array<std::string_view, 6> const special_tokens{"inf", "-inf", "nan", "-nan", "0", "-0"};
		for (auto const token : special_tokens) {
			REQUIRE(std::fwrite(token.data(), 1, token.size(), special_file.get()) == token.size());
			REQUIRE(std::fputc(' ', special_file.get()) != EOF);
		}
		std::rewind(special_file.get());
		{
			atl::io::reader input(special_file.get());
			for (auto const token : special_tokens) {
				Floating model{};
				auto const parsed = std::from_chars(token.data(), token.data() + token.size(), model);
				REQUIRE(parsed.ec == std::errc{});
				auto const actual = input.read<Floating>();
				if (std::isnan(model))
					REQUIRE(std::isnan(actual));
				else {
					REQUIRE(actual == model);
					REQUIRE(std::signbit(actual) == std::signbit(model));
				}
			}
		}
	}
}

TEST_CASE("io fuzz: whitespace, delimiters, words, chars, booleans and line output", "[io][fuzz]") {
	auto file = temporary_file();
	std::string text;
	std::vector<int> numbers;
	std::vector<std::string> words;
	std::vector<char> delimiters;
	fuzz::sequence([&](auto &random, auto step) {
		auto const number = step % 17 == 0 ? 0 : int(random() % 2000000001) - 1000000000;
		auto const delimiter = std::string_view(":;<=>?")[std::size_t(step % 6)];
		std::string word;
		for (std::size_t index = 0, length = 1 + std::size_t(random() % 32); index < length; ++index) word += char('a' + random() % 26);
		// Every byte <= ASCII space is whitespace, including NUL.
		text += char(step % 33);
		text += std::to_string(number) + delimiter + word + "\t" + (number == 0 ? "0" : "27") + "\r\nQ ";
		numbers.push_back(number);
		words.push_back(word);
		delimiters.push_back(delimiter);
	});
	fill_file(file.get(), text);
	{
		atl::io::reader input(file.get());
		for (std::size_t index = 0; index < numbers.size(); ++index) {
			REQUIRE(input.read<int>() == numbers[index]);
			REQUIRE(input.read<char>() == delimiters[index]);
			REQUIRE(input.read_token() == words[index]);
			REQUIRE(input.read<bool>() == (numbers[index] != 0));
			REQUIRE(input.read<char>() == 'Q');
		}
		REQUIRE(input.eof());
		int first = 41, second = 42;
		REQUIRE_FALSE(input.read(first, second));
		REQUIRE(first == 41);
		REQUIRE(second == 42);
		REQUIRE(input.read());
	}
	auto output_file = temporary_file();
	std::string expected;
	{
		atl::io::writer output(output_file.get());
		output.write();
		output.writeln();
		expected += '\n';
		for (std::size_t index = 0; index < words.size(); ++index) {
			output.writeln(std::string_view(words[index]), numbers[index], bool(index % 2), 'Q');
			expected += words[index] + ' ' + std::to_string(numbers[index]) + (index % 2 == 0 ? " 0 Q\n" : " 1 Q\n");
		}
		output.writeln(words);
		for (std::size_t index = 0; index < words.size(); ++index) {
			if (index != 0) expected += ' ';
			expected += words[index];
		}
		expected += '\n';
		output.put("literal\n");
		expected += "literal\n";
	}
	REQUIRE(file_contents(output_file.get()) == expected);
}

TEST_CASE("io fuzz: signed minima, tokens and whitespace across buffer boundaries", "[io][fuzz]") {
	std::string const minimum = "-170141183460469231731687303715884105728";
	std::string text;
	auto numeric_output = temporary_file();
	{
		atl::io::writer numeric_writer(numeric_output.get());
		for (std::size_t split : {std::size_t(1), std::size_t(2), std::size_t(7), std::size_t(8), std::size_t(19), std::size_t(38)}) {
			auto const boundary = (text.size() / io_capacity + 1) * io_capacity;
			std::string const padding(boundary - split - text.size(), ' ');
			text += padding;
			text += minimum + ":18446744073709551615\t1.25 word\n";
			numeric_writer.put(padding);
			numeric_writer.put((std::numeric_limits<atl::int128>::min)());
			numeric_writer.put(':');
			numeric_writer.put(UINT64_MAX);
			numeric_writer.put("\t1.25 word\n");
		}
		numeric_writer.flush();
	}
	REQUIRE(file_contents(numeric_output.get()) == text);
	std::string const long_word(2 * io_capacity + 17, 'x');
	text += std::string(io_capacity + 3, '\t') + long_word + " 7";
	auto file = temporary_file();
	fill_file(file.get(), text);
	{
		atl::io::reader input(file.get());
		for (unsigned index = 0; index < 6; ++index) {
			REQUIRE(input.read<atl::int128>() == (std::numeric_limits<atl::int128>::min)());
			REQUIRE(input.read<char>() == ':');
			REQUIRE(input.read<std::uint64_t>() == UINT64_MAX);
			// A string read works even on libraries without floating charconv.
			REQUIRE(input.read_token() == "1.25");
			REQUIRE(input.read<std::string>() == "word");
		}
		REQUIRE(input.read_token() == long_word);
		REQUIRE(input.read<int>() == 7);
		REQUIRE(input.eof());
	}
	auto output_file = temporary_file();
	{
		atl::io::writer output(output_file.get());
		// Repeated short puts fill its internal buffer; the long put takes the
		// separate direct-write path. Both must produce exactly the same bytes.
		for (std::size_t position = 0; position < text.size(); position += 137) output.put(std::string_view(text).substr(position, 137));
		output.put(long_word);
		output.flush();
		output.put('!');
	}
	REQUIRE(file_contents(output_file.get()) == text + long_word + '!');
}

TEMPLATE_TEST_CASE("io fuzz: modular values and tuple sequencing", "[io][fuzz]",
				   IoStaticMod32, IoStaticMod64, atl::dynamic_mod_int32<83>, atl::dynamic_mod_int64<83>) {
	using Modular = TestType;
	if constexpr (requires { Modular::set_mod(Modular::mod()); }) {
		if constexpr (sizeof(decltype(Modular::mod())) == 4)
			Modular::set_mod(998244353u);
		else
			Modular::set_mod((std::uint64_t(1) << 61) + 3);
	}
	auto file = temporary_file();
	std::vector<atl::uint64> residues;
	{
		atl::io::writer output(file.get());
		fuzz::sequence([&](auto &random, auto step) {
			auto const magnitude = random();
			auto const residue = magnitude % Modular::mod();
			bool const negative = step % 2 != 0;
			if (negative) output.put('-');
			output.writeln(magnitude, "token");
			residues.push_back(negative && residue != 0 ? Modular::mod() - residue : residue);
		});
	}
	std::rewind(file.get());
	{
		atl::io::reader input(file.get());
		for (auto const residue : residues) {
			auto const [number, word] = input.read<Modular, std::string>();
			REQUIRE(number.value() == residue);
			REQUIRE(word == "token");
		}
		REQUIRE(input.eof());
	}
	auto output_file = temporary_file();
	std::string expected;
	{
		atl::io::writer output(output_file.get());
		for (auto const residue : residues) {
			output.writeln(Modular(residue));
			expected += decimal_model(residue) + '\n';
		}
	}
	REQUIRE(file_contents(output_file.get()) == expected);
}

TEST_CASE("io fuzz: allocation sweeps for construction, tokens, vectors and fixed output", "[io][fuzz][allocation]") {
	for (bool writer_mode : {false, true}) {
		fuzz::allocation_sweep([] { return std::make_unique<IoSweepState>(); }, [&](auto &state) {
			if (writer_mode) state->output.emplace(state->file.get());
			else state->input.emplace(state->file.get()); }, [&](auto &state, bool failed) {
			if (writer_mode) REQUIRE(state->output.has_value() == !failed);
			else REQUIRE(state->input.has_value() == !failed); });
	}
	std::string const word(2 * io_capacity + 9, 'k');
	fuzz::allocation_sweep([&] {
		auto state = std::make_unique<IoSweepState>();
		fill_file(state->file.get(), word + " 17");
		state->input.emplace(state->file.get());
		return state; }, [](auto &state) {
		auto local = state->input->read_token();
		state->text = std::move(local); }, [&](auto &state, bool failed) {
		REQUIRE(state->text == (failed ? "unchanged" : word));
		// Token allocation failure may consume input; destroy, rewind, retry.
		state->input.reset();
		std::rewind(state->file.get());
		state->input.emplace(state->file.get());
		REQUIRE(state->input->read_token() == word);
		REQUIRE(state->input->template read<int>() == 17); });
	fuzz::allocation_sweep([] {
		auto state = std::make_unique<IoSweepState>();
		fill_file(state->file.get(), "1 2 3 4 5");
		state->input.emplace(state->file.get());
		return state; }, [](auto &state) {
		auto local = state->input->template read_n<int>(7);
		state->numbers = std::move(local); }, [](auto &state, bool failed) { REQUIRE(state->numbers == (failed ? std::vector<int>{99} : std::vector<int>{1, 2, 3, 4, 5, 0, 0})); });
	std::vector<std::string> const words{std::string(80, 'a'), std::string(90, 'b'), std::string(100, 'c')};
	fuzz::allocation_sweep([&] {
		auto state = std::make_unique<IoSweepState>();
		fill_file(state->file.get(), words[0] + ' ' + words[1] + ' ' + words[2]);
		state->input.emplace(state->file.get());
		return state; }, [&](auto &state) {
		auto local = state->input->template read_n<std::string>(words.size());
		state->tokens = std::move(local); }, [&](auto const &state, bool failed) { REQUIRE(state->tokens == (failed ? std::vector<std::string>{"unchanged"} : words)); });
	[]<typename Floating = double>() {
		if constexpr (atl::io::detail::charconv_floating<Floating>) {
			std::string const numeric_token = "1.2345678901234567890123456789";
			Floating model{};
			auto const parsed = std::from_chars(numeric_token.data(), numeric_token.data() + numeric_token.size(), model);
			REQUIRE(parsed.ec == std::errc{});
			fuzz::allocation_sweep([&] {
				auto state = std::make_unique<IoSweepState>();
				fill_file(state->file.get(), numeric_token);
				state->input.emplace(state->file.get());
				return state; }, [](auto &state) { state->real = state->input->template read_float<Floating>(); }, [&](auto const &state, bool failed) { REQUIRE(state->real == (failed ? Floating(-17) : model)); });
			std::string const expected = "1.25" + std::string(4094, '0');
			fuzz::allocation_sweep([] {
				auto state = std::make_unique<IoSweepState>();
				state->output.emplace(state->file.get());
				return state; }, [](auto &state) { state->output->put_fixed(Floating(1.25), 4096); }, [&](auto &state, bool failed) {
				state->output.reset();
				REQUIRE(file_contents(state->file.get()) == (failed ? "" : expected)); });
		}
	}();
}
