#include <map>
#include "support.hpp"

// I140_V1: 0 = free function, 1 = class-template member, 2 = std::map source.
#ifndef I140_V1
#define I140_V1 0
#endif

namespace {
	bool entered = false;

	[[maybe_unused]] I140_NOINLINE void accept(std::string key, std::string payload) {
		entered = true;
		std::puts("callee entered (free)");
		i140::require(key.size() == 52 && key.compare(0, 4, "9000") == 0 && payload.size() == 51, "callee arguments");
	}

	template<typename Key, typename Value>
	struct holder {
		Value stored = i140::value(100);

		I140_NOINLINE Value const &at(Key const &) const {
			std::puts("at() returning reference to holder element");
			return stored;
		}

		I140_NOINLINE void insert(Key key, Value payload) {
			entered = true;
			std::puts("callee entered (class-template member)");
			i140::require(key.size() == 52 && payload == stored, "callee arguments");
		}
	};

	[[maybe_unused]] I140_NOINLINE std::string const &read(std::map<std::string, std::string> const &values, std::string const &key) {
		std::puts("read() returning reference to std::map element");
		return values.at(key);
	}

	void run(unsigned nth) {
		std::printf("V1 shape=%d (0 free, 1 member, 2 std::map)\n", I140_V1);
		auto const key = i140::value(9000);
		auto const old_key = i140::value(0);
		holder<std::string, std::string> values;
		std::map<std::string, std::string> old{{old_key, i140::value(100)}};
		bool const failed = i140::fails_on(nth, [&] {
#if I140_V1 == 0
			accept(key, values.at(old_key));
#elif I140_V1 == 1
			values.insert(key, values.at(old_key));
#else
			accept(key, read(old, old.begin()->first));
#endif
		});
		i140::require(failed == (nth != 0), "expected argument copy to fail");
		i140::require(entered == !failed, "callee must not run on argument-copy failure");
		i140::require(values.stored == i140::value(100) && old.at(old_key) == values.stored, "source unchanged");
		std::puts("source verified; destroying containers");
	}
}

int main(int argc, char **argv) {
	return i140::main(static_cast<unsigned>(argc), argv, "V1 no atl", run);
}
