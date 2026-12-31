#include "atl_case.hpp"

// Control: operation 0 uses a prebuilt external payload, with two copies too.
#ifndef I140_PAYLOAD
#define I140_PAYLOAD 0
#endif

namespace {
	void run(unsigned nth) {
		auto const old = i140::model();
		auto const key = i140::value(9000);
		auto const payload = i140::value(777);
		auto values = i140::populate();
		std::printf("%s; initial size=4; operation=%d\n", i140::map_name, I140_PAYLOAD ? 0 : 4);
		auto operation = [&](auto &current) {
#if I140_PAYLOAD
			current.insert(key, payload);
#else
			current.insert(key, current.at(old.begin()->first));
#endif
		};
		bool const failed = i140::invoke_operation(nth, values, operation);
		i140::require(failed == (nth != 0), "first two allocations must throw");
		i140::verify(values, old, key, payload, I140_PAYLOAD ? payload : old.begin()->second, failed);
	}
}

int main(int argc, char **argv) {
	return i140::main(static_cast<unsigned>(argc), argv, "V3 original call outside Catch2", run);
}
