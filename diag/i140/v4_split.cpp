#include "atl_case.hpp"

// 0: explicit local copy; 1: explicit temporary; 2: prebound const reference.
#ifndef I140_SPLIT
#define I140_SPLIT 0
#endif

namespace {
	void run(unsigned nth) {
		auto const old = i140::model();
		auto const key = i140::value(9000);
		auto const payload = i140::value(777);
		auto values = i140::populate();
		std::printf("%s; split=%d (0 local, 1 temporary, 2 reference)\n", i140::map_name, I140_SPLIT);
		auto operation = [&](auto &current) {
#if I140_SPLIT == 0
			auto v = current.at(old.begin()->first);
			std::puts("local copy constructed; calling insert");
			current.insert(key, std::move(v));
#elif I140_SPLIT == 1
			current.insert(key, std::string(current.at(old.begin()->first)));
#else
			auto const &v = current.at(old.begin()->first);
			std::puts("reference bound; calling insert");
			current.insert(key, v);
#endif
		};
		bool const failed = i140::invoke_operation(nth, values, operation);
		i140::require(failed == (nth != 0), "first two allocations must throw");
		i140::verify(values, old, key, payload, old.begin()->second, failed);
	}
}

int main(int argc, char **argv) {
	return i140::main(static_cast<unsigned>(argc), argv, "V4 split call", run);
}
