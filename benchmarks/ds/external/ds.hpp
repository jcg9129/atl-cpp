/** @file
 * @brief External adapter boundary; no third-party headers reach the benchmarks.
 */
#pragma once
#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include "workloads.hpp"

namespace ds_bench {
	checksum absl_run(std::vector<operation> const &);
	std::string absl_version();

	checksum pbds_run(std::vector<operation> const &, map_workload, bool splay);
	std::string pbds_version();
	enum class intrusive_kind { treap,
								splay,
								avl };
	checksum intrusive_run(std::vector<operation> const &, intrusive_kind);
	std::string intrusive_version();
	checksum rope_run(std::vector<value> const &, std::vector<operation> const &, sequence_workload);
	std::string rope_version();

}
