/** @file
 * @brief Persistent common-operation rows with independent small version oracles.
 */
#pragma once
#include <catch2/catch.hpp>
#include "../../memory.hpp"
#include "persistent_workloads.hpp"

namespace ds_bench {
	template<typename Tree>
	struct atl_indexed {
		Tree tree;

		explicit atl_indexed(std::vector<value> const &initial) : tree(initial) {}

		explicit atl_indexed(Tree data) : tree(std::move(data)) {}

		std::size_t size() const { return tree.size(); }

		value at(std::size_t pos) const { return tree[pos]; }

		atl_indexed push_back(value v) const { return atl_indexed(tree.push_back(v)); }

		atl_indexed set(std::size_t pos, value v) const { return atl_indexed(tree.set(pos, v)); }
	};

	template<typename Tree>
	struct atl_persistent_sequence {
		Tree tree;

		explicit atl_persistent_sequence(std::vector<value> const &initial) : tree(initial) {}

		explicit atl_persistent_sequence(Tree data) : tree(std::move(data)) {}

		std::size_t size() const { return tree.size(); }

		value at(std::size_t pos) const { return tree.at(pos); }

		atl_persistent_sequence insert(std::size_t pos, value v) const { return atl_persistent_sequence(tree.insert(pos, v)); }

		atl_persistent_sequence erase(std::size_t pos) const { return atl_persistent_sequence(tree.erase(pos)); }

		std::pair<atl_persistent_sequence, atl_persistent_sequence> split(std::size_t pos) const {
			auto halves = tree.split(pos);
			return {atl_persistent_sequence(std::move(halves.first)), atl_persistent_sequence(std::move(halves.second))};
		}

		atl_persistent_sequence concat(atl_persistent_sequence const &other) const { return atl_persistent_sequence(tree.concat(other.tree)); }
	};

	// Copies are intentionally used only for small correctness checks.
	struct reference_persistent {
		std::vector<value> values;

		explicit reference_persistent(std::vector<value> initial) : values(std::move(initial)) {}

		std::size_t size() const { return values.size(); }

		value at(std::size_t pos) const { return values[pos]; }

		reference_persistent push_back(value v) const {
			auto result = *this;
			result.values.push_back(v);
			return result;
		}

		reference_persistent set(std::size_t pos, value v) const {
			auto result = *this;
			result.values[pos] = v;
			return result;
		}

		reference_persistent insert(std::size_t pos, value v) const {
			reference_persistent result({});
			result.values.reserve(values.size() + 1);
			for (std::size_t i = 0; i <= values.size(); ++i) {
				if (i == pos) result.values.push_back(v);
				if (i < values.size()) result.values.push_back(values[i]);
			}
			return result;
		}

		reference_persistent erase(std::size_t pos) const {
			auto result = *this;
			result.values.erase(result.values.begin() + std::ptrdiff_t(pos));
			return result;
		}

		std::pair<reference_persistent, reference_persistent> split(std::size_t pos) const {
			auto middle = values.begin() + std::ptrdiff_t(pos);
			return {reference_persistent({values.begin(), middle}), reference_persistent({middle, values.end()})};
		}

		reference_persistent concat(reference_persistent const &other) const {
			auto result = *this;
			result.values.insert(result.values.end(), other.values.begin(), other.values.end());
			return result;
		}
	};

	inline std::vector<operation> persistent_edge_operations() {
		auto ops = make_operations(128, 37);
		// Exercise empty/singleton edits, both split endpoints and overwrites.
		ops.insert(ops.begin(), {{2, 0, 0, 0}, {0, 0, 0, 7}, {2, 0, 0, 0}, {2, 1, 0, 0}, {1, 0, 0, 0}, {3, 0, 0, 0}});
		return ops;
	}

	template<indexed_workload Work, typename Tree>
	void indexed_rows(std::size_t initial_size, std::size_t count) {
		auto const edge_ops = persistent_edge_operations();
		for (std::size_t const size : {0u, 1u, 5u, 31u, 32u, 33u, 1023u, 1024u, 1025u}) {
			std::vector<value> initial(size);
			for (std::size_t i = 0; i < size; ++i) initial[i] = value(i + 7);
			auto const expected = replay_indexed<Work, reference_persistent>(initial, edge_ops, true);
			REQUIRE((replay_indexed<Work, atl_indexed<Tree>>(initial, edge_ops, true) == expected));
#ifdef ATL_BENCH_HAS_IMMER
			REQUIRE(immer_indexed_run(initial, edge_ops, Work, true) == expected);
#endif
		}
		std::vector<value> initial(initial_size);
		for (std::size_t i = 0; i < initial.size(); ++i) initial[i] = value(i % 1000);
		auto const ops = make_persistent_operations(count, 113);
		auto library = [&] { return replay_indexed<Work, atl_indexed<Tree>>(initial, ops); };
		auto const expected = library();
		auto const shape = std::string(Work == indexed_workload::push ? "push_back/at" : "point set/at") + " -- retain all versions/old reads";
		atl_bench::measure("library -- common " + shape, library);
#ifdef ATL_BENCH_HAS_IMMER
		auto run = [&] { return immer_indexed_run(initial, ops, Work); };
		REQUIRE(run() == expected);
		atl_bench::measure("immer::vector (no concat/slice/positional edits) -- " + shape + immer_version(), run, true);
#endif
		REQUIRE(library() == expected);
	}

	template<typename Tree>
	void persistent_sequence_rows() {
		auto const edge_ops = persistent_edge_operations();
		for (std::vector<value> const &initial : {std::vector<value>{}, {7}, {2, 3, 5, 7, 11}}) {
			auto const expected = replay_persistent_sequence<reference_persistent>(initial, edge_ops, true);
			REQUIRE(replay_persistent_sequence<atl_persistent_sequence<Tree>>(initial, edge_ops, true) == expected);
#ifdef ATL_BENCH_HAS_IMMER
			REQUIRE(immer_sequence_run(initial, edge_ops, true) == expected);
#endif
		}
		std::vector<value> const initial(100'000, 1);
		auto const ops = make_persistent_operations(200'000, 127);
		auto library = [&] { return replay_persistent_sequence<atl_persistent_sequence<Tree>>(initial, ops); };
		auto const expected = library();
		std::string const shape = " (no aggregate/tags/reversal) -- insert/erase/split/concat/at -- retain all versions/old reads";
		atl_bench::measure("library -- common" + shape, library);
#ifdef ATL_BENCH_HAS_IMMER
		auto run = [&] { return immer_sequence_run(initial, ops); };
		REQUIRE(run() == expected);
		atl_bench::measure("immer::flex_vector" + shape + immer_version(), run, true);
#endif
		REQUIRE(library() == expected);
	}
}
