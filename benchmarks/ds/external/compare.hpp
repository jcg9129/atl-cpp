/** @file
 * @brief Common-operation comparisons, checked before timing, with per-row peak memory.
 */
#pragma once
#include <catch2/catch.hpp>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include "../../memory.hpp"
#include "ds.hpp"

namespace ds_bench {
	template<typename Tree>
	struct atl_map {
		Tree tree;

		explicit atl_map(Tree data) : tree(std::move(data)) {}

		void assign(int key, value v) { tree.insert_or_assign(key, v); }

		bool erase(int key) { return tree.erase(key); }

		value find(int key) {
			auto p = tree.find(key);
			return p ? *p : 0;
		}

		std::size_t size() const { return tree.size(); }

		std::size_t rank(int key) { return tree.rank(key); }

		value select(std::size_t index) {
			auto entry = tree.kth(index);
			return value(entry.key) + entry.value;
		}

		value fold(int lo, int hi) { return tree.fold(lo, hi); }

		template<typename Visit>
		void visit(Visit fn) const { tree.for_each(fn); }
	};

	// Small independent oracle: deliberately linear rank/select/sum walks are
	// confined to correctness checks and never become benchmark contenders.
	struct reference_map {
		std::map<int, value> tree;

		void assign(int key, value v) { tree.insert_or_assign(key, v); }

		bool erase(int key) { return tree.erase(key) != 0; }

		value find(int key) const {
			auto it = tree.find(key);
			return it == tree.end() ? 0 : it->second;
		}

		std::size_t size() const { return tree.size(); }

		std::size_t rank(int key) const { return std::size_t(std::distance(tree.begin(), tree.lower_bound(key))); }

		value select(std::size_t index) const {
			auto it = std::next(tree.begin(), std::ptrdiff_t(index));
			return value(it->first) + it->second;
		}

		value fold(int lo, int hi) const {
			value result = 0;
			for (auto it = tree.lower_bound(lo); it != tree.end() && it->first < hi; ++it) result += it->second;
			return result;
		}

		template<typename Visit>
		void visit(Visit fn) const {
			for (auto const &[key, v] : tree) fn(key, v);
		}
	};

	template<map_workload Work, typename Basic, typename Fold>
	void check_map_edges() {
		auto ops = make_operations(512, 19);
		for (auto &o : ops) {
			o.x %= 17;
			o.y %= 17;
		}
		// Empty queries, missing erase, overwrite, equal bounds, and key zero.
		ops.insert(ops.begin(), {{2, 0, 0, 0}, {3, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 7}, {0, 0, 0, 11}, {2, 0, 1, 0}, {3, 0, 0, 0}});
		reference_map reference;
		auto const expected = replay_map<Work>(reference, ops);
		if constexpr (Work == map_workload::sum) {
			atl_map tree(Fold(0LL, std::plus<>{}));
			REQUIRE(replay_map<Work>(tree, ops) == expected);
		} else {
			atl_map tree(Basic{});
			REQUIRE(replay_map<Work>(tree, ops) == expected);
		}
#ifdef ATL_BENCH_HAS_PBDS
		for (bool splay : {false, true}) REQUIRE(pbds_run(ops, Work, splay) == expected);
#endif
#ifdef ATL_BENCH_HAS_ABSL
		if constexpr (Work == map_workload::basic) REQUIRE(absl_run(ops) == expected);
#endif
#ifdef ATL_BENCH_HAS_INTRUSIVE
		if constexpr (Work == map_workload::basic)
			for (auto kind : {intrusive_kind::treap, intrusive_kind::splay, intrusive_kind::avl}) REQUIRE(intrusive_run(ops, kind) == expected);
#endif
	}

	template<typename Basic, typename Fold = void>
	void map_rows() {
		check_map_edges<map_workload::basic, Basic, Fold>();
		check_map_edges<map_workload::order, Basic, Fold>();
		if constexpr (!std::is_void_v<Fold>) check_map_edges<map_workload::sum, Basic, Fold>();
		auto const ops = make_operations(400'000, 71);
		auto compare = [&]<map_workload Work>(std::string const &shape) {
			auto library = [&] {
				if constexpr (Work == map_workload::sum) {
					atl_map tree(Fold(0LL, std::plus<>{}));
					return replay_map<Work>(tree, ops);
				} else {
					atl_map tree(Basic{});
					return replay_map<Work>(tree, ops);
				}
			};
			auto const expected = library();
			atl_bench::measure("library -- common " + shape, library);
#ifdef ATL_BENCH_HAS_PBDS
			for (bool splay : {false, true}) {
				auto run = [&] { return pbds_run(ops, Work, splay); };
				REQUIRE(run() == expected);
				atl_bench::measure(std::string(splay ? "pb_ds splay tree" : "pb_ds rb tree") + (Work == map_workload::sum ? " (custom sum update) -- " : " (no aggregate) -- ") + shape + pbds_version(), run, true);
			}
#endif
#ifdef ATL_BENCH_HAS_INTRUSIVE
			if constexpr (Work == map_workload::basic) {
				for (auto kind : {intrusive_kind::treap, intrusive_kind::splay, intrusive_kind::avl}) {
					auto run = [&] { return intrusive_run(ops, kind); };
					REQUIRE(run() == expected);
					auto name = kind == intrusive_kind::treap ? "treap_set" : kind == intrusive_kind::splay ? "splay_set"
																											: "avl_set";
					atl_bench::measure("Boost.Intrusive " + std::string(name) + " (no aggregate) -- " + shape + intrusive_version(), run, true);
				}
			}
#endif
#ifdef ATL_BENCH_HAS_ABSL
			if constexpr (Work == map_workload::basic) {
				auto run = [&] { return absl_run(ops); };
				REQUIRE(run() == expected);
				atl_bench::measure("absl::btree_map (no rank/select/range sum) -- " + shape + absl_version(), run, true);
			}
#endif
			// Also consume the reference when every external library is disabled.
			REQUIRE(library() == expected);
		};
		compare.template operator()<map_workload::basic>("insert/erase/find");
		compare.template operator()<map_workload::order>("insert/erase/rank/select");
		if constexpr (!std::is_void_v<Fold>) compare.template operator()<map_workload::sum>("insert/erase/range sum");
	}

	template<typename Tree>
	struct atl_sequence {
		Tree tree;

		explicit atl_sequence(std::vector<value> const &initial) : tree(initial) {}

		explicit atl_sequence(Tree data) : tree(std::move(data)) {}

		std::size_t size() const { return tree.size(); }

		void insert(std::size_t pos, value v) { tree.insert(pos, v); }

		void erase(std::size_t pos) { tree.erase(pos); }

		value at(std::size_t pos) { return tree.at(pos); }

		atl_sequence split(std::size_t pos) { return atl_sequence(tree.split(pos)); }

		void concat(atl_sequence &&other) { tree.concat(std::move(other.tree)); }

		template<typename Visit>
		void visit(Visit fn) const { tree.for_each(fn); }
	};

	struct reference_sequence {
		std::vector<value> values;

		std::size_t size() const { return values.size(); }

		void insert(std::size_t pos, value v) { values.insert(values.begin() + std::ptrdiff_t(pos), v); }

		void erase(std::size_t pos) { values.erase(values.begin() + std::ptrdiff_t(pos)); }

		value at(std::size_t pos) const { return values[pos]; }

		reference_sequence split(std::size_t pos) {
			reference_sequence result{{values.begin() + std::ptrdiff_t(pos), values.end()}};
			values.resize(pos);
			return result;
		}

		void concat(reference_sequence &&other) {
			values.insert(values.end(), other.values.begin(), other.values.end());
			other.values.clear();
		}

		template<typename Visit>
		void visit(Visit fn) const {
			for (value v : values) fn(v);
		}
	};

	template<sequence_workload Work, typename Tree>
	void check_sequence_edges() {
		auto const ops = make_operations(128, 29);
		for (std::vector<value> const &initial : {std::vector<value>{}, {7}, {2, 3, 5, 7, 11}}) {
			reference_sequence reference{initial};
			auto const expected = replay_sequence<Work>(reference, ops);
			atl_sequence<Tree> tree(initial);
			REQUIRE(replay_sequence<Work>(tree, ops) == expected);
#ifdef ATL_BENCH_HAS_ROPE
			REQUIRE(rope_run(initial, ops, Work) == expected);
#endif
		}
	}

	template<typename Tree>
	void sequence_rows() {
		check_sequence_edges<sequence_workload::edit, Tree>();
		check_sequence_edges<sequence_workload::splice, Tree>();
		std::vector<value> initial(200'000);
		for (std::size_t i = 0; i < initial.size(); ++i) initial[i] = value(i % 1000);
		auto const ops = make_operations(200'000, 91);
		auto compare = [&]<sequence_workload Work>(std::string const &shape) {
			auto library = [&] {
				atl_sequence<Tree> tree(initial);
				return replay_sequence<Work>(tree, ops);
			};
			auto const expected = library();
			atl_bench::measure("library (no aggregate/tags/reversal) -- " + shape, library);
#ifdef ATL_BENCH_HAS_ROPE
			auto run = [&] { return rope_run(initial, ops, Work); };
			REQUIRE(run() == expected);
			atl_bench::measure("GNU rope (no aggregate/tags/reversal) -- " + shape + rope_version(), run, true);
#endif
			REQUIRE(library() == expected);
		};
		compare.template operator()<sequence_workload::edit>("positional insert/erase/at");
		compare.template operator()<sequence_workload::splice>("split/concat rotations");
	}
}
