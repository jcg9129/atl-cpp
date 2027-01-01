#include <atl/experimental/graph/long_path_depth_dp.hpp>
#include <atl/graph/long_path_decomposition.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <random>
#include <ranges>
#include <span>
#include <utility>
#include <vector>
#include "../fuzz_support.hpp"
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace ex = atl::experimental;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using atl::int64;
	using gf::V;

	struct depth_totals {
		int64 count = 0, sum = 0;
		bool operator==(depth_totals const &) const = default;
	};

	/** @brief Independent subtree walks over adjacency and the BFS reference parent array. */
	std::vector<std::vector<depth_totals>> brute(gf::Rows const &rows, gf::tree_model const &model, std::vector<int64> const &values) {
		std::vector<std::vector<depth_totals>> result(rows.size());
		for (V v = 0; v < rows.size(); ++v) {
			std::vector<std::pair<V, V>> queue{{v, 0}};
			for (std::size_t i = 0; i < queue.size(); ++i) {
				auto const [u, d] = queue[i];
				result[v].resize((std::max)(result[v].size(), std::size_t(d) + 1));
				++result[v][d].count;
				result[v][d].sum += values[u];
				for (V child : rows[u])
					if (model.parent[child] == u) queue.emplace_back(child, d + 1);
			}
		}
		return result;
	}

	template<std::integral Count>
	void check_counts(g::long_path_decomposition const &tree, std::vector<std::vector<depth_totals>> const &expected) {
		Count const poison = Count(-37);
		std::vector<Count> buffer(tree.size(), poison);
		std::vector<std::vector<Count>> saved(tree.size());
		std::vector<V> best(tree.size(), g::none), init_count(tree.size()), finish_count(tree.size()), merge_count(tree.size());
		std::vector<V> answers(tree.size());
		// Every (v,d), including a depth beyond the subtree, is an offline query.
		std::vector<std::vector<Count>> query_answers(tree.size(), std::vector<Count>(tree.size() + 1));
		std::vector<int> stage(tree.size());
		std::size_t merged_entries = 0, expected_merges = 0;
		std::size_t mode = 0;
		ex::depth_dp(tree, std::span(buffer), [&](V v, V child, std::span<Count> a) {
				REQUIRE(++init_count[v] == 1);
				REQUIRE(stage[v] == 0);
				stage[v] = 1;
				REQUIRE(a.data() == buffer.data() + tree.slot(v));
				REQUIRE(a.size() == expected[v].size());
				REQUIRE(a[0] == poison);
				REQUIRE(child == tree.long_child(v));
				for (V u = 0; u < tree.size(); ++u)
					if (tree.parent(u) == v) REQUIRE(stage[u] == 2);
				if (child != g::none) {
					REQUIRE(tree.slot(child) == tree.slot(v) + 1);
					REQUIRE(std::ranges::equal(a.subspan(1), saved[child]));
				} else REQUIRE(a.size() == 1);
				a[0] = 1;
				mode = child != g::none && a[best[child] + 1] > 1 ? best[child] + 1 : 0; }, [&](V v, V child, std::span<Count> a, std::span<Count const> c) {
				REQUIRE(stage[v] == 1);
				REQUIRE(stage[child] == 2);
				REQUIRE(tree.parent(child) == v);
				REQUIRE(child != tree.long_child(v));
				REQUIRE(++merge_count[child] == 1);
				REQUIRE(c.data() == buffer.data() + tree.slot(child));
				REQUIRE(c.size() == tree.height(child));
				REQUIRE(std::ranges::equal(c, saved[child]));
				REQUIRE(tree.slot(v) + a.size() <= tree.slot(child));
				merged_entries += c.size();
				for (std::size_t d = 0; d < c.size(); ++d) {
					a[d + 1] += c[d];
					std::size_t const candidate = d + 1;
					if (a[candidate] > a[mode] || (a[candidate] == a[mode] && candidate < mode)) mode = candidate;
				} }, [&](V v, std::span<Count> a) {
				REQUIRE(stage[v] == 1);
				REQUIRE(++finish_count[v] == 1);
				stage[v] = 2;
				saved[v].assign(a.begin(), a.end());
				best[v] = V(mode);
				answers[v] = V(mode);
				for (std::size_t d = 0; d <= tree.size(); ++d) query_answers[v][d] = d < a.size() ? a[d] : 0; });
		for (V v = 0; v < tree.size(); ++v) {
			REQUIRE(init_count[v] == 1);
			REQUIRE(finish_count[v] == 1);
			bool const is_short = tree.parent(v) != g::none && tree.long_child(tree.parent(v)) != v;
			REQUIRE(merge_count[v] == V(is_short));
			expected_merges += std::size_t(is_short);
			V expected_mode = 0;
			for (V d = 1; d < expected[v].size(); ++d)
				if (expected[v][d].count > expected[v][expected_mode].count) expected_mode = d;
			REQUIRE(answers[v] == expected_mode);
			for (std::size_t d = 0; d <= tree.size(); ++d)
				REQUIRE(query_answers[v][d] == (d < expected[v].size() ? Count(expected[v][d].count) : Count(0)));
		}
		REQUIRE(merged_entries <= tree.size());
		REQUIRE(std::ranges::count(merge_count, V(1)) == std::ptrdiff_t(expected_merges));
	}

	void check_sums(g::long_path_decomposition const &tree, std::vector<int64> const &values, std::vector<std::vector<depth_totals>> const &expected) {
		std::vector<int64> buffer(tree.size(), -999), answers(tree.size());
		ex::depth_dp(tree, std::span(buffer), [&](V v, V, std::span<int64> a) { a[0] = values[v]; }, [](V, V, std::span<int64> a, std::span<int64 const> c) {
				for (std::size_t d = 0; d < c.size(); ++d) a[d + 1] += c[d]; }, [&](V v, std::span<int64> a) { answers[v] = a.size() > 3 ? a[3] : 0; });
		for (V v = 0; v < tree.size(); ++v) REQUIRE(answers[v] == (expected[v].size() > 3 ? expected[v][3].sum : 0));

		// A non-scalar user state with both fields merged independently.
		std::vector<depth_totals> states(tree.size());
		ex::depth_dp(tree, std::span(states), [&](V v, V, std::span<depth_totals> a) { a[0] = {1, values[v]}; }, [](V, V, std::span<depth_totals> a, std::span<depth_totals const> c) {
				for (std::size_t d = 0; d < c.size(); ++d) {
					a[d + 1].count += c[d].count;
					a[d + 1].sum += c[d].sum;
				} }, [&](V v, std::span<depth_totals> a) { REQUIRE(std::ranges::equal(a, expected[v])); });
	}

	void check(g::long_path_decomposition const &tree, gf::Rows const &rows, gf::tree_model const &model, std::vector<int64> const &values) {
		auto const expected = brute(rows, model, values);
		check_counts<atl::uint32>(tree, expected);
		check_counts<int64>(tree, expected);
		check_sums(tree, values, expected);
	}

	void exercise(gf::Rows const &rows, V chosen, std::vector<int64> const &values) {
		gf::tree_model const model(rows, chosen), rootless(rows);
		check(g::long_path_decomposition(rows, chosen), rows, model, values);
		check(g::long_path_decomposition(model.parent), rows, model, values);
		check(g::long_path_decomposition(rows), rows, rootless, values);
	}
}

TEST_CASE("depth DP: singleton, path, star and forest", "[graph][long_path_depth_dp]") {
	exercise(gf::Rows(1), 0, {7});
	exercise({{1}, {0, 2}, {1, 3}, {2, 4}, {3}}, 0, {0, -1, 9, -7, 3});
	exercise({{1, 2, 3, 4}, {0}, {0}, {0}, {0}}, 0, {-9, 1, -2, 3, 0});
	exercise({{1, 2}, {0, 3}, {0}, {1}, {5}, {4}, {}}, 3, {0, 1, -2, 3, -4, 5, 6});
}

TEST_CASE("depth DP fuzz: histograms, dominant depth and signed weighted levels", "[graph][fuzz][long_path_depth_dp]") {
	f::sequence([](auto &random, auto step) {
		auto rows = gf::shaped_tree(random, step, 35);
		if (step % 4 == 0) rows = gf::tree_forest(std::move(rows), random);
		std::vector<int64> values(rows.size());
		for (auto &value : values) value = int64(random() % 20000000001ULL) - 10000000000LL;
		exercise(rows, V(random() % rows.size()), values);
	},
				400);
}

TEST_CASE("depth DP: deep path and wide star allocate nothing", "[graph][long_path_depth_dp][allocation]") {
	constexpr V n = 65537;
	for (bool is_path : {true, false}) {
		std::vector<V> parents(n, g::none);
		for (V v = 1; v < n; ++v) parents[v] = is_path ? v - 1 : 0;
		g::long_path_decomposition const tree(parents);
		std::vector<int64> buffer(n), third_level(n);
		V inits = 0, merges = 0, finishes = 0;
		auto init = [&](V, V, std::span<int64> a) { ++inits; a[0] = 1; };
		auto merge = [&](V, V, std::span<int64> a, std::span<int64 const> c) {
			++merges;
			for (std::size_t d = 0; d < c.size(); ++d) a[d + 1] += c[d];
		};
		int64 root_children = 0;
		auto finish = [&](V v, std::span<int64> a) {
			++finishes;
			third_level[v] = a.size() > 3 ? a[3] : 0;
			if (v == 0) root_children = a.size() > 1 ? a[1] : 0;
		};
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { ex::depth_dp(tree, std::span(buffer), init, merge, finish); }));
		REQUIRE(inits == n);
		REQUIRE(finishes == n);
		REQUIRE(merges == (is_path ? 0 : n - 2));
		for (V v = 0; v < n; ++v) REQUIRE(third_level[v] == (is_path && v + 3 < n ? 1 : 0));
		REQUIRE(root_children == (is_path ? 1 : n - 1));
	}
}

namespace depth_dp_callback_checks {
	using span = std::span<int>;
	using const_span = std::span<int const>;
	// Callbacks that take the driver's actual argument categories, and ones that cannot.
	inline constexpr auto init_by_const_ref = [](V const &, V const &, span const &) {};
	inline constexpr auto init_by_rvalue_child = [](V, V &&, span) {};
	inline constexpr auto by_const_ref = [](V const &, span const &) {};
	inline constexpr auto by_rvalue = [](V &&, span) {};
	inline constexpr auto by_rvalue_span = [](V, span &&) {};
	inline constexpr auto init_by_mutable_ref = [](V const &, V &, span const &) {};
	inline constexpr auto merge_by_const_ref = [](V const &, V const &, span const &, const_span &&) {};
	inline constexpr auto merge_by_rvalue_id = [](V &&, V, span, const_span) {};
	inline constexpr auto merge_by_lvalue_child_span = [](V, V, span, const_span &) {};
	static_assert(ex::detail::depth_dp_init_callback<decltype(init_by_const_ref), int>);
	static_assert(!ex::detail::depth_dp_init_callback<decltype(init_by_rvalue_child), int>);
	static_assert(!ex::detail::depth_dp_init_callback<decltype(init_by_mutable_ref), int>);
	static_assert(ex::detail::depth_dp_vertex_callback<decltype(by_const_ref), int>);
	static_assert(!ex::detail::depth_dp_vertex_callback<decltype(by_rvalue), int>);
	static_assert(!ex::detail::depth_dp_vertex_callback<decltype(by_rvalue_span), int>);
	static_assert(ex::detail::depth_dp_merge_callback<decltype(merge_by_const_ref), int>);
	static_assert(!ex::detail::depth_dp_merge_callback<decltype(merge_by_rvalue_id), int>);
	static_assert(!ex::detail::depth_dp_merge_callback<decltype(merge_by_lvalue_child_span), int>);

	/** @brief Noncopyable callback with an lvalue-only call operator: the driver must borrow it. */
	struct counter {
		int calls = 0;
		counter() = default;
		counter(counter const &) = delete;
		counter &operator=(counter const &) = delete;

		void operator()(V v, V, span a) & { (*this)(v, a); }

		void operator()(V, span a) & {
			++calls;
			a[0] = 1;
		}
	};

	/** @brief Temporary-only roles: callable as lvalues, never as rvalues, never copied. */
	struct lvalue_only {
		lvalue_only() = default;
		lvalue_only(lvalue_only const &) = delete;
		lvalue_only &operator=(lvalue_only const &) = delete;

		void operator()(V, V, span a) & { a[0] = 1; }

		void operator()(V, V, span a, const_span c) & {
			for (std::size_t d = 0; d < c.size(); ++d) a[d + 1] += c[d];
		}

		void operator()(V, span) & {}

		void operator()(auto &&...) && = delete;
	};
}

TEST_CASE("depth DP: callbacks are borrowed lvalues", "[graph][long_path_depth_dp]") {
	using namespace depth_dp_callback_checks;
	g::long_path_decomposition const tree(std::vector<V>{g::none, 0, 0, 1});
	std::vector<int> buffer(tree.size());
	counter init, finish;
	ex::depth_dp(tree, std::span(buffer), init, [](V, V, span a, const_span c) {
		for (std::size_t d = 0; d < c.size(); ++d) a[d + 1] += c[d]; }, finish);
	REQUIRE(init.calls == 4);
	REQUIRE(finish.calls == 4);
	ex::depth_dp(tree, std::span(buffer), init_by_const_ref, merge_by_const_ref, by_const_ref);
	// Temporaries are borrowed and invoked as lvalues in every role.
	ex::depth_dp(tree, std::span(buffer), lvalue_only{}, lvalue_only{}, lvalue_only{});
	REQUIRE(buffer[tree.slot(0)] == 1);
	// Exact argument categories the driver passes.
	auto exact_init = [](auto &&v, auto &&child, auto &&a) {
		static_assert(std::same_as<decltype(v), V const &>);
		static_assert(std::same_as<decltype(child), V const &>);
		static_assert(std::same_as<decltype(a), span const &>);
		a[0] = 1;
	};
	auto exact_merge = [](auto &&v, auto &&child, auto &&a, auto &&c) {
		static_assert(std::same_as<decltype(v), V const &>);
		static_assert(std::same_as<decltype(child), V const &>);
		static_assert(std::same_as<decltype(a), span const &>);
		static_assert(std::same_as<decltype(c), const_span &&>);
		for (std::size_t d = 0; d < c.size(); ++d) a[d + 1] += c[d];
	};
	auto exact_finish = [](auto &&v, auto &&a) {
		static_assert(std::same_as<decltype(v), V const &>);
		static_assert(std::same_as<decltype(a), span const &>);
	};
	ex::depth_dp(tree, std::span(buffer), exact_init, exact_merge, exact_finish);
	REQUIRE(buffer[tree.slot(0)] == 1);
}

TEST_CASE("depth DP: moved-from index invokes no callbacks", "[graph][long_path_depth_dp]") {
	g::long_path_decomposition tree(std::array<V, 1>{g::none});
	g::long_path_decomposition const moved(std::move(tree));
	REQUIRE(moved.size() == 1);
	REQUIRE(tree.size() == 0);
	int calls = 0;
	auto unexpected = [&](auto const &...) { ++calls; };
	ex::depth_dp(tree, std::span<int>{}, unexpected, unexpected, unexpected);
	REQUIRE(calls == 0);
}
