#include <atl/ds/persistent_vector.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <ranges>
#include <span>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"
#include "move_probe.hpp"

using atl::int64;
using atl::uint64;

namespace atl::detail {
	struct persistent_arena_test_access {
		template<typename Node>
		static std::size_t capacity(persistent_arena<Node> const &arena) {
			return arena.nodes_.capacity();
		}
	};

	struct persistent_vector_test_access {
		template<typename T, std::size_t Radix>
		static bool bounded(persistent_vector<T, Radix> const &v) {
			auto const h = v.handle_.height;
			if (h == 0) return true;
			if (h > 63 / radix_index<Radix>::bits || !v.handle_.root) return false;
			// A canonical root has at least two children. At most one node
			// per interval can lose up to Radix - 1 slots at each level.
			constexpr auto distance = rrb_tree_pool<T, Radix>::spacing;
			uint64 least = 2;
			for (std::size_t i = 0; i < h; ++i) {
				least = least * Radix - ((least + distance - 1) / distance) * (Radix - 1);
				if (least > v.size()) return false;
			}
			return least <= v.size() - v.pool_->leaves[v.handle_.tail].count;
		}

		template<typename T, std::size_t Radix>
		static bool valid(persistent_vector<T, Radix> const &v) {
			auto const &p = *v.pool_;
			auto const &handle = v.handle_;
			if (handle.tail >= p.leaves.size()) return false;
			auto const tail = p.leaves[handle.tail].count;
			if (tail > Radix || tail > v.size() || (tail == 0) != v.empty()) return false;
			if (!handle.root) return tail == v.size() && handle.height == 0;
			if (!bounded(v)) return false;
			constexpr auto distance = rrb_tree_pool<T, Radix>::spacing;
			std::vector<std::size_t> full(handle.height + 1, distance);
			// Left-to-right DFS sees consecutive siblings even across parents.
			auto check = [&](auto const &self, uint32 id, std::size_t h) -> bool {
				if (!id || id >= (h ? p.branches.size() : p.leaves.size())) return false;
				uint32 const count = h ? p.branches[id].count : p.leaves[id].count;
				if (!count || count > Radix) return false;
				if (count < Radix) {
					if (full[h] < distance - 1) return false;
					full[h] = 0;
				} else {
					++full[h];
				}
				if (!h) return !handle.is_strict || count == Radix;
				if (h == handle.height && count == 1) return false;
				auto const &nd = p.branches[id];
				uint64 const capacity = uint64(1) << (radix_index<Radix>::bits * h);
				uint64 sum = 0, slots = 0;
				bool relaxed = false;
				for (uint32 j = 0; j < count; ++j) {
					auto const child = nd.child[j];
					if (!self(self, child, h - 1)) return false;
					// The first element of a child needs the most corrections.
					if (j > sum / capacity + 2) return false;
					uint32 const n = p.subtree_size(child, h - 1);
					if (n > capacity) return false;
					if (j + 1 < count && n != capacity) relaxed = true;
					sum += n;
					if (nd.size_table[j] != sum) return false;
					slots += h == 1 ? p.leaves[child].count : p.branches[child].count;
				}
				if (count != (slots + Radix - 1) / Radix) return false;
				if (count > (sum - 1) / capacity + 1 + 2) return false;
				return nd.size == sum && nd.is_relaxed == relaxed && !(relaxed && handle.is_strict);
			};
			return check(check, handle.root, handle.height) && p.subtree_size(handle.root, handle.height) == v.size() - tail;
		}

		template<typename Vec>
		static auto node_counts(Vec const &v) {
			return std::pair{v.pool_->leaves.size(), v.pool_->branches.size()};
		}

		template<typename Vec>
		static bool unchanged_strict_prefix(Vec const &v) {
			auto &p = *v.pool_;
			auto const t = p.trie_of(v.handle_);
			auto const before = node_counts(v);
			return p.take_strict(t.root, t.height, t.size) == t.root && node_counts(v) == before;
		}

		template<typename T, std::size_t Radix>
		static bool leaf_merge_available(persistent_vector<T, Radix> const &v, uint32 i, bool grow_gap = false) {
			using pool = rrb_tree_pool<T, Radix>;
			auto &p = *v.pool_;
			auto const t = p.trie_of(v.handle_);
			atl_assert(t.height == 1);
			uint32 const width = p.branches[t.root].count;
			typename pool::partial_node const partial{0, width};
			std::span<typename pool::partial_node const> gaps{&partial, width < Radix ? 1u : 0u};
			typename pool::fringe const left{{&t.root, i ? 1u : 0u}, 1, i ? t.size - i : 0, i ? width : 0, true, i ? t.size : 0, i ? gaps : std::span<typename pool::partial_node const>{}};
			typename pool::fringe const right{{&t.root, i < t.size ? 1u : 0u}, 1, i < t.size ? i : 0, i < t.size ? width : 0, true, i < t.size ? t.size : 0, i < t.size ? gaps : std::span<typename pool::partial_node const>{}};
			typename pool::node_list result;
			auto const bridge = p.new_singleton_leaf(T(-7));
			if (grow_gap) {
				auto l = left;
				auto r = right;
				typename pool::node_list a, b;
				auto const leaf_left = p.descend(l, true, 1, pool::window, a);
				auto const leaf_right = p.descend(r, false, 1, pool::window, b);
				return p.insert_leaf_gap(leaf_left, leaf_right, bridge, result);
			}
			return p.merge_leaf_edges(left, right, bridge, result);
		}

		template<typename Vec>
		static auto arenas(Vec const &v) {
			return std::pair{&v.pool_->leaves[0], &v.pool_->branches[0]};
		}

		template<typename Vec>
		static auto capacities(Vec const &v) {
			return std::pair{atl::detail::persistent_arena_test_access::capacity(v.pool_->leaves),
							 atl::detail::persistent_arena_test_access::capacity(v.pool_->branches)};
		}

		template<typename Vec>
		static auto arena_bytes(Vec const &v) {
			auto const [leaves, branches] = capacities(v);
			return std::pair{leaves * sizeof(v.pool_->leaves[0]), branches * sizeof(v.pool_->branches[0])};
		}

		template<typename Vec>
		static auto tail_count(Vec const &v) {
			return v.pool_->leaves[v.handle_.tail].count;
		}

		template<typename Vec>
		static bool strict(Vec const &v) {
			return v.handle_.is_strict;
		}

		// Share full subtrees to exercise root growth at large radices without
		// materializing Radix^2 identical values (or retaining their history).
		template<std::size_t Radix>
		static auto full_root(std::size_t height) {
			persistent_vector<int, Radix> v;
			auto &p = *v.pool_;
			std::vector<int> values(Radix, 7);
			auto const leaf = p.new_leaf(values.data(), uint32(Radix));
			auto root = leaf;
			uint64 size = Radix;
			for (std::size_t level = 1; level <= height; ++level) {
				std::vector<uint32> children(Radix, root);
				root = p.new_branch(children.data(), uint32(Radix), level);
				size *= Radix;
			}
			atl_assert(size + Radix <= (std::numeric_limits<uint32>::max)());
			v.handle_ = p.make_handle(root, leaf, uint32(size + Radix), height);
			return v;
		}

		template<typename Vec>
		static bool shares_first_subtree(Vec const &v, Vec const &other) {
			auto const &p = *v.pool_;
			auto first = [&](Vec const &x) {
				auto id = x.handle_.root;
				for (auto h = x.handle_.height; h > 1; --h) id = p.branches[id].child[0];
				return id;
			};
			return v.pool_ == other.pool_ && v.handle_.height && other.handle_.height && first(v) == first(other);
		}

		// Make the ID collision deterministic even if surgery changes its
		// allocation order. Recreate the two layouts from the original bug.
		static auto colliding_roots() {
			using vec = persistent_vector<int, 2>;
			vec a;
			auto &p = *a.pool_;
			int const values[] = {0, 4};
			auto const root = p.new_leaf(values, 2);
			uint32 const kids[] = {p.new_singleton_leaf(5), p.new_singleton_leaf(4)};
			auto const branch = p.new_branch(kids, 2, 1);
			REQUIRE(branch == root);
			auto const tail = p.new_singleton_leaf(3);
			a.handle_ = p.make_handle(branch, tail, 3, 1, false);
			return std::pair{a, vec(a.pool_, p.make_handle(root, tail, 3, 0))};
		}
	};
}

namespace {
	using rrb = atl::detail::persistent_vector_test_access;
	constexpr int stress_steps = 100'000;

	template<typename Vec>
	void check_balance(Vec const &v, int step) {
		if (!rrb::bounded(v)) {
			CAPTURE(step, v.size());
			FAIL("RRB height exceeds the occupancy bound");
		}
		if ((step & 4095) == 0 || step + 1 == stress_steps) {
			CAPTURE(step, v.size());
			REQUIRE(rrb::valid(v));
		}
	}
}

TEST_CASE("persistent_vector: spacing bounds the search at every supported radix and height", "[persistent_vector]") {
	// Starting with k consecutive child nodes, this recurrence bounds
	// their element count after h levels. Stop at the 32-bit size limit.
	auto verify = []<std::size_t Radix>() {
		constexpr auto distance = atl::detail::rrb_tree_pool<int, Radix>::spacing;
		for (std::size_t k = 2; k <= Radix; ++k) {
			uint64 least = k;
			uint64 capacity = 1;
			for (;;) {
				least = least * Radix - ((least + distance - 1) / distance) * (Radix - 1);
				if (least > (std::numeric_limits<atl::uint32>::max)()) break;
				if (capacity > (std::numeric_limits<uint64>::max)() / Radix) return false;
				capacity *= Radix;
				if (k > (least - 1) / capacity + 1 + 2) return false;
				if (k < Radix && k > least / capacity + 2) return false;
			}
		}
		return true;
	};
	[&]<std::size_t... I>(std::index_sequence<I...>) {
		REQUIRE((verify.template operator()<(std::size_t(2) << I)>() && ...));
	}(std::make_index_sequence<16>{});
}

TEMPLATE_TEST_CASE("persistent_vector: relaxed growth shares untouched subtrees and respects reserve", "[persistent_vector]",
				   (atl::persistent_vector<int, 2>), (atl::persistent_vector<int, 4>), atl::persistent_vector<int>, (atl::persistent_vector<int, 32>)) {
	TestType original(16'384, 7);
	auto v = original.insert(12'011, -1);
	REQUIRE(rrb::shares_first_subtree(original, v));
	REQUIRE(rrb::valid(v));
	v.reserve(4096);
	auto const arenas = rrb::arenas(v);
	for (int i = 0; i < 4096; ++i) v = v.push_back(i);
	REQUIRE(rrb::arenas(v) == arenas);
	REQUIRE(rrb::valid(v));
	for (int i = 4095; i >= 0; --i) {
		REQUIRE(v.back() == i);
		v = v.pop_back();
	}
	REQUIRE(rrb::valid(v));
	REQUIRE(v[12'011] == -1);
	REQUIRE(original[12'011] == 7);
}

TEST_CASE("persistent_vector: reserve prevents arena capacity growth across tail and root boundaries", "[persistent_vector]") {
	auto verify = []<std::size_t radix>() {
		using TestType = atl::persistent_vector<int, radix>;
		auto check = [](TestType v, std::size_t pushes) {
			auto const size = v.size();
			CAPTURE(radix, size, pushes, rrb::tail_count(v), rrb::strict(v));
			v.reserve(pushes);
			auto const capacities = rrb::capacities(v);
			for (std::size_t i = 0; i < pushes; ++i) {
				v = v.push_back(int(i));
				REQUIRE(rrb::capacities(v) == capacities);
				REQUIRE(v.back() == int(i));
			}
			REQUIRE(v.size() == size + pushes);
			REQUIRE(rrb::valid(v));
		};
		// Full and partial tails, empty tries, several branch levels, and relaxed
		// front/interior cuts and joins. Every case starts with its own arena.
		for (std::size_t size : {std::size_t(0), std::size_t(2), radix - 1, radix + 1, 3 * radix, 17 * radix + 1}) {
			for (int shape = 0; shape < 4; ++shape) {
				for (std::size_t pushes : {std::size_t(0), std::size_t(1), std::size_t(33)}) {
					TestType v(size, 7);
					if (shape == 1) v = v.insert(size / 2, -1);
					if (shape == 2 && size > 1) v = v.slice(1, size - 1);
					if (shape == 3 && size > 1) v = v.slice(0, size / 2).concat(v.slice(size / 2, size));
					check(std::move(v), pushes);
				}
			}
		}
		for (std::size_t height : {std::size_t(0), std::size_t(1)}) {
			for (bool relaxed : {false, true}) {
				auto v = rrb::full_root<radix>(height);
				if (relaxed) v = v.insert(1, -1);
				check(std::move(v), radix + 2);
			}
		}
	};
	verify.template operator()<2>();
	verify.template operator()<16>();
	verify.template operator()<4096>();
}

TEST_CASE("persistent_vector: small relaxed reserves stay within the reviewer's 64 MiB budget", "[persistent_vector]") {
	using vec = atl::persistent_vector<int, 4096>;
	auto check_budget = [](vec const &v) {
		auto const [leaves, branches] = rrb::arena_bytes(v);
		// Adapt the ordinary-allocation cap to check both arena capacities:
		// any allocation by reserve is no larger than the resulting capacity.
		REQUIRE(leaves <= (std::size_t(64) << 20));
		REQUIRE(branches <= (std::size_t(64) << 20));
	};
	for (std::size_t pushes : {std::size_t(0), std::size_t(1)}) {
		auto v = vec{}.push_back(7).insert(0, 5);
		REQUIRE_FALSE(rrb::strict(v));
		REQUIRE(rrb::tail_count(v) == 1);
		auto const branches = rrb::capacities(v).second;
		v.reserve(pushes);
		REQUIRE(rrb::capacities(v).second == branches);
		check_budget(v);
		auto const capacities = rrb::capacities(v);
		if (pushes) {
			v = v.push_back(9);
			REQUIRE(v.size() == 3);
			REQUIRE(v.back() == 9);
			REQUIRE(rrb::capacities(v) == capacities);
		}
	}
	// A genuine spill also must not reserve an entire redistribution window.
	auto v = vec(8191, 7).insert(0, 5).push_back(8);
	REQUIRE_FALSE(rrb::strict(v));
	REQUIRE(rrb::tail_count(v) == 4096);
	v.reserve(1);
	check_budget(v);
	auto const capacities = rrb::capacities(v);
	v = v.push_back(9);
	REQUIRE(v.size() == 8194);
	REQUIRE(v.back() == 9);
	REQUIRE(rrb::capacities(v) == capacities);
	REQUIRE(rrb::valid(v));
}

TEST_CASE("persistent_vector: a branch ID can also name a different leaf", "[persistent_vector]") {
	using vec = atl::persistent_vector<int, 2>;
	auto const one = vec{}.push_back(0);
	auto v = one;
	for (int i = 1; i <= 6; ++i) v = v.insert(0, i);
	auto const a = v.slice(1, 4);
	auto b = one.concat(v.slice(2, 7)).slice(0, 3);
	for (int i = 0; i < 14; ++i) b = b.set(0, 0);
	REQUIRE(std::ranges::equal(a, std::vector{5, 4, 3}));
	REQUIRE(std::ranges::equal(b, std::vector{0, 4, 3}));
	REQUIRE_FALSE(a == b);

	auto const [x, y] = rrb::colliding_roots();
	REQUIRE(x == a);
	REQUIRE(y == b);
	REQUIRE_FALSE(x == y);
}

TEMPLATE_TEST_CASE("persistent_vector: repeated insertion keeps logarithmic height", "[persistent_vector]",
				   (atl::persistent_vector<int, 2>), atl::persistent_vector<int>) {
	TestType v;
	SECTION("front, including the 68th and 258th inserts") {
		for (int i = 0; i < stress_steps; ++i) {
			v = v.insert(0, i);
			check_balance(v, i);
			if (i == 67 || i == 257)
				for (int j = 0; j <= i; ++j) REQUIRE(v[std::size_t(j)] == i - j);
		}
		REQUIRE(std::ranges::equal(v, std::views::iota(0, stress_steps) | std::views::reverse));
	}
	SECTION("fixed interior position") {
		v = TestType(std::vector{1, 2, 3, 4});
		for (int i = 0; i < stress_steps; ++i) {
			v = v.insert(2, i);
			check_balance(v, i);
		}
		REQUIRE(v.slice(0, 2) == TestType(std::vector{1, 2}));
		REQUIRE(v.slice(stress_steps + 2, v.size()) == TestType(std::vector{3, 4}));
		REQUIRE(std::ranges::equal(v.slice(2, stress_steps + 2), std::views::iota(0, stress_steps) | std::views::reverse));
	}
	SECTION("random positions") {
		std::mt19937 rng(731);
		std::vector<int> ref;
		ref.reserve(stress_steps);
		for (int i = 0; i < stress_steps; ++i) {
			std::size_t const pos = rng() % (v.size() + 1);
			v = v.insert(pos, i);
			ref.insert(ref.begin() + std::ptrdiff_t(pos), i);
			check_balance(v, i);
		}
		REQUIRE(std::ranges::equal(v, ref));
	}
}

TEMPLATE_TEST_CASE("persistent_vector: adversarial concatenations preserve RRB occupancy", "[persistent_vector]",
				   (atl::persistent_vector<int, 2>), atl::persistent_vector<int>) {
	SECTION("small operands on both sides") {
		TestType v;
		auto const left = v.push_back(1).push_back(2);
		auto const right = v.push_back(3);
		for (int i = 0; i < stress_steps; ++i) {
			v = i % 2 ? left.concat(v) : v.concat(right);
			check_balance(v, i);
		}
		std::vector<int> ref;
		for (int i = 0; i < stress_steps; ++i) ref.push_back(1 + i % 2);
		ref.resize(stress_steps + stress_steps / 2, 3);
		REQUIRE(std::ranges::equal(v, ref));
		REQUIRE(left == TestType(std::vector{1, 2}));
	}
	SECTION("rotating a split point") {
		std::mt19937 rng(123);
		std::vector<int> ref(257);
		std::iota(ref.begin(), ref.end(), 0);
		TestType v(ref);
		auto const original = v;
		for (int i = 0; i < stress_steps; ++i) {
			std::size_t const k = rng() % v.size();
			auto const prefix = v.slice(0, k);
			auto const suffix = v.slice(k, v.size());
			v = suffix.concat(prefix);
			std::rotate(ref.begin(), ref.begin() + std::ptrdiff_t(k), ref.end());
			check_balance(v, i);
			if ((i & 4095) == 0) {
				REQUIRE(rrb::valid(prefix));
				REQUIRE(rrb::valid(suffix));
				REQUIRE(std::ranges::equal(v, ref));
			}
		}
		REQUIRE(std::ranges::equal(v, ref));
		REQUIRE(std::ranges::equal(original, std::views::iota(0, 257)));
	}
	SECTION("self-concat to the size limit, then start a new arena") {
		TestType v;
		for (int i = 0; i < stress_steps; ++i) {
			if (i % 31 == 0) v = TestType{}.push_back(i);
			v = v.concat(v);
			if (!rrb::bounded(v)) FAIL("self-concat exceeded the RRB height bound");
			if (i % 31 == 12) REQUIRE(rrb::valid(v));
			if (i % 31 == 30) {
				REQUIRE(v.size() == (std::size_t(1) << 31));
				REQUIRE(v[v.size() / 2] == i - 30);
				REQUIRE(v.back() == i - 30);
			}
		}
	}
}

TEMPLATE_TEST_CASE("persistent vectors: alternating at a full boundary may copy a path per pair", "[persistent_vector]",
				   (atl::detail::rrb_tree_pool<int, 2>), (atl::detail::semi_rrb_tree_pool<int, 2>)) {
	for (int k = 4; k <= 12; ++k) {
		TestType pool;
		auto v = pool.build(std::vector<int>((std::size_t(1) << k) + 2));
		auto const before = pool.branches.size();
		for (int i = 0; i < 16; ++i) {
			auto const pushed = pool.push_back(v, int(i));
			v = pool.pop_back(pushed);
			REQUIRE(pool.at(pushed, v.size) == i);
			REQUIRE(pool.at(v, v.size - 1) == 0);
		}
		REQUIRE(pool.branches.size() - before <= 16u * unsigned(k + 1));
	}
}

// Reference-checked model: random push_back/pop_back/set, verifying every
// retained version against its snapshot.
TEST_CASE("persistent_vector: full persistence, branch off any version", "[persistent_vector]") {
	auto seed = GENERATE(take(4, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);

	std::vector<atl::persistent_vector<int>> versions;
	std::vector<std::vector<int>> reference;
	std::size_t const n0 = rng() % 40;
	std::vector<int> initial(n0);
	for (auto &x : initial) x = int(rng());
	versions.emplace_back(initial);
	reference.push_back(initial);

	for (int step = 0; step < 1500; ++step) {
		std::size_t p = rng() % versions.size();
		auto base = versions[p];
		auto ref = reference[p];
		int op = rng() % 3;
		if (op == 0) {
			int v = int(rng());
			versions.push_back(base.push_back(v));
			ref.push_back(v);
		} else if (op == 1 && !ref.empty()) {
			versions.push_back(base.pop_back());
			ref.pop_back();
		} else if (!ref.empty()) {
			std::size_t i = rng() % ref.size();
			int v = int(rng());
			versions.push_back(base.set(i, v));
			ref[i] = v;
		} else
			continue;
		reference.push_back(ref);
	}
	for (std::size_t k = 0; k < versions.size(); ++k) {
		REQUIRE(versions[k].size() == reference[k].size());
		for (std::size_t i = 0; i < reference[k].size(); ++i) REQUIRE(versions[k][i] == reference[k][i]);
	}
}

TEST_CASE("semi_persistent_vector: linear history reads every past version", "[persistent_vector]") {
	auto seed = GENERATE(take(4, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);

	std::size_t const n0 = rng() % 60;
	std::vector<long long> initial(n0);
	for (auto &x : initial) x = (long long)rng();
	std::vector<atl::semi_persistent_vector<long long>> versions;
	std::vector<std::vector<long long>> reference;
	versions.emplace_back(initial);
	reference.push_back(initial);

	auto cur = versions.front();
	auto curref = initial;
	for (int step = 0; step < 2000; ++step) {
		int op = rng() % 3;
		if (op == 0) {
			long long v = (long long)rng();
			cur = cur.push_back(v);
			curref.push_back(v);
		} else if (op == 1 && !curref.empty()) {
			cur = cur.pop_back();
			curref.pop_back();
		} else if (!curref.empty()) {
			std::size_t i = rng() % curref.size();
			long long v = (long long)rng();
			cur = cur.set(i, v);
			curref[i] = v;
		} else
			continue;
		versions.push_back(cur);
		reference.push_back(curref);
	}
	for (std::size_t k = 0; k < versions.size(); ++k) {
		REQUIRE(versions[k].size() == reference[k].size());
		for (std::size_t i = 0; i < reference[k].size(); ++i) REQUIRE(versions[k][i] == reference[k][i]);
	}
}

TEMPLATE_TEST_CASE("growable vectors: bulk build == push_back, across radices", "[persistent_vector]",
				   (atl::persistent_vector<int, 2>), (atl::persistent_vector<int, 4>),
				   (atl::persistent_vector<int, 16>), (atl::persistent_vector<int, 32>),
				   (atl::semi_persistent_vector<int, 2>), (atl::semi_persistent_vector<int, 4>),
				   (atl::semi_persistent_vector<int, 16>), (atl::semi_persistent_vector<int, 32>)) {
	auto seed = GENERATE(take(2, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = GENERATE(0, 1, 15, 16, 17, 33, 260, 5000);

	std::vector<int> data(n);
	for (auto &x : data) x = int(rng());

	TestType bulk(data); // O(n) build
	TestType incremental;
	for (int x : data) incremental = incremental.push_back(x);

	REQUIRE(bulk.size() == n);
	REQUIRE(incremental.size() == n);
	for (std::size_t i = 0; i < n; ++i) {
		REQUIRE(bulk[i] == data[i]);
		REQUIRE(incremental[i] == data[i]);
	}
	if (n > 0) {
		REQUIRE(bulk.back() == data[n - 1]);
		REQUIRE(bulk.front() == data[0]);
	}
}

TEMPLATE_TEST_CASE("semi_persistent_vector: derived heights survive shrinking and revisiting", "[persistent_vector]",
				   (atl::semi_persistent_vector<int, 2>), (atl::semi_persistent_vector<int, 4>),
				   (atl::semi_persistent_vector<int, 16>), (atl::semi_persistent_vector<int, 32>)) {
	int const n = GENERATE(1, 2, 3, 15, 16, 17, 31, 32, 33, 255, 256, 257, 4095, 4096, 4097);
	TestType current;
	for (int i = 0; i < n; ++i) current = current.push_back(i);
	auto retained = current;
	for (int i = n; i > 0; --i) {
		REQUIRE(current.size() == std::size_t(i));
		CHECK(current.front() == 0);
		CHECK(current.back() == i - 1);
		CHECK(current[std::size_t(i / 2)] == i / 2);
		current = std::move(current).pop_back();
	}
	REQUIRE(current.empty());
	for (int i = 0; i < n; ++i) current = std::move(current).push_back(i + 1);
	current = std::move(current).set(std::size_t(n / 2), -1);
	for (int i = 0; i < n; ++i) {
		CHECK(retained[std::size_t(i)] == i);
		CHECK(current[std::size_t(i)] == (i == n / 2 ? -1 : i + 1));
	}
}

TEMPLATE_TEST_CASE("persistent_vector: concat / slice / insert vs std::vector, branching", "[persistent_vector]", (atl::persistent_vector<int, 2>), atl::persistent_vector<int>) {
	auto seed = GENERATE(take(6, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);

	std::vector<TestType> vs;
	std::vector<std::vector<int>> refs;
	for (int i = 0; i < 5; ++i) {
		std::size_t n = rng() % 50;
		std::vector<int> r(n);
		for (auto &x : r) x = int(rng());
		vs.emplace_back(r);
		refs.push_back(r);
	}

	for (int step = 0; step < 1500; ++step) {
		std::size_t p = rng() % vs.size();
		auto base = vs[p];
		auto ref = refs[p];
		switch (rng() % 6) {
		case 0: { // concat with another version
			std::size_t q = rng() % vs.size();
			vs.push_back(base.concat(vs[q]));
			ref.insert(ref.end(), refs[q].begin(), refs[q].end());
			break;
		}
		case 1: { // slice
			std::size_t from = rng() % (ref.size() + 1), to = rng() % (ref.size() + 1);
			if (from > to) std::swap(from, to);
			vs.push_back(base.slice(from, to));
			ref = std::vector<int>(ref.begin() + from, ref.begin() + to);
			break;
		}
		case 2: { // insert
			std::size_t i = rng() % (ref.size() + 1);
			int x = int(rng());
			vs.push_back(base.insert(i, x));
			ref.insert(ref.begin() + i, x);
			break;
		}
		case 3: { // push_back
			int x = int(rng());
			vs.push_back(base.push_back(x));
			ref.push_back(x);
			break;
		}
		case 4: {
			if (ref.empty()) continue;
			std::size_t const i = std::size_t(rng()) % ref.size();
			ref[i] = int(rng());
			vs.push_back(base.set(i, ref[i]));
			break;
		}
		default: // pop_back
			if (ref.empty()) continue;
			vs.push_back(base.pop_back());
			ref.pop_back();
			break;
		}
		refs.push_back(ref);
	}

	for (std::size_t k = 0; k < vs.size(); ++k) {
		REQUIRE(vs[k].size() == refs[k].size());
		for (std::size_t i = 0; i < refs[k].size(); ++i) REQUIRE(vs[k][i] == refs[k][i]);
		REQUIRE(std::ranges::equal(vs[k], refs[k])); // iteration over relaxed (concat/slice) tries too
		REQUIRE(vs[k] == TestType(refs[k]));
		REQUIRE(rrb::valid(vs[k]));
	}
}

TEMPLATE_TEST_CASE("persistent_vector: isolated leaf joins and nearby partials select both repair paths", "[persistent_vector][rrb]",
				   (atl::persistent_vector<int, 2>), (atl::persistent_vector<int, 4>), atl::persistent_vector<int>) {
	constexpr std::size_t radix = []<typename T, std::size_t Radix>(atl::persistent_vector<T, Radix> *) { return Radix; }(static_cast<TestType *>(nullptr));
	std::vector<int> data(radix * radix + radix);
	std::iota(data.begin(), data.end(), 0);
	TestType const base(data);
	REQUIRE(rrb::unchanged_strict_prefix(base));
	auto check = [](TestType const &v, std::vector<int> const &model) {
		REQUIRE(rrb::bounded(v));
		REQUIRE(rrb::valid(v));
		REQUIRE(v.size() == model.size());
		REQUIRE(std::ranges::equal(v, model));
		for (std::size_t i = 0; i < model.size(); ++i) REQUIRE(v[i] == model[i]);
	};
	for (std::size_t i : {std::size_t(0), std::size_t(1), radix, radix * radix - 1}) {
		CAPTURE(radix, i);
		REQUIRE(rrb::leaf_merge_available(base, atl::uint32(i)));
		REQUIRE_FALSE(rrb::leaf_merge_available(base, atl::uint32(i), true));
		auto model = data;
		model.insert(model.begin() + std::ptrdiff_t(i), -7);
		check(base.insert(i, -7), model);
	}

	// The partial first leaf is too close to a new partial in the next
	// leaf. Repair must reuse the existing gap or redistribute the window.
	auto const shifted = base.slice(1, base.size());
	REQUIRE_FALSE(rrb::leaf_merge_available(shifted, atl::uint32(radix)));
	std::vector<int> model(data.begin() + 1, data.end());
	model.insert(model.begin() + std::ptrdiff_t(radix), -7);
	check(shifted.insert(radix, -7), model);

	// Exercise a gap before and after the insertion point, insertion into
	// the gap itself, and cuts exactly on either side of a leaf boundary.
	std::vector<int> smaller(data.begin(), data.begin() + std::ptrdiff_t(radix * radix));
	auto const middle_gap = TestType(smaller).insert(1, -10);
	smaller.insert(smaller.begin() + 1, -10);
	for (bool use_middle : {false, true}) {
		auto const &source = use_middle ? middle_gap : shifted;
		auto const source_model = use_middle ? smaller : std::vector<int>(data.begin() + 1, data.end());
		std::size_t const trie_size = source.size() - rrb::tail_count(source);
		for (std::size_t i = 0; i <= trie_size; ++i) {
			CAPTURE(radix, use_middle, i);
			REQUIRE(rrb::leaf_merge_available(source, atl::uint32(i), true));
			auto expected = source_model;
			expected.insert(expected.begin() + std::ptrdiff_t(i), -7);
			check(source.insert(i, -7), expected);
		}
		check(source, source_model);
	}

	// Spilling a full tail must preserve partial trie leaves as well as
	// full ones. Reserve promises that only the new tail is allocated.
	auto v = shifted;
	v.reserve(radix + 1);
	auto const arenas = rrb::arenas(v);
	auto const before = rrb::node_counts(v);
	v = v.push_back(-8);
	REQUIRE(rrb::node_counts(v).first == before.first + 1);
	REQUIRE(rrb::arenas(v) == arenas);
	model.assign(data.begin() + 1, data.end());
	model.push_back(-8);
	check(v, model);
	check(base, data);
}

TEMPLATE_TEST_CASE("persistent_vector: strict slice paths and boundary redistribution compose", "[persistent_vector]",
				   (atl::persistent_vector<int, 2>), (atl::persistent_vector<int, 4>), atl::persistent_vector<int>, (atl::persistent_vector<int, 64>)) {
	constexpr std::size_t radix = []<typename T, std::size_t Radix>(atl::persistent_vector<T, Radix> *) { return Radix; }(static_cast<TestType *>(nullptr));
	std::vector<int> data(8195);
	std::iota(data.begin(), data.end(), 0);
	TestType const base(data);
	auto check = [](TestType const &v, std::vector<int> const &model) {
		REQUIRE(v.size() == model.size());
		REQUIRE(rrb::bounded(v));
		REQUIRE(rrb::valid(v));
		REQUIRE(std::ranges::equal(v, model));
		for (std::size_t i = 0; i < model.size(); ++i) REQUIRE(v[i] == model[i]);
	};

	// Prefix cuts keep strict append available, including cuts within a leaf
	// and exactly at leaf or branch boundaries. Moving the left edge then
	// brings partial nodes together and exercises the general repair path.
	for (std::size_t to : {radix, radix + 1, radix * radix, radix * radix + radix / 2, data.size() - 1}) {
		auto const prefix = base.slice(0, to);
		REQUIRE(rrb::strict(prefix));
		check(prefix, std::vector<int>(data.begin(), data.begin() + std::ptrdiff_t(to)));
		auto const shifted = prefix.slice(1, to);
		check(shifted, std::vector<int>(data.begin() + 1, data.begin() + std::ptrdiff_t(to)));
		auto const joined = shifted.concat(prefix);
		std::vector<int> model(data.begin() + 1, data.begin() + std::ptrdiff_t(to));
		model.insert(model.end(), data.begin(), data.begin() + std::ptrdiff_t(to));
		check(joined, model);
	}

	std::mt19937_64 rng(0x51ce);
	auto v = base;
	auto model = data;
	for (int step = 0; step < 1000; ++step) {
		CAPTURE(step, radix);
		if (step % 17 == 0) {
			v = base;
			model = data;
		}
		switch (rng() % 3) {
		case 0: {
			std::size_t const from = rng() % (model.size() / 4 + 1);
			std::size_t const to = model.size() - rng() % (model.size() / 4 + 1);
			v = v.slice(from, to);
			model = std::vector<int>(model.begin() + std::ptrdiff_t(from), model.begin() + std::ptrdiff_t(to));
			break;
		}
		case 1: {
			std::size_t const from = rng() % (data.size() - 129);
			std::size_t const to = from + 1 + rng() % 129;
			v = v.concat(base.slice(from, to));
			model.insert(model.end(), data.begin() + std::ptrdiff_t(from), data.begin() + std::ptrdiff_t(to));
			break;
		}
		default: {
			std::size_t const pos = rng() % (model.size() + 1);
			v = v.insert(pos, -step);
			model.insert(model.begin() + std::ptrdiff_t(pos), -step);
			break;
		}
		}
		check(v, model);
	}
	check(base, data);
}

TEST_CASE("persistent_vector: concat across independent arenas", "[persistent_vector]") {
	atl::persistent_vector<int> a(std::vector<int>{1, 2, 3});
	atl::persistent_vector<int> b(std::vector<int>{4, 5}); // different arena
	auto c = a.concat(b);
	REQUIRE(c.size() == 5);
	int expected[] = {1, 2, 3, 4, 5};
	for (std::size_t i = 0; i < 5; ++i) REQUIRE(c[i] == expected[i]);
	REQUIRE(a.size() == 3); // operands untouched
	REQUIRE(b.size() == 2);
}

TEST_CASE("persistent_vector: value copy shares the arena, versions independent", "[persistent_vector]") {
	atl::persistent_vector<int> a(std::vector<int>{1, 2, 3});
	auto b = a.push_back(4);
	auto c = b.set(0, 99);
	REQUIRE(a.size() == 3);
	REQUIRE(b.size() == 4);
	REQUIRE(c.size() == 4);
	REQUIRE(a[0] == 1);
	REQUIRE(b[3] == 4);
	REQUIRE(c[0] == 99);
	REQUIRE(b[0] == 1);
	auto d = c.pop_back().pop_back();
	REQUIRE(d.size() == 2);
	REQUIRE(d.back() == 2);
}

TEMPLATE_TEST_CASE("vector set/push_back move the passed value, never copy it", "[persistent_vector]",
				   atl::persistent_vector<atl_test::move_probe>, atl::semi_persistent_vector<atl_test::move_probe>) {
	using atl_test::move_probe;
	std::vector<move_probe> initial;
	for (int i = 0; i < 100; ++i) initial.emplace_back(i);

	{ // set moves into its slot
		TestType a(initial);
		move_probe::reset();
		auto b = a.set(50, move_probe(move_probe::sentinel));
		REQUIRE(b[50].v == move_probe::sentinel);
		REQUIRE(move_probe::sentinel_copies == 0);
		REQUIRE(move_probe::sentinel_moves >= 1);
	}
	{ // push_back moves into the tail (fresh instance: semi extends only the newest)
		TestType a(initial);
		move_probe::reset();
		auto b = a.push_back(move_probe(move_probe::sentinel));
		REQUIRE(b.back().v == move_probe::sentinel);
		REQUIRE(move_probe::sentinel_copies == 0);
		REQUIRE(move_probe::sentinel_moves >= 1);
	}
	{ // emplace_back constructs in place, never copies the value
		TestType a(initial);
		move_probe::reset();
		auto b = a.emplace_back(move_probe::sentinel);
		REQUIRE(b.back().v == move_probe::sentinel);
		REQUIRE(move_probe::sentinel_copies == 0);
	}
}

TEMPLATE_TEST_CASE("growable vectors: rvalue range build elides the per-element copy", "[persistent_vector]",
				   atl::persistent_vector<atl_test::move_probe>, atl::semi_persistent_vector<atl_test::move_probe>) {
	using atl_test::move_probe;
	// Arena-internal copies (e.g. pulling the tail leaf) happen either way; an
	// rvalue range must eliminate exactly the one-copy-per-element of the input.
	std::vector<move_probe> vals(100, move_probe(move_probe::sentinel));
	move_probe::reset();
	TestType copied(vals);
	auto const lvalue_copies = move_probe::sentinel_copies;

	move_probe::reset();
	TestType moved(std::move(vals));
	REQUIRE(lvalue_copies - move_probe::sentinel_copies == 100);
	REQUIRE(moved[42].v == move_probe::sentinel);
}

TEST_CASE("persistent_vector: deep-tree insert-anywhere (shift regression)", "[persistent_vector]") {
	// This workload used to grow past height 8 and overflow a 32-bit shift.
	// Check interior edits of an already large, initially strict trie.
	constexpr std::size_t n = 1u << 20;
	std::mt19937_64 rng(42);
	std::vector<int64> ref(n);
	for (std::size_t i = 0; i < n; ++i) ref[i] = int64(i);
	atl::persistent_vector<int64> v(ref);
	for (int op = 0; op < 1500; ++op) {
		std::size_t const i = std::size_t(rng()) % (ref.size() + 1);
		int64 const x = int64(10'000'000 + op);
		v = v.insert(i, x);
		ref.insert(ref.begin() + long(i), x);
		REQUIRE(v.size() == ref.size());
		REQUIRE(v[i] == x);
		if (op % 250 == 0)
			for (int probe = 0; probe < 100; ++probe) {
				std::size_t const j = std::size_t(rng()) % ref.size();
				REQUIRE(v[j] == ref[j]);
			}
	}
	for (std::size_t j = 0; j < ref.size(); j += 997) REQUIRE(v[j] == ref[j]);
}

TEST_CASE("persistent_vector: the 32-bit size limit is asserted, not wrapped", "[persistent_vector]") {
	// regression: v = v.concat(v) doubles the size in O(log n) nodes, and the
	// 32nd doubling of a single element wrapped the size to 0 silently
	atl::persistent_vector<int> v(std::vector<int>{1});
	for (int doubling = 0; doubling < 31; ++doubling) v = v.concat(v);
	REQUIRE(v.size() == (std::size_t(1) << 31));
	REQUIRE(v[0] == 1);
	REQUIRE(v[(std::size_t(1) << 31) - 1] == 1);
	REQUIRE(atl_test::aborts([&] { (void)v.concat(v); }));

	auto const n = v.size();
	auto const full = v.concat(v.slice(1, n)).set(n, -1);
	REQUIRE(full.size() == (std::numeric_limits<atl::uint32>::max)());
	REQUIRE(rrb::bounded(full));
	auto const edited = full.pop_back().insert(n, 2);
	REQUIRE(edited.size() == full.size());
	REQUIRE(std::ranges::equal(edited.slice(n - 1, n + 3), std::vector{1, 2, -1, 1}));
	REQUIRE(full[n] == -1);
	REQUIRE(full.back() == 1);
}

TEST_CASE("persistent_vector: iteration, equality and reserve", "[persistent_vector]") {
	static_assert(std::forward_iterator<atl::persistent_vector<int>::iterator>);
	atl::persistent_vector<int> empty;
	REQUIRE(empty.begin() == empty.end());
	atl::persistent_vector<int, 4> v;
	v.reserve(1000);
	for (int i = 0; i < 1000; ++i) v = v.push_back(i);
	REQUIRE(std::ranges::equal(v, std::views::iota(0, 1000)));
	auto const w = v.set(500, -1);
	REQUIRE_FALSE(v == w);
	REQUIRE(v == v.set(500, -1).set(500, 500)); // same elements, different nodes
	REQUIRE_FALSE(v == v.pop_back());
	REQUIRE(*std::ranges::find(w, -1) == -1);
}

TEMPLATE_TEST_CASE("growable vectors: an rvalue span is copied, leaving the source intact", "[persistent_vector]",
				   atl::persistent_vector<atl_test::move_probe>, atl::semi_persistent_vector<atl_test::move_probe>) {
	using atl_test::move_probe;
	std::vector<move_probe> vals(40, move_probe(move_probe::sentinel));
	TestType from_span{std::span<move_probe>(vals)};
	REQUIRE(std::ranges::all_of(vals, [](move_probe const &p) { return p.v == move_probe::sentinel; }));
	REQUIRE(from_span[39].v == move_probe::sentinel);
}

TEST_CASE("persistent_vector: rvalue overloads match the lvalue ones and leave other versions intact", "[persistent_vector]") {
	using vec = atl::persistent_vector<int>;
	static_assert(requires { static_cast<vec (vec::*)(int) const &>(&vec::push_back); });
	static_assert(requires { static_cast<vec (vec::*)(int) &&>(&vec::push_back); });
	static_assert(requires { static_cast<vec (vec::*)() const &>(&vec::pop_back); });
	static_assert(requires { static_cast<vec (vec::*)() &&>(&vec::pop_back); });
	static_assert(requires { static_cast<vec (vec::*)(std::size_t, int) const &>(&vec::set); });
	static_assert(requires { static_cast<vec (vec::*)(std::size_t, int) &&>(&vec::set); });
	static_assert(requires { static_cast<vec (vec::*)(std::size_t, int) const &>(&vec::insert); });
	static_assert(requires { static_cast<vec (vec::*)(std::size_t, int) &&>(&vec::insert); });
	static_assert(requires { static_cast<vec (vec::*)(std::size_t, std::size_t) const &>(&vec::slice); });
	static_assert(requires { static_cast<vec (vec::*)(std::size_t, std::size_t) &&>(&vec::slice); });
	static_assert(requires { static_cast<vec (vec::*)(vec const &) const &>(&vec::concat); });
	static_assert(requires { static_cast<vec (vec::*)(vec const &) &&>(&vec::concat); });
	static_assert(requires(vec v) { { std::move(v).emplace_back(1) } -> std::same_as<vec>; });
	static_assert(requires(vec v) { { std::move(v).emplace(0, 1) } -> std::same_as<vec>; });

	auto seed = GENERATE(take(6, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	auto same = [](vec const &v, std::vector<int> const &ref) {
		return v.size() == ref.size() && std::ranges::equal(v, ref);
	};
	vec moved, copied;
	std::vector<int> ref;
	std::vector<std::pair<vec, std::vector<int>>> kept; // share moved's pool; must stay intact
	for (int step = 0; step < 1200; ++step) {
		if (rng() % 40 == 0) kept.emplace_back(moved, ref);
		int v = int(rng());
		switch (ref.empty() ? rng() % 3 * 3 : rng() % 9) {
		case 0:
			moved = std::move(moved).push_back(v);
			copied = copied.push_back(v);
			ref.push_back(v);
			break;
		case 3:
			moved = std::move(moved).emplace_back(v);
			copied = copied.emplace_back(v);
			ref.push_back(v);
			break;
		case 6: {
			std::size_t i = rng() % (ref.size() + 1);
			moved = std::move(moved).insert(i, v);
			copied = copied.insert(i, v);
			ref.insert(ref.begin() + long(i), v);
			break;
		}
		case 1:
			moved = std::move(moved).pop_back();
			copied = copied.pop_back();
			ref.pop_back();
			break;
		case 2: {
			std::size_t i = rng() % ref.size();
			moved = std::move(moved).set(i, v);
			copied = copied.set(i, v);
			ref[i] = v;
			break;
		}
		case 4: {
			std::size_t i = rng() % (ref.size() + 1);
			moved = std::move(moved).emplace(i, v);
			copied = copied.emplace(i, v);
			ref.insert(ref.begin() + long(i), v);
			break;
		}
		case 5: {
			std::size_t from = rng() % (ref.size() + 1), to = from + rng() % (ref.size() - from + 1);
			moved = std::move(moved).slice(from, to);
			copied = copied.slice(from, to);
			ref = std::vector<int>(ref.begin() + long(from), ref.begin() + long(to));
			break;
		}
		default: // concat a kept (shared-pool) version, or ourselves
			if (!kept.empty() && rng() % 2 && ref.size() + kept.back().second.size() < 2000) {
				auto const &[other, other_ref] = kept[rng() % kept.size()];
				moved = std::move(moved).concat(other);
				copied = copied.concat(other);
				ref.insert(ref.end(), other_ref.begin(), other_ref.end());
			} else if (ref.size() < 500) {
				std::vector<int> twice = ref;
				twice.insert(twice.end(), ref.begin(), ref.end());
				moved = std::move(moved).concat(moved);
				copied = copied.concat(copied);
				ref = std::move(twice);
			}
		}
		REQUIRE(same(moved, ref));
		REQUIRE(same(copied, ref));
	}
	for (auto const &[w, r] : kept) REQUIRE(same(w, r));
}

TEST_CASE("persistent_vector: a moved-from vector can be assigned to and destroyed", "[persistent_vector]") {
	atl::persistent_vector<int> a = atl::persistent_vector<int>().push_back(1);
	auto b = std::move(a).push_back(2);
	a = b; // assignment into a moved-from object
	REQUIRE(a.size() == 2);
	auto c = std::move(a).slice(0, 1);
	REQUIRE(c.size() == 1);
	REQUIRE(b.size() == 2);
}

TEST_CASE("semi_persistent_vector: rvalue overloads match the lvalue ones and keep past versions readable", "[persistent_vector]") {
	using vec = atl::semi_persistent_vector<int>;
	static_assert(requires { static_cast<vec (vec::*)(int) const &>(&vec::push_back); });
	static_assert(requires { static_cast<vec (vec::*)(int) &&>(&vec::push_back); });
	static_assert(requires { static_cast<vec (vec::*)() const &>(&vec::pop_back); });
	static_assert(requires { static_cast<vec (vec::*)() &&>(&vec::pop_back); });
	static_assert(requires { static_cast<vec (vec::*)(std::size_t, int) const &>(&vec::set); });
	static_assert(requires { static_cast<vec (vec::*)(std::size_t, int) &&>(&vec::set); });
	static_assert(requires(vec v) { { std::move(v).emplace_back(1) } -> std::same_as<vec>; });

	auto seed = GENERATE(take(6, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	auto same = [](vec const &v, std::vector<int> const &ref) {
		if (v.size() != ref.size()) return false;
		for (std::size_t i = 0; i < ref.size(); ++i)
			if (v[i] != ref[i]) return false;
		return true;
	};
	vec moved, copied;
	std::vector<int> ref;
	std::vector<std::pair<vec, std::vector<int>>> kept;
	for (int step = 0; step < 1200; ++step) {
		if (rng() % 40 == 0) kept.emplace_back(moved, ref);
		int v = int(rng());
		switch (ref.empty() ? 0 : rng() % 4) {
		case 0:
			moved = std::move(moved).push_back(v);
			copied = copied.push_back(v);
			ref.push_back(v);
			break;
		case 1:
			moved = std::move(moved).emplace_back(v);
			copied = copied.emplace_back(v);
			ref.push_back(v);
			break;
		case 2:
			moved = std::move(moved).pop_back();
			copied = copied.pop_back();
			ref.pop_back();
			break;
		default: {
			std::size_t i = rng() % ref.size();
			moved = std::move(moved).set(i, v);
			copied = copied.set(i, v);
			ref[i] = v;
		}
		}
		REQUIRE(same(moved, ref));
		REQUIRE(same(copied, ref));
	}
	for (auto const &[w, r] : kept) REQUIRE(same(w, r));
	vec a = vec().push_back(1);
	auto b = std::move(a).push_back(2);
	a = b; // assign into a moved-from vector
	REQUIRE(a.size() == 2);
}

TEST_CASE("persistent_vector: every slice of a tree needing two locate corrections", "[persistent_vector][rrb]") {
	using vector = atl::persistent_vector<int, 4>;
	std::vector<int> data(190);
	std::iota(data.begin(), data.end(), 0);
	vector const base(data);
	auto const prefix = base.slice(0, 189);
	auto const rotated = base.slice(189, 190).concat(prefix);
	// Root child sizes become [61, 125, 126, 190] at height 3: index 126 starts at
	// child 126 >> 6 == 1 and needs both corrections.
	auto const v = rotated.insert(126, -1).push_back(-2).push_back(-3);

	auto before = data;
	std::rotate(before.begin(), before.end() - 1, before.end());
	auto model = before;
	model.insert(model.begin() + 126, -1);
	model.push_back(-2);
	model.push_back(-3);

	auto const same = [](vector const &got, std::span<int const> want) {
		if (got.size() != want.size() || !std::ranges::equal(got, want)) return false;
		for (std::size_t i = 0; i < want.size(); ++i)
			if (got[i] != want[i]) return false;
		return true;
	};
	std::span<int const> const expected(model);
	REQUIRE(same(v, expected));
	for (std::size_t i = 0; i <= model.size(); ++i)
		for (std::size_t j = i; j <= model.size(); ++j) REQUIRE(same(v.slice(i, j), expected.subspan(i, j - i)));
	CHECK(same(base, data));
	CHECK(same(prefix, std::span<int const>(data).first(189)));
	CHECK(same(rotated, before));
}

TEST_CASE("persistent_vector: large elements slice and concat without a stack workspace", "[persistent_vector][rrb]") {
	struct big {
		std::array<int, 64> payload{}; ///< 256 bytes: over the leaf-merge workspace bound, small enough for a 1 MiB stack.
		bool operator==(big const &) const = default;
	};

	std::vector<big> model(33);
	for (std::size_t i = 0; i < model.size(); ++i) model[i].payload[i] = int(i) + 1;
	atl::persistent_vector<big> const v(model);
	auto const s = v.slice(1, 33);
	REQUIRE(s.size() == 32);
	for (std::size_t i = 0; i < s.size(); ++i) CHECK(s[i] == model[i + 1]);
	auto const joined = s.concat(v.slice(0, 1));
	REQUIRE(joined.size() == 33);
	CHECK(joined[32] == model[0]);
	CHECK(joined[0] == model[1]);
}
