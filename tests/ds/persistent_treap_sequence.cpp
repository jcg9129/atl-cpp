#include <atl/ds/persistent_treap_sequence.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <bit>
#include <catch2/catch.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <ranges>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

using atl::uint64;
using ll = long long;

namespace atl::detail {
	struct persistent_treap_sequence_test_access {
		template<typename Tree>
		static int height(Tree const &tree) {
			return tree.pool_->height(tree.root_);
		}

		// All children are published before their parents. Checking the new
		// arena suffix covers both split results, even with extensive sharing,
		// without traversing every occurrence in a saturated tree.
		template<typename Tree>
		static bool valid(Tree const &tree, std::size_t first = 1) {
			auto const &pool = *tree.pool_;
			auto const &nodes = pool.nodes;
			if (tree.root_ >= nodes.size() || nodes[0].height != 0 || nodes[0].size != 0) return false;
			for (std::size_t i = first; i < nodes.size(); ++i) {
				auto const &nd = nodes[uint32(i)];
				if (nd.left >= i || nd.right >= i) return false;
				auto const &l = nodes[nd.left];
				auto const &r = nodes[nd.right];
				if (std::abs(int(l.height) - int(r.height)) > 1) return false;
				if (nd.height != 1 + (std::max)(l.height, r.height)) return false;
				uint64 const total = uint64(l.size) + 1 + r.size;
				if (nd.size != (std::min)(total, uint64(Tree::saturated))) return false;
				if constexpr (Tree::has_op) {
					auto const aggregate = [&](uint32 child) {
						if constexpr (Tree::has_tags)
							return pool.mapping(nd.tag, nodes[child].aggregate);
						else
							return nodes[child].aggregate;
					};
					if (nd.aggregate != pool.op(pool.op(aggregate(nd.left), nd.value), aggregate(nd.right))) return false;
				}
			}
			return true;
		}

		// Older nodes cannot point into the new suffix. Walk only that suffix
		// backwards to check that a successful edit published no dead nodes.
		template<typename Tree>
		static bool reachable(std::vector<Tree> const &versions, std::size_t first) {
			auto const &nodes = versions.back().pool_->nodes;
			std::vector<bool> marked(nodes.size() - first);
			for (auto const &tree : versions)
				if (tree.root_ >= first) marked[tree.root_ - first] = true;
			for (std::size_t i = nodes.size(); i-- > first;) {
				if (!marked[i - first]) return false;
				auto const &nd = nodes[uint32(i)];
				if (nd.left >= first) marked[nd.left - first] = true;
				if (nd.right >= first) marked[nd.right - first] = true;
			}
			return true;
		}
	};
}

namespace {
	using avl = atl::detail::persistent_treap_sequence_test_access;

	template<typename Tree>
	bool bounded_height(Tree const &tree, uint64 logical_size) {
		return avl::height(tree) <= 1.45 * std::log2(double(logical_size) + 2.0) + 2.0;
	}

	template<typename Tree>
	bool bounded_height(Tree const &tree) {
		return bounded_height(tree, tree.size());
	}
}

TEST_CASE("persistent_treap_sequence: version DAG vs brute force", "[persistent_treap_sequence]") {
	auto seed = GENERATE(take(4, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	constexpr ll mod = 1'000'003;

	struct node {
		ll s, w;

		bool operator==(node const &) const = default;
	};

	struct aff {
		ll a, b;
	};

	auto op = [](node const &x, node const &y) { return node{(x.s + y.s) % mod, x.w + y.w}; };
	auto mp = [](aff const &f, node const &s) { return node{(f.a * s.s + f.b * s.w) % mod, s.w}; };
	auto cp = [](aff const &f, aff const &g) { return aff{f.a * g.a % mod, (f.a * g.b + f.b) % mod}; };

	std::vector<node> init;
	std::vector<ll> base;
	for (int i = 0; i < 40; ++i) {
		ll const v = ll(rng() % mod);
		base.push_back(v);
		init.push_back({v, 1});
	}
	using tree = decltype(atl::persistent_treap_sequence(init, node{0, 0}, aff{1, 0}, op, mp, cp));
	std::vector<tree> vs{atl::persistent_treap_sequence(init, node{0, 0}, aff{1, 0}, op, mp, cp)};
	std::vector<std::vector<ll>> refs{base};

	for (int step = 0; step < 300; ++step) {
		std::size_t const k = rng() % vs.size();
		auto const before = vs[k].arena_size();
		auto const &ref = refs[k];
		switch (rng() % 6) {
		case 0: {
			std::size_t const i = rng() % (ref.size() + 1);
			ll const v = ll(rng() % mod);
			vs.push_back(vs[k].insert(i, {v, 1}));
			refs.push_back(ref);
			refs.back().insert(refs.back().begin() + long(i), v);
			break;
		}
		case 1:
			if (!ref.empty()) {
				std::size_t const i = rng() % ref.size();
				vs.push_back(vs[k].erase(i));
				refs.push_back(ref);
				refs.back().erase(refs.back().begin() + long(i));
			}
			break;
		case 2: {
			std::size_t const l = rng() % (ref.size() + 1), r = l + rng() % (ref.size() - l + 1);
			aff const f{1 + ll(rng() % (mod - 1)), ll(rng() % mod)};
			vs.push_back(vs[k].apply(l, r, f));
			refs.push_back(ref);
			for (std::size_t j = l; j < r; ++j) refs.back()[j] = (f.a * refs.back()[j] + f.b) % mod;
			break;
		}
		case 3: { // split one version, concat with another — versions interact
			std::size_t const k2 = rng() % vs.size();
			std::size_t const i = rng() % (ref.size() + 1);
			auto const [a, b] = vs[k].split(i);
			vs.push_back(a.concat(vs[k2]));
			std::vector<ll> want(refs[k].begin(), refs[k].begin() + long(i));
			want.insert(want.end(), refs[k2].begin(), refs[k2].end());
			refs.push_back(std::move(want));
			break;
		}
		case 4:
			if (!ref.empty()) {
				std::size_t const i = rng() % ref.size();
				ll const v = ll(rng() % mod);
				vs.push_back(vs[k].set(i, {v, 1}));
				refs.push_back(ref);
				refs.back()[i] = v;
			}
			break;
		default: {
			if (!ref.empty()) {
				std::size_t const i = rng() % ref.size();
				REQUIRE(vs[k].at(i).s == ref[i]);
			}
			std::size_t const l = rng() % (ref.size() + 1), r = l + rng() % (ref.size() - l + 1);
			ll want = 0;
			for (std::size_t j = l; j < r; ++j) want = (want + ref[j]) % mod;
			REQUIRE(vs[k].fold(l, r).s == want);
		}
		}
		REQUIRE(avl::valid(vs.back(), before));
		REQUIRE(bounded_height(vs.back()));
	}
	for (std::size_t k = 0; k < vs.size(); ++k) { // every version intact at the end
		REQUIRE(vs[k].size() == refs[k].size());
		ll want = 0;
		for (ll const x : refs[k]) want = (want + x) % mod;
		REQUIRE(vs[k].fold().s == want);
		// for_each composes pending tags in order; compacted keeps the elements
		std::vector<ll> seen;
		vs[k].for_each([&](node const &x) { seen.push_back(x.s); });
		REQUIRE(seen == refs[k]);
		auto const compact = vs[k].compacted();
		REQUIRE(avl::valid(compact));
		REQUIRE(compact.arena_size() == refs[k].size() + 1);
		REQUIRE(compact.fold().s == want);
		for (std::size_t i = 0; i < refs[k].size(); i += 7) REQUIRE(compact.at(i).s == refs[k][i]);
	}
}

TEST_CASE("persistent_treap_sequence: plain and fold tiers, handle semantics", "[persistent_treap_sequence]") {
	atl::persistent_treap_sequence a(std::vector<int>{1, 2, 3});
	auto b = a.insert(1, 9); // 1 9 2 3
	REQUIRE(a.size() == 3);	 // old version untouched
	REQUIRE(b.at(1) == 9);
	REQUIRE(a.at(1) == 2);
	auto c = b; // O(1) handle copy: same version
	REQUIRE(c.at(1) == 9);

	atl::persistent_treap_sequence s(std::vector<ll>{1, 2, 3, 4}, ll(0), std::plus<>{});
	REQUIRE(s.fold(1, 3) == 5);
	REQUIRE(s.fold() == 10);
	auto s2 = s.push_back(5).push_front(0);
	REQUIRE(s2.fold() == 15);
	REQUIRE(s.fold() == 10);
	auto const [l, r] = s2.split(3);
	REQUIRE(l.size() == 3);
	REQUIRE(r.size() == 3);
	REQUIRE(l.concat(r).fold() == s2.fold());
}

TEST_CASE("persistent_treap_sequence: structural end-splits under self-concat", "[persistent_treap_sequence]") {
	auto seed = GENERATE(take(4, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	// end-splits use no size arithmetic, so they stay exact when logical sizes
	// saturate; here we verify them against a reference at verifiable sizes,
	// with heavy self-concat aliasing.
	std::vector<ll> ref{ll(rng() % 100)};
	atl::persistent_treap_sequence cur(std::vector<ll>(ref), ll(0), std::plus<>{});
	for (int step = 0; step < 200; ++step) {
		auto const before = cur.arena_size();
		switch (rng() % 3) {
		case 0:
			if (ref.size() < (1u << 12)) { // self-concat: doubles, shares every node
				cur = cur.concat(cur);
				auto const copy = ref;
				ref.insert(ref.end(), copy.begin(), copy.end());
			}
			break;
		case 1:
			if (ref.size() >= 2) {
				auto const [first, rest] = cur.split_first();
				REQUIRE(first.size() == 1);
				REQUIRE(first.fold() == ref.front());
				REQUIRE(rest.fold() == std::accumulate(ref.begin() + 1, ref.end(), ll(0)));
				cur = rest;
				ref.erase(ref.begin());
			}
			break;
		default:
			if (ref.size() >= 2) {
				auto const [rest, last] = cur.split_last();
				REQUIRE(last.size() == 1);
				REQUIRE(last.fold() == ref.back());
				REQUIRE(rest.fold() == std::accumulate(ref.begin(), ref.end() - 1, ll(0)));
				cur = rest;
				ref.pop_back();
			}
		}
		REQUIRE(avl::valid(cur, before));
		REQUIRE(bounded_height(cur));
		REQUIRE(cur.fold() == std::accumulate(ref.begin(), ref.end(), ll(0)));
	}
}

TEST_CASE("persistent_treap_sequence: saturated joins and end splits cost O(height)", "[persistent_treap_sequence]") {
	// All ones keep the logical size observable modulo 2^64, even when
	// the true length exceeds the range of the stored size and the fold.
	auto const add = [](uint64 a, uint64 b) { return a + b; };
	atl::persistent_treap_sequence base(std::vector<uint64>(8, 1), uint64(0), add);

	auto a = base;
	uint64 sa = 8;
	for (int i = 0; i < 40; ++i) { // 8 * 2^40 > 2^32: saturated
		a = a.concat(a);
		sa *= 2;
	}
	REQUIRE(a.fold() == sa);
	auto b = a;
	uint64 sb = sa;

	std::mt19937_64 rng(1);
	for (int i = 0; i < 2000; ++i) {
		auto const before = a.arena_size();
		int const h = (std::max)(avl::height(a), avl::height(b));
		switch (rng() % 6) {
		case 0:
			a = a.concat(b), sa += sb;
			break;
		case 1:
			b = b.concat(a), sb += sa;
			break;
		case 2:
			a = a.concat(a), sa *= 2;
			break;
		case 3:
			b = base.concat(b), sb += 8;
			break;
		case 4: {
			auto const [first, rest] = a.split_first();
			REQUIRE(first.fold() == 1);
			a = rest;
			sa -= 1;
			break;
		}
		default: {
			auto const [rest, last] = b.split_last();
			REQUIRE(last.fold() == 1);
			b = rest;
			sb -= 1;
		}
		}
		REQUIRE(a.arena_size() - before <= 4 * std::size_t(h) + 4);
		REQUIRE(avl::valid(a, before));
		REQUIRE(avl::height(a) <= h + 1);
		REQUIRE(avl::height(b) <= h + 1);
		REQUIRE(a.fold() == sa);
		REQUIRE(b.fold() == sb);
	}
	REQUIRE(avl::height(a) > 255);
}

TEST_CASE("persistent_treap_sequence: tags tier with equality-comparable F", "[persistent_treap_sequence]") {
	auto seed = GENERATE(take(4, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	constexpr ll mod = 1'000'003;

	struct node {
		ll s, w;

		bool operator==(node const &) const = default;
	};

	// A comparable tag enables the identity-skip fast paths in push and apply.
	struct aff {
		ll a, b;

		bool operator==(aff const &) const = default;
	};

	auto op = [](node const &x, node const &y) { return node{(x.s + y.s) % mod, x.w + y.w}; };
	auto mp = [](aff const &f, node const &s) { return node{(f.a * s.s + f.b * s.w) % mod, s.w}; };
	auto cp = [](aff const &f, aff const &g) { return aff{f.a * g.a % mod, (f.a * g.b + f.b) % mod}; };

	std::vector<node> init;
	std::vector<ll> base;
	for (int i = 0; i < 32; ++i) {
		ll const v = ll(rng() % mod);
		base.push_back(v);
		init.push_back({v, 1});
	}
	std::vector vs{atl::persistent_treap_sequence(init, node{0, 0}, aff{1, 0}, op, mp, cp)};
	std::vector<std::vector<ll>> refs{base};

	for (int step = 0; step < 300; ++step) {
		std::size_t const k = rng() % vs.size();
		auto const before = vs[k].arena_size();
		auto const &ref = refs[k];
		switch (rng() % 5) {
		case 0: {
			std::size_t const l = rng() % (ref.size() + 1), r = l + rng() % (ref.size() - l + 1);
			aff const f{1 + ll(rng() % (mod - 1)), ll(rng() % mod)};
			vs.push_back(vs[k].apply(l, r, f));
			refs.push_back(ref);
			for (std::size_t j = l; j < r; ++j) refs.back()[j] = (f.a * refs.back()[j] + f.b) % mod;
			break;
		}
		case 1: { // cross-version range copy: split both, stitch
			std::size_t const k2 = rng() % vs.size();
			std::size_t const n2 = (std::min)(ref.size(), refs[k2].size());
			std::size_t const l = rng() % (n2 + 1), r = l + rng() % (n2 - l + 1);
			auto const [kl, kmr] = vs[k].split(l);
			auto const [sl, smr] = vs[k2].split(l);
			auto const [sm, sr] = smr.split(r - l);
			vs.push_back(kl.concat(sm).concat(kmr.split(r - l).second));
			refs.push_back(ref);
			for (std::size_t j = l; j < r; ++j) refs.back()[j] = refs[k2][j];
			break;
		}
		case 2:
			if (!ref.empty()) {
				auto const [first, rest] = vs[k].split_first();
				REQUIRE(first.at(0).s == ref.front());
				vs.push_back(rest);
				refs.emplace_back(ref.begin() + 1, ref.end());
			}
			break;
		case 3:
			if (!ref.empty()) {
				auto const [rest, last] = vs[k].split_last();
				REQUIRE(last.at(0).s == ref.back());
				vs.push_back(rest);
				refs.emplace_back(ref.begin(), ref.end() - 1);
			}
			break;
		default: {
			if (!ref.empty()) {
				std::size_t const i = rng() % ref.size();
				REQUIRE(vs[k].at(i).s == ref[i]);
			}
			std::size_t const l = rng() % (ref.size() + 1), r = l + rng() % (ref.size() - l + 1);
			ll want = 0;
			for (std::size_t j = l; j < r; ++j) want = (want + ref[j]) % mod;
			REQUIRE(vs[k].fold(l, r).s == want);
		}
		}
		REQUIRE(avl::valid(vs.back(), before));
		REQUIRE(bounded_height(vs.back()));
	}
	for (std::size_t k = 0; k < vs.size(); ++k) {
		REQUIRE(vs[k].size() == refs[k].size());
		ll want = 0;
		for (ll const x : refs[k]) want = (want + x) % mod;
		REQUIRE(vs[k].fold().s == want);
	}
}

TEST_CASE("persistent_treap_sequence: for_each and compacted on the plain tier", "[persistent_treap_sequence]") {
	atl::persistent_treap_sequence<int> v(std::vector{1, 2, 3});
	for (int i = 0; i < 200; ++i) v = v.push_back(i + 4).erase(0).push_front(1); // a long linear history
	std::vector<int> seen;
	v.for_each([&](int x) { seen.push_back(x); });
	std::vector<int> by_index;
	for (std::size_t i = 0; i < v.size(); ++i) by_index.push_back(v.at(i));
	REQUIRE(seen == by_index);
	auto const c = v.compacted();
	REQUIRE(c.arena_size() == v.size() + 1);
	REQUIRE(c.arena_size() < v.arena_size());
	std::vector<int> after;
	c.for_each([&](int x) { after.push_back(x); });
	REQUIRE(after == seen);
	REQUIRE(c.push_back(9).at(c.size()) == 9); // the compacted version is a normal version
	atl::persistent_treap_sequence<int> empty;
	REQUIRE(empty.compacted().empty());
}

TEST_CASE("persistent_treap_sequence: joins preserve ordered folds and newer assignments", "[persistent_treap_sequence]") {
	auto const assign = [](char f, std::string const &s) { return f == 0 ? s : std::string(s.size(), f); };
	auto const compose = [](char newer, char older) { return newer == 0 ? older : newer; };
	atl::persistent_treap_sequence const original(std::vector<std::string>{"a", "b", "c", "d", "e"}, std::string{}, char{}, std::plus<>{}, assign, compose);
	auto const marked = original.apply(1, 4, 'x');
	auto const covered = marked.apply(0, marked.size(), 'y');
	auto const joined = covered.concat(marked).concat(covered);
	auto const [prefix, suffix] = joined.split(7);
	auto const rotated = suffix.concat(prefix);
	REQUIRE(avl::valid(rotated));
	REQUIRE(rotated.fold() == "xxeyyyyyyyyyyax");
	REQUIRE(joined.fold(4, 11) == "yaxxxey");
	REQUIRE(covered.fold() == "yyyyy");
	REQUIRE(marked.fold() == "axxxe");
	REQUIRE(original.fold() == "abcde");
}

TEST_CASE("persistent_treap_sequence: positional ops assert on a saturated size", "[persistent_treap_sequence]") {
	atl::persistent_treap_sequence<int> v(std::vector{0, 1, 2, 3, 4, 5, 6, 7});
	for (int i = 0; i < 40; ++i) v = v.concat(v);
	REQUIRE(v.size() == (std::numeric_limits<atl::uint32>::max)());
	CHECK(atl_test::aborts([&] { (void)v.insert(1, 9); }));
	CHECK(atl_test::aborts([&] { (void)v.at(5); }));
	CHECK(atl_test::aborts([&] { (void)v.erase(5); }));
	CHECK(atl_test::aborts([&] { (void)v.set(5, 1); }));
	CHECK(atl_test::aborts([&] { (void)v.split(5); }));
	CHECK(atl_test::aborts([&] { (void)v.compacted(); }));
	REQUIRE(v.split_first().first.at(0) == 0); // structural end-splits stay valid
}

TEST_CASE("persistent_treap_sequence: rvalue overloads match the lvalue ones and leave other versions intact", "[persistent_treap_sequence]") {
	auto seed = GENERATE(take(4, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	constexpr ll mod = 1'000'003;

	struct node {
		ll s, w;

		bool operator==(node const &) const = default;
	};

	struct aff {
		ll a, b;
	};

	auto op = [](node const &x, node const &y) { return node{(x.s + y.s) % mod, x.w + y.w}; };
	auto mp = [](aff const &f, node const &s) { return node{(f.a * s.s + f.b * s.w) % mod, s.w}; };
	auto cp = [](aff const &f, aff const &g) { return aff{f.a * g.a % mod, (f.a * g.b + f.b) % mod}; };

	std::vector<node> init;
	std::vector<ll> ref;
	for (int i = 0; i < 30; ++i) {
		ll const v = ll(rng() % mod);
		ref.push_back(v);
		init.push_back({v, 1});
	}
	using tree = decltype(atl::persistent_treap_sequence(init, node{0, 0}, aff{1, 0}, op, mp, cp));
	static_assert(requires { static_cast<tree (tree::*)(std::size_t, node) const &>(&tree::insert); });
	static_assert(requires { static_cast<tree (tree::*)(std::size_t, node) &&>(&tree::insert); });
	static_assert(requires { static_cast<tree (tree::*)(std::size_t, std::size_t) const &>(&tree::erase); });
	static_assert(requires { static_cast<tree (tree::*)(std::size_t, std::size_t) &&>(&tree::erase); });
	static_assert(requires { static_cast<tree (tree::*)(std::size_t) const &>(&tree::erase); });
	static_assert(requires { static_cast<tree (tree::*)(std::size_t) &&>(&tree::erase); });
	static_assert(requires { static_cast<tree (tree::*)(node) const &>(&tree::push_back); });
	static_assert(requires { static_cast<tree (tree::*)(node) &&>(&tree::push_back); });
	static_assert(requires { static_cast<tree (tree::*)(node) const &>(&tree::push_front); });
	static_assert(requires { static_cast<tree (tree::*)(node) &&>(&tree::push_front); });
	static_assert(requires { static_cast<tree (tree::*)(std::size_t, node) const &>(&tree::set); });
	static_assert(requires { static_cast<tree (tree::*)(std::size_t, node) &&>(&tree::set); });
	static_assert(requires { static_cast<tree (tree::*)(tree const &) const &>(&tree::concat); });
	static_assert(requires { static_cast<tree (tree::*)(tree const &) &&>(&tree::concat); });
	static_assert(requires(tree t) { { std::move(t).apply(0, 0, aff{1, 0}) } -> std::same_as<tree>; });
	static_assert(requires(tree t) { { std::move(t).split(0) } -> std::same_as<std::pair<tree, tree>>; });
	static_assert(requires(tree t) { { std::move(t).split_first() } -> std::same_as<std::pair<tree, tree>>; });
	static_assert(requires(tree t) { { std::move(t).split_last() } -> std::same_as<std::pair<tree, tree>>; });

	auto same = [](tree const &t, std::vector<ll> const &r) {
		if (t.size() != r.size()) return false;
		std::vector<ll> seen;
		t.for_each([&](node const &x) { seen.push_back(x.s); });
		return seen == r;
	};
	tree moved(init, node{0, 0}, aff{1, 0}, op, mp, cp);
	tree copied = moved;
	std::vector<std::pair<tree, std::vector<ll>>> kept;
	for (int step = 0; step < 250; ++step) {
		auto const before = moved.arena_size();
		if (rng() % 15 == 0) kept.emplace_back(moved, ref);
		ll const v = ll(rng() % mod);
		std::size_t const sz = ref.size();
		switch (sz == 0 ? rng() % 3 : rng() % 12) {
		case 0: {
			std::size_t const i = rng() % (sz + 1);
			moved = std::move(moved).insert(i, {v, 1});
			copied = copied.insert(i, {v, 1});
			ref.insert(ref.begin() + long(i), v);
			break;
		}
		case 1:
			moved = std::move(moved).push_back({v, 1});
			copied = copied.push_back({v, 1});
			ref.push_back(v);
			break;
		case 2:
			moved = std::move(moved).push_front({v, 1});
			copied = copied.push_front({v, 1});
			ref.insert(ref.begin(), v);
			break;
		case 3: {
			std::size_t const l = rng() % (sz + 1), r = l + rng() % (sz - l + 1);
			moved = std::move(moved).erase(l, r);
			copied = copied.erase(l, r);
			ref.erase(ref.begin() + long(l), ref.begin() + long(r));
			break;
		}
		case 4: {
			std::size_t const i = rng() % sz;
			moved = std::move(moved).erase(i);
			copied = copied.erase(i);
			ref.erase(ref.begin() + long(i));
			break;
		}
		case 5: {
			std::size_t const i = rng() % sz;
			moved = std::move(moved).set(i, {v, 1});
			copied = copied.set(i, {v, 1});
			ref[i] = v;
			break;
		}
		case 6: {
			std::size_t const l = rng() % (sz + 1), r = l + rng() % (sz - l + 1);
			aff const f{1 + ll(rng() % (mod - 1)), ll(rng() % mod)};
			moved = std::move(moved).apply(l, r, f);
			copied = copied.apply(l, r, f);
			for (std::size_t j = l; j < r; ++j) ref[j] = (f.a * ref[j] + f.b) % mod;
			break;
		}
		case 7: { // split then glue back: the contents are unchanged
			auto [a, b] = std::move(moved).split(rng() % (sz + 1));
			moved = std::move(a).concat(b);
			break;
		}
		case 8: {
			auto [a, b] = std::move(moved).split_first();
			moved = std::move(a).concat(b);
			break;
		}
		case 9: {
			auto [a, b] = std::move(moved).split_last();
			moved = std::move(a).concat(b);
			break;
		}
		default: { // concat with a version of the same arena (or with itself)
			if (kept.empty() || ref.size() > 300) break;
			auto const &[other, other_ref] = kept[rng() % kept.size()];
			moved = std::move(moved).concat(other);
			copied = copied.concat(other);
			ref.insert(ref.end(), other_ref.begin(), other_ref.end());
		}
		}
		REQUIRE(avl::valid(moved, before));
		REQUIRE(bounded_height(moved));
		REQUIRE(bounded_height(copied));
		REQUIRE(same(moved, ref));
		REQUIRE(same(copied, ref));
	}
	for (auto const &[t, r] : kept) REQUIRE(same(t, r));
	tree a = moved;
	auto b = std::move(a).push_back({7, 1});
	a = b; // assignment into a moved-from sequence
	REQUIRE(a.size() == ref.size() + 1);
	auto c = std::move(a).erase(0);
	REQUIRE(c.size() == ref.size());
}

TEST_CASE("persistent_treap_sequence: sized input ranges can have move-only iterators", "[persistent_treap_sequence]") {
	std::istringstream source("1 2 3 4 5");
	auto input = std::views::istream<int>(source);
	static_assert(!std::copy_constructible<decltype(input.begin())>);
	auto values = std::ranges::subrange(input.begin(), std::default_sentinel, std::size_t(5));
	atl::persistent_treap_sequence<int> tree(std::move(values));
	REQUIRE(tree.size() == 5);
	for (std::size_t i = 0; i < tree.size(); ++i) REQUIRE(tree.at(i) == int(i + 1));
}

TEST_CASE("persistent_treap_sequence: sized stream ranges count before begin consumes input", "[persistent_treap_sequence]") {
	struct source {
		std::istringstream in{"abc"};

		auto begin() { return std::istream_iterator<char>{in}; }

		auto end() { return std::istream_iterator<char>{}; }

		std::size_t size() { return std::size_t(in.rdbuf()->in_avail()); }
	};

	static_assert(std::ranges::sized_range<source>);
	static_assert(std::ranges::input_range<source>);
	static_assert(!std::ranges::forward_range<source>);

	auto const check = [](auto const &s) {
		REQUIRE(s.size() == 3);
		REQUIRE(s.at(0) == 'a');
		REQUIRE(s.at(1) == 'b');
		REQUIRE(s.at(2) == 'c');
		REQUIRE(avl::valid(s));
	};
	source plain, folded, tagged;
	check(atl::persistent_treap_sequence(plain));
	check(atl::persistent_treap_sequence(folded, 0, std::plus<>{}));
	check(atl::persistent_treap_sequence(tagged, 0, 1, std::plus<>{}, std::multiplies<>{}, std::multiplies<>{}));
}

namespace {
	constexpr std::size_t rounds = 100'000;

	auto zero_tree(std::size_t count = 1) {
		return atl::persistent_treap_sequence(std::vector<int>(count), 0, 1, std::plus<int>{}, std::multiplies<int>{}, std::multiplies<int>{});
	}

	std::size_t end_cost(auto const &tree, bool back) {
		auto const before = tree.arena_size();
		auto const parts = back ? tree.split_last() : tree.split_first();
		REQUIRE(bounded_height(parts.first));
		REQUIRE(bounded_height(parts.second));
		return tree.arena_size() - before;
	}
}

TEST_CASE("persistent_treap_sequence: splitting before or after appending a shared block", "[persistent_treap_sequence]") {
	bool const prepend = GENERATE(false, true);
	bool const split_front = GENERATE(false, true);
	bool const split_before = GENERATE(false, true);
	atl::persistent_treap_sequence block(std::vector{1, 2});
	auto s = block;
	auto const remove_end = [&](auto const &t) {
		auto const [a, b] = split_front ? t.split_first() : t.split_last();
		REQUIRE(bounded_height(a));
		REQUIRE(bounded_height(b));
		return split_front ? b : a;
	};
	for (std::size_t i = 0; i < rounds; ++i) {
		auto const before = s.arena_size();
		if (split_before) s = remove_end(s);
		s = prepend ? block.concat(s) : s.concat(block);
		REQUIRE(bounded_height(s));
		if (!split_before) s = remove_end(s);
		REQUIRE(s.size() == i + 3);
		REQUIRE(avl::valid(s, before));
	}
}

TEST_CASE("persistent_treap_sequence: adaptive branch selection cannot grow a chain", "[persistent_treap_sequence]") {
	auto right = zero_tree();
	auto left = right;
	for (std::size_t i = 0; i < rounds; ++i) {
		auto const start = right.arena_size();
		auto const r = right.size();
		auto const joined = right.concat(left);
		auto const p = joined.split(r + 1).first;
		auto const q = joined.split(r - 1).second;
		REQUIRE(bounded_height(joined));
		REQUIRE(bounded_height(p));
		REQUIRE(bounded_height(q));

		// A point update copies exactly its search path. Keep the right
		// chain if it grew all the way to the new end, else keep the left.
		auto const before = p.arena_size();
		(void)p.apply(r, r + 1, -1);
		if (p.arena_size() - before == r + 1)
			right = p;
		else
			left = q;
		REQUIRE(avl::valid(right, start));
	}
	bool const back = right.size() >= left.size();
	auto const &longer = back ? right : left;
	REQUIRE(longer.size() >= rounds / 2);
	REQUIRE(end_cost(longer, back) <= 4u * std::bit_width(longer.size()) + 20);
}

TEST_CASE("persistent_treap_sequence: keeping both overlapping split results", "[persistent_treap_sequence]") {
	auto right = zero_tree();
	auto left = right;
	for (std::size_t n = 1; n <= rounds; ++n) {
		auto const before = right.arena_size();
		auto const joined = right.concat(left);
		REQUIRE(joined.arena_size() - before <= 4u * std::bit_width(joined.size()) + 20);
		REQUIRE(bounded_height(joined));
		right = joined.split(n + 1).first;
		left = joined.split(n - 1).second;
		REQUIRE(right.size() == n + 1);
		REQUIRE(left.size() == n + 1);
		REQUIRE(bounded_height(right));
		REQUIRE(bounded_height(left));
		REQUIRE(avl::valid(joined, before));
	}
}

TEST_CASE("persistent_treap_sequence: end splits restore exact positions below the cap", "[persistent_treap_sequence]") {
	auto const x = zero_tree();
	auto const block = x.concat(x);
	auto s = x;
	uint64 length = 1;
	auto const check = [&] {
		REQUIRE(s.size() == (std::min)(length, uint64(0xffffffffu)));
		REQUIRE(bounded_height(s, length));
	};
	for (int i = 0; i < 32; ++i) {
		s = s.concat(s);
		length *= 2;
		check();
	}
	s = s.push_back(0).concat(block);
	length += 3;
	check();
	for (int i = 0; i < 2; ++i) {
		s = s.concat(block).split_last().first;
		++length;
		check();
	}
	s = s.concat(block);
	length += 2;
	check();
	REQUIRE(avl::valid(s));

	for (std::size_t i = 0; i < rounds; ++i) {
		auto const before = s.arena_size();
		s = s.push_back(0);
		++length;
		check();
		REQUIRE(avl::valid(s, before));
	}
	for (std::size_t i = 0; i < rounds + 9; ++i) {
		auto const before = s.arena_size();
		s = s.split_first().second;
		--length;
		check();
		REQUIRE(avl::valid(s, before));
	}
	REQUIRE(s.size() == 0xfffffffeu);
	auto const before = s.arena_size();
	auto const [prefix, tail] = s.split(s.size() - rounds);
	REQUIRE(tail.size() == rounds);
	REQUIRE(bounded_height(prefix));
	REQUIRE(bounded_height(tail));
	REQUIRE(end_cost(tail, false) <= 4u * std::bit_width(rounds) + 20);
	auto const edited = s.set(s.size() - 1, 7).apply(1, s.size(), -1);
	REQUIRE(bounded_height(edited));
	REQUIRE(edited.at(s.size() - 1) == -7);
	REQUIRE(edited.fold(0, s.size()) == -7);
	REQUIRE(s.fold() == 0);
	REQUIRE(avl::valid(edited, before));
}

TEST_CASE("persistent_treap_sequence: midpoint build minimizes total point update paths", "[persistent_treap_sequence]") {
	constexpr std::size_t n = 16'383;
	auto const s = zero_tree(n);
	REQUIRE(avl::height(s) == 14);
	REQUIRE(avl::valid(s));
	auto const before = s.arena_size();
	for (std::size_t i = 0; i < n; ++i) (void)s.apply(i, i + 1, -1);
	REQUIRE(s.arena_size() - before <= 13 * n + 14);
}

TEST_CASE("persistent_treap_sequence: mixed AVL edits match a vector on every tier", "[persistent_treap_sequence]") {
	auto const run = [](auto s) {
		std::mt19937 rng(42);
		std::vector<int> model, seen;
		for (std::size_t step = 0; step < rounds; ++step) {
			auto first = s.arena_size();
			auto const n = model.size();
			std::size_t const i = n == 0 ? 0 : rng() % n;
			std::size_t const j = i + rng() % (n - i + 1);
			int const value = int(rng() % 1000);
			switch (n == 0 ? rng() % 3 : rng() % 12) {
			case 0:
				s = s.push_back(value);
				model.push_back(value);
				break;
			case 1:
				s = s.push_front(value);
				model.insert(model.begin(), value);
				break;
			case 2:
				s = s.insert(j, value);
				model.insert(model.begin() + std::ptrdiff_t(j), value);
				break;
			case 3:
				s = s.erase(i, j);
				model.erase(model.begin() + std::ptrdiff_t(i), model.begin() + std::ptrdiff_t(j));
				break;
			case 4:
				s = s.set(i, value);
				model[i] = value;
				break;
			case 5:
				s = s.split_first().second;
				model.erase(model.begin());
				break;
			case 6:
				s = s.split_last().first;
				model.pop_back();
				break;
			case 7: {
				auto const [a, b] = s.split(j);
				s = b.concat(a);
				std::ranges::rotate(model, model.begin() + std::ptrdiff_t(j));
				break;
			}
			case 8:
				if (n <= 64) {
					s = s.concat(s);
					auto const copy = model;
					model.insert(model.end(), copy.begin(), copy.end());
				}
				break;
			case 9:
				s = s.compacted();
				first = 1;
				REQUIRE(s.arena_size() == n + 1);
				REQUIRE(avl::height(s) == std::bit_width(n));
				break;
			default:
				if constexpr (requires { s.apply(i, j, -1); }) {
					auto const l = step % 2 == 0 ? i : 0;
					auto const r = step % 2 == 0 ? j : n;
					s = s.apply(l, r, -1);
					for (std::size_t k = l; k < r; ++k) model[k] = -model[k];
				}
				break;
			}
			REQUIRE(s.size() == model.size());
			REQUIRE(bounded_height(s));
			REQUIRE(avl::valid(s, first));
			auto const before_reads = s.arena_size();
			seen.clear();
			s.for_each([&](int v) { seen.push_back(v); });
			REQUIRE(seen == model);
			if (!model.empty()) {
				std::size_t const pos = rng() % model.size();
				REQUIRE(s.at(pos) == model[pos]);
				if constexpr (requires { s.fold(); }) {
					REQUIRE(s.fold() == std::accumulate(model.begin(), model.end(), 0));
					REQUIRE(s.fold(pos, s.size()) == std::accumulate(model.begin() + std::ptrdiff_t(pos), model.end(), 0));
				}
			}
			REQUIRE(s.arena_size() == before_reads);
		}
	};

	SECTION("plain") { run(atl::persistent_treap_sequence<int>{}); }
	SECTION("fold") { run(atl::persistent_treap_sequence(std::vector<int>{}, 0, std::plus<int>{})); }
	SECTION("tagged") { run(zero_tree(0)); }
}

TEST_CASE("persistent_treap_sequence: every retained random version stays correct and every new node is live", "[persistent_treap_sequence]") {
	auto const seed = GENERATE(19u, 127u, 9841u);
	auto const run = [seed](auto initial) {
		using tree = decltype(initial);
		std::mt19937 rng(seed);
		std::vector<int> base;
		for (int i = 0; i < 31; ++i) {
			initial = initial.push_back(i - 15);
			base.push_back(i - 15);
		}
		REQUIRE(avl::valid(initial));
		std::vector<tree> versions{initial};
		std::vector<std::vector<int>> models{base};
		for (int step = 0; step < 400; ++step) {
			std::size_t const source = rng() % versions.size();
			auto const s = versions[source];
			auto model = models[source];
			auto const n = model.size();
			auto const before = s.arena_size();
			std::size_t const l = rng() % (n + 1), r = l + rng() % (n - l + 1);
			std::size_t const pos = n == 0 ? 0 : rng() % n;
			int const value = int(rng() % 41) - 20;
			auto keep = [&](tree result, std::vector<int> expected) {
				versions.push_back(std::move(result));
				models.push_back(std::move(expected));
			};
			switch (n == 0 ? rng() % 3 : rng() % 13) {
			case 0:
				model.insert(model.begin() + std::ptrdiff_t(l), value);
				keep(s.insert(l, value), model);
				break;
			case 1:
				model.push_back(value);
				keep(s.push_back(value), model);
				break;
			case 2:
				model.insert(model.begin(), value);
				keep(s.push_front(value), model);
				break;
			case 3:
				model.erase(model.begin() + std::ptrdiff_t(pos));
				keep(s.erase(pos), model);
				break;
			case 4:
				model.erase(model.begin() + std::ptrdiff_t(l), model.begin() + std::ptrdiff_t(r));
				keep(s.erase(l, r), model);
				break;
			case 5:
				model[pos] = value;
				keep(s.set(pos, value), model);
				break;
			case 6: {
				auto const [a, b] = s.split(l);
				keep(a, {model.begin(), model.begin() + std::ptrdiff_t(l)});
				keep(b, {model.begin() + std::ptrdiff_t(l), model.end()});
				break;
			}
			case 7: {
				auto const other = rng() % versions.size();
				if (n + models[other].size() <= 128) {
					model.insert(model.end(), models[other].begin(), models[other].end());
					keep(s.concat(versions[other]), model);
				}
				break;
			}
			case 8:
				if (n <= 64) {
					auto const copy = model;
					model.insert(model.end(), copy.begin(), copy.end());
					keep(s.concat(s), model);
				}
				break;
			case 9:
			case 10:
				if constexpr (requires { s.apply(l, r, -1); }) {
					bool const whole = step % 2 == 0;
					auto const begin = whole ? 0 : l;
					auto const end = whole ? n : r;
					for (std::size_t i = begin; i < end; ++i) model[i] = -model[i];
					keep(s.apply(begin, end, -1), model);
				}
				break;
			default: {
				bool const front = step % 2 == 0;
				auto const [a, b] = front ? s.split_first() : s.split_last();
				auto const cut = front ? std::size_t(1) : n - 1;
				keep(a, {model.begin(), model.begin() + std::ptrdiff_t(cut)});
				keep(b, {model.begin() + std::ptrdiff_t(cut), model.end()});
				break;
			}
			}
			REQUIRE(avl::valid(s, before));
			REQUIRE(avl::reachable(versions, before));
			auto const before_reads = s.arena_size();
			for (std::size_t k = 0; k < versions.size(); ++k) {
				auto const &v = versions[k];
				auto const &expected = models[k];
				std::vector<int> contents;
				v.for_each([&](int x) { contents.push_back(x); });
				REQUIRE(contents == expected);
				REQUIRE(v.size() == expected.size());
				REQUIRE(bounded_height(v));
				if (!expected.empty()) REQUIRE(v.at(std::size_t(step) % expected.size()) == expected[std::size_t(step) % expected.size()]);
				if constexpr (requires { v.fold(); }) {
					REQUIRE(v.fold() == std::accumulate(expected.begin(), expected.end(), 0));
					auto const cut = std::size_t(step) % (expected.size() + 1);
					REQUIRE(v.fold(cut, expected.size()) == std::accumulate(expected.begin() + std::ptrdiff_t(cut), expected.end(), 0));
				}
			}
			REQUIRE(s.arena_size() == before_reads);
		}
	};
	SECTION("plain") { run(atl::persistent_treap_sequence<int>{}); }
	SECTION("fold") { run(atl::persistent_treap_sequence(std::vector<int>{}, 0, std::plus<int>{})); }
	SECTION("tagged") { run(zero_tree(0)); }
}

TEST_CASE("persistent_treap_sequence: point edits allocate at most a small multiple of log size", "[persistent_treap_sequence]") {
	auto const run = [](auto initial) {
		std::mt19937 rng(567);
		auto s = initial;
		for (std::size_t n = 2; n <= 32'768; n *= 2) {
			while (s.size() < n) s = s.push_back(int(rng() % 41));
			if constexpr (requires { s.apply(0, n, -1); }) s = s.apply(0, n, -1);
			// An AVL tree has height < 1.45 log2(n + 2). A plain deletion
			// copies at most the search path and two off-path rotation pivots
			// per level. Tags can add one off-path child per visited node and
			// up to four children of rotation pivots. These give constants
			// five (plain/fold) and ten (tagged), including small trees.
			constexpr std::size_t factor = requires { s.apply(0, n, -1); } ? 10 : 5;
			auto const bound = factor * std::bit_width(n);
			auto const levels = std::size_t(avl::height(s));
			// Insertion has one search path and at most one double rotation.
			// A live tag can also copy the off-path child at each level.
			auto const insert_bound = requires { s.apply(0, n, -1); } ? 2 * levels + 5 : levels + 3;
			for (int trial = 0; trial < 100; ++trial) {
				auto const pos = trial == 0 ? 0 : trial == 1 ? n - 1
															 : rng() % n;
				auto before = s.arena_size();
				auto const inserted = s.insert(pos, 7);
				REQUIRE(s.arena_size() - before <= bound);
				REQUIRE(s.arena_size() - before <= insert_bound);
				REQUIRE(avl::valid(inserted, before));
				before = s.arena_size();
				auto const erased = trial % 2 == 0 ? s.erase(pos) : s.erase(pos, pos + 1);
				REQUIRE(s.arena_size() - before <= bound);
				REQUIRE(avl::valid(erased, before));
				REQUIRE(s.size() == n);
				REQUIRE(inserted.size() == n + 1);
				REQUIRE(erased.size() == n - 1);
			}
		}
	};
	SECTION("plain") { run(atl::persistent_treap_sequence<int>{}); }
	SECTION("fold") { run(atl::persistent_treap_sequence(std::vector<int>{}, 0, std::plus<int>{})); }
	SECTION("tagged") { run(zero_tree(0)); }
}
