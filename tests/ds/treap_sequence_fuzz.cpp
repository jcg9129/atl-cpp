#include <atl/ds/treap_sequence.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
	using u64 = unsigned long long;
	constexpr u64 mod = 1'000'000'007ULL;

	static u64 pw(u64 b, u64 e) {
		u64 r = 1;
		for (b %= mod; e; e >>= 1, b = b * b % mod)
			if (e & 1) r = r * b % mod;
		return r;
	}

	struct mat {
		std::array<u64, 4> a{1, 0, 0, 1};
		bool operator==(mat const &) const = default;
	};

	static mat mul(mat const &x, mat const &y) {
		mat r;
		r.a[0] = (x.a[0] * y.a[0] + x.a[1] * y.a[2]) % mod;
		r.a[1] = (x.a[0] * y.a[1] + x.a[1] * y.a[3]) % mod;
		r.a[2] = (x.a[2] * y.a[0] + x.a[3] * y.a[2]) % mod;
		r.a[3] = (x.a[2] * y.a[1] + x.a[3] * y.a[3]) % mod;
		return r;
	}

	struct conj {
		mat p, pinv; // identity by default
		bool operator==(conj const &) const = default;
	};

	struct mat_op {
		mat operator()(mat const &x, mat const &y) const { return mul(x, y); }
	};

	struct conj_map {
		mat operator()(conj const &f, mat const &x) const { return mul(mul(f.p, x), f.pinv); }
	};

	struct conj_compose { // f after g

		conj operator()(conj const &f, conj const &g) const { return {mul(f.p, g.p), mul(g.pinv, f.pinv)}; }
	};

	struct sw {
		long long sum = 0, width = 0;
		bool operator==(sw const &) const = default;
	};

	struct aff {
		long long a = 1, b = 0;
		bool operator==(aff const &) const = default;
	};

	struct sw_op {
		sw operator()(sw const &x, sw const &y) const { return {(x.sum + y.sum) % (long long)mod, x.width + y.width}; }
	};

	struct aff_map {
		sw operator()(aff const &f, sw const &x) const { return {(f.a * x.sum + f.b * x.width) % (long long)mod, x.width}; }
	};

	struct aff_compose {
		aff operator()(aff const &f, aff const &g) const { return {f.a * g.a % (long long)mod, (f.a * g.b + f.b) % (long long)mod}; }
	};

	struct str_op {
		std::string operator()(std::string const &a, std::string const &b) const { return a + b; }
	};

	static std::mt19937_64 rng(12345);

	static u64 rnd(u64 n) { return n ? rng() % n : 0; }

	static std::size_t index(std::size_t n) { return static_cast<std::size_t>(rnd(n)); }

	template<typename Seq, typename T, typename Fold, typename GenT, typename GenF, typename Map>
	static void run(Seq proto, T identity, Fold fold_fn, GenT gen_t, GenF gen_f, Map map_fn, int iters, bool tags) {
		Seq s = proto;
		std::vector<T> model;
		auto model_fold = [&](std::size_t l, std::size_t r) {
			T acc = identity;
			for (std::size_t i = l; i < r; ++i) acc = fold_fn(acc, model[i]);
			return acc;
		};
		for (int it = 0; it < iters; ++it) {
			std::size_t n = model.size();
			int op = int(rnd(16));
			if (n > 300 && op < 3) op = 3;
			switch (op) {
			case 0:
			case 1: {
				std::size_t i = index(n + 1);
				T x = gen_t();
				s.insert(i, x);
				model.insert(model.begin() + long(i), x);
				break;
			}
			case 2: {
				std::size_t i = index(n + 1);
				T x = gen_t();
				s.emplace(i, x);
				model.insert(model.begin() + long(i), x);
				break;
			}
			case 3: {
				std::size_t l = index(n + 1), r = l + index(std::min<std::size_t>(n - l, 5) + 1);
				s.erase(l, r);
				model.erase(model.begin() + long(l), model.begin() + long(r));
				break;
			}
			case 4:
				if (n) {
					std::size_t i = index(n);
					T x = gen_t();
					s.set(i, x);
					model[i] = x;
				}
				break;
			case 5:
				if (tags) {
					std::size_t l = index(n + 1), r = l + index(n - l + 1);
					auto f = gen_f();
					if constexpr (requires { s.apply(l, r, f); }) s.apply(l, r, f);
					for (std::size_t i = l; i < r; ++i) model[i] = map_fn(f, model[i]);
				}
				break;
			case 6: {
				std::size_t l = index(n + 1), r = l + index(n - l + 1);
				s.reverse(l, r);
				std::reverse(model.begin() + long(l), model.begin() + long(r));
				break;
			}
			case 7:
			case 8: {
				std::size_t l = index(n + 1), r = l + index(n - l + 1);
				REQUIRE(s.fold(l, r) == model_fold(l, r));
				REQUIRE(s.fold() == model_fold(0, n));
				break;
			}
			case 9:
				if (n) {
					std::size_t i = index(n);
					REQUIRE(s.at(i) == model[i]);
				}
				break;
			case 10: { // rotation through split / sibling / concat
				std::size_t i = index(n + 1);
				auto tail = s.split(i);
				auto c = s.sibling();
				c.concat(std::move(tail));
				c.concat(std::move(s));
				s = std::move(c);
				std::rotate(model.begin(), model.begin() + long(i), model.end());
				break;
			}
			case 11: { // split in three, reassemble out of order
				std::size_t i = index(n + 1), j = i + index(n - i + 1);
				auto c = s.split(j);
				auto b = s.split(i);
				c.concat(std::move(b)); // a | c b
				s.concat(std::move(c));
				std::rotate(model.begin() + long(i), model.begin() + long(j), model.end());
				break;
			}
			case 12:
				if (n < 64) { // copy and concat the copy
					Seq copy(s);
					s.concat(std::move(copy));
					auto m2 = model;
					model.insert(model.end(), m2.begin(), m2.end());
				}
				break;
			case 13: { // full visit
				std::vector<T> seen;
				s.for_each([&](T const &x) { seen.push_back(x); });
				REQUIRE(seen == model);
				REQUIRE(s.size() == model.size());
				break;
			}
			case 14: { // copy / move assignment round trip, sometimes clear
				Seq other = proto;
				other = s;
				if (rnd(2))
					s = std::move(other);
				else
					s = other;
				if (rnd(40) == 0) {
					s.clear();
					model.clear();
				}
				break;
			}
			case 15:
				if constexpr (std::is_same_v<T, sw>) {
					std::size_t l = index(n + 1);
					std::size_t w = index(n - l + 1);
					std::size_t r2 = s.max_right(l, [&](sw const &x) {
						// every candidate handed to pred must be the fold of a prefix starting at l
						REQUIRE((std::size_t(x.width) <= n - l && x == model_fold(l, l + std::size_t(x.width))));
						return x.width <= (long long)w;
					});
					REQUIRE(r2 == l + w);
					REQUIRE(s.fold(l, r2) == model_fold(l, r2));
				} else if constexpr (std::is_same_v<T, std::string>) {
					std::size_t l = index(n + 1);
					std::size_t w = index(n - l + 1);
					std::size_t r2 = s.max_right(l, [&](std::string const &x) {
						REQUIRE((x.size() <= n - l && x == model_fold(l, l + x.size()))); // order-sensitive
						return x.size() <= w;
					});
					REQUIRE(r2 == l + w);
				}
				break;
			}
		}
	}

} // namespace

TEST_CASE("treap_sequence: noncommutative algebra, tags and reversal differential fuzz", "[treap_sequence][fuzz]") {
	constexpr int iters = 10000;
	rng.seed(12345);
	auto gen_mat = [] {
		mat m;
		for (auto &x : m.a) x = rnd(mod);
		return m;
	};
	auto gen_conj = [] {
		for (;;) {
			mat p;
			for (auto &x : p.a) x = rnd(mod);
			u64 det = (p.a[0] * p.a[3] % mod + mod - p.a[1] * p.a[2] % mod) % mod;
			if (det == 0) continue;
			u64 inv = pw(det, mod - 2);
			mat q;
			q.a = {p.a[3] * inv % mod, (mod - p.a[1]) * inv % mod, (mod - p.a[2]) * inv % mod, p.a[0] * inv % mod};
			return conj{p, q};
		}
	};
	{
		using S = atl::reversible_treap_sequence<mat, mat_op, conj, conj_map, conj_compose>;
		S proto(std::size_t(0), mat{}, conj{}, mat_op{}, conj_map{}, conj_compose{});
		run(proto, mat{}, mul, gen_mat, gen_conj, conj_map{}, iters, true);
	}
	{
		using S = atl::reversible_treap_sequence<sw, sw_op, aff, aff_map, aff_compose>;
		S proto(std::size_t(0), sw{}, aff{}, sw_op{}, aff_map{}, aff_compose{});
		auto gen_sw = [] { return sw{(long long)rnd(1000), 1}; };
		auto gen_aff = [] { return aff{(long long)rnd(5), (long long)rnd(7)}; };
		run(proto, sw{}, sw_op{}, gen_sw, gen_aff, aff_map{}, iters, true);
	}
	{
		using S = atl::reversible_treap_sequence<std::string, str_op>;
		S proto(std::size_t(0), std::string{}, str_op{});
		auto gen_s = [] { return std::string(1, char('a' + rnd(26))); };
		auto no_f = [] { return 0; };
		auto no_map = [](int, std::string const &x) { return x; };
		run(proto, std::string{}, str_op{}, gen_s, no_f, no_map, iters, false);
	}
}
