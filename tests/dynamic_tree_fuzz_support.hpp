#pragma once

#include "link_cut_fuzz_support.hpp"

namespace atl_test::dynamic_tree_fuzz {
	using namespace link_cut_fuzz;

	template<typename S, typename A>
	void rooted_check(S &s, forest<A> const &m, id u, id v) {
		REQUIRE(s.connected(u, v) == m.connected(u, v));
		auto p = m.path(u, v);
		REQUIRE(s.distance(u, v) == (p.empty() ? none : static_cast<id>(p.size() - 1)));
		id lca = none;
		if (!p.empty()) {
			auto a = m.path(u, m.roots[u]), b = m.path(v, m.roots[v]);
			for (auto w : a)
				if (std::find(b.begin(), b.end(), w) != b.end()) {
					lca = w;
					break;
				}
		}
		REQUIRE(s.lca(u, v) == lca);
		for (id w = 0; w < m.size(); ++w) {
			REQUIRE(s.root(w) == m.roots[w]);
			REQUIRE(s.parent(w) == m.parent(w));
			REQUIRE(s.depth(w) == m.path(w, m.roots[w]).size() - 1);
		}
	}

	template<typename S, typename M, typename Make, typename Verify>
	void transfers(S &s, M const &m, std::uint64_t choice, Make make, Verify verify) {
		switch (choice % 4) {
		case 0: {
			S copy(s);
			verify(copy, m);
			auto destination = make(2);
			destination = copy;
			verify(destination, m);
			// Mutating the copy must not affect its source.
			destination = make(1);
			verify(copy, m);
			break;
		}
		case 1: {
			S moved(std::move(s));
			REQUIRE(s.empty());
			REQUIRE(s.size() == 0);
			s = make(1);
			s = std::move(moved);
			REQUIRE(moved.empty());
			moved = make(2);
			break;
		}
		case 2: {
			auto *alias = &s;
			s = *alias;
			break;
		}
		default: {
			S saved(s);
			auto *alias = &s;
			s = std::move(*alias);
			REQUIRE(s.empty());
			REQUIRE(s.size() == 0);
			s = std::move(saved);
			break;
		}
		}
		verify(s, m);
	}

	// All oracle and Catch allocations run outside the injected operation.
	// Copy failure preserves both existing objects; mutations promise only
	// destruction and reassignment, so never query a failed mutation's state.
	template<typename Make, typename State, typename Verify, typename Assign, typename Link, typename Cut>
	void allocation_contracts(Make make, State state, Verify verify, Assign assign, Link link, Cut cut) {
		using S = decltype(make(id(1)));
		fuzz::allocation_sweep([] { return std::optional<S>{}; }, [&](auto &s) { s.emplace(make(8)); }, [&](auto &s, bool failed) {
			REQUIRE(s.has_value() == !failed);
			if (!failed) REQUIRE(s->size() == 8); });
		fuzz::allocation_sweep([&] { return std::pair(state(8), std::optional<S>{}); }, [](auto &p) { p.second.emplace(p.first.first); }, [&](auto &p, bool failed) {
			verify(p.first.first, p.first.second);
			REQUIRE(p.second.has_value() == !failed);
			if (!failed) verify(*p.second, p.first.second); });
		fuzz::allocation_sweep([&] { return std::pair(state(8), state(3)); }, [](auto &p) { p.second.first = p.first.first; }, [&](auto &p, bool failed) {
			verify(p.first.first, p.first.second);
			verify(p.second.first, failed ? p.second.second : p.first.second);
			p.second.first = make(2); });
		fuzz::allocation_sweep([&] { return make(8); }, assign, [&](auto &s, bool failed) {
			if (!failed) { REQUIRE(s.connected(0, 7)); }
			s = make(2);
			REQUIRE(s.size() == 2); });
		fuzz::allocation_sweep([&] { auto original = make(8); return S(original); }, link, [&](auto &s, bool failed) {
			if (!failed) REQUIRE(s.connected(0, 1));
			s = make(2);
			REQUIRE_FALSE(s.connected(0, 1)); });
		// Copies discard spare free-list capacity; a cut can grow that list.
		fuzz::allocation_sweep([&] { auto original = make(8); assign(original); return S(original); }, cut, [&](auto &s, bool failed) {
			if (!failed) REQUIRE_FALSE(s.connected(3, 4));
			s = make(2);
			REQUIRE_FALSE(s.connected(0, 1)); });
	}
}
