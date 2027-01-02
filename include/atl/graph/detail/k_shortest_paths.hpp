#pragma once
#include <atl/graph/detail/k_shortest_common.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <map>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph::detail {
	// Indexed Fibonacci queue: amortized O(1) decrease, O(log n) extraction.
	// The library's d-ary queue would add a log n factor to every relaxation.
	// Nodes are reused by vertex id; clear abandons the forest in O(1).
	template<walk_length Key>
	class path_fibonacci_queue {
		struct node {
			Key key{};
			vertex_id parent = none, child = none, left{}, right{};
			std::size_t degree{};
			bool is_marked{};
		};

		std::vector<node> nodes_{};
		vertex_id minimum_ = none;

		void unlink(vertex_id v) {
			nodes_[nodes_[v].left].right = nodes_[v].right;
			nodes_[nodes_[v].right].left = nodes_[v].left;
		}

		void splice(vertex_id v, vertex_id into) {
			nodes_[v].left = into;
			nodes_[v].right = nodes_[into].right;
			nodes_[nodes_[into].right].left = v;
			nodes_[into].right = v;
		}

		void root(vertex_id v) {
			nodes_[v].parent = none;
			nodes_[v].is_marked = false;
			if (minimum_ == none) {
				nodes_[v].left = nodes_[v].right = v;
				minimum_ = v;
			} else {
				splice(v, minimum_);
				if (nodes_[v].key < nodes_[minimum_].key) minimum_ = v;
			}
		}

		void cut(vertex_id v, vertex_id parent) {
			auto &p = nodes_[parent];
			p.child = nodes_[v].right == v ? none : nodes_[v].right;
			--p.degree;
			unlink(v);
			root(v);
		}

	public:
		explicit path_fibonacci_queue(vertex_id n) : nodes_(n) {}

		void clear() { minimum_ = none; }

		[[nodiscard]] bool empty() const { return minimum_ == none; }

		void insert(Key key, vertex_id v) {
			nodes_[v] = node{};
			nodes_[v].key = key;
			root(v);
		}

		void decrease(Key key, vertex_id v) {
			nodes_[v].key = key;
			auto parent = nodes_[v].parent;
			if (parent != none && key < nodes_[parent].key) {
				cut(v, parent);
				while (nodes_[parent].parent != none) {
					auto const ancestor = nodes_[parent].parent;
					if (!nodes_[parent].is_marked) {
						nodes_[parent].is_marked = true;
						break;
					}
					cut(parent, ancestor);
					parent = ancestor;
				}
			}
			if (key < nodes_[minimum_].key) minimum_ = v;
		}

		[[nodiscard]] vertex_id pop() {
			auto const result = minimum_;
			while (nodes_[result].child != none) {
				auto const child = nodes_[result].child;
				cut(child, result);
			}
			auto remaining = nodes_[result].right == result ? none : nodes_[result].right;
			unlink(result);
			minimum_ = none;
			// Fibonacci rank < 2*log2(n)+1, including cascading cuts.
			std::array<vertex_id, 2 * std::numeric_limits<vertex_id>::digits + 1> ranks;
			ranks.fill(none);
			while (remaining != none) {
				auto v = remaining;
				remaining = nodes_[v].right == v ? none : nodes_[v].right;
				unlink(v);
				auto degree = nodes_[v].degree;
				while (ranks[degree] != none) {
					auto other = ranks[degree];
					ranks[degree] = none;
					if (nodes_[other].key < nodes_[v].key) std::swap(v, other);
					nodes_[other].parent = v;
					nodes_[other].is_marked = false;
					if (nodes_[v].child == none) {
						nodes_[v].child = other;
						nodes_[other].left = nodes_[other].right = other;
					} else
						splice(other, nodes_[v].child);
					degree = ++nodes_[v].degree;
				}
				ranks[degree] = v;
			}
			for (auto v : ranks)
				if (v != none) root(v);
			return result;
		}
	};

	template<walk_length Key>
	class path_workspace {
	public:
		struct arc {
			vertex_id from{}, to{};
			Key weight{};
		};

		std::vector<arc> edges{};
		std::vector<vertex_id> offset{}, adjacency{};
		std::vector<Key> distance{}, potential{};
		std::vector<bool> can_reach{};
		std::vector<vertex_id> previous{};
		std::vector<std::size_t> visited{}, settled{}, banned_vertex{}, banned_edge{};
		std::size_t epoch{}, generation{};
		path_fibonacci_queue<Key> queue;

		explicit path_workspace(vertex_id n, std::size_t m)
			: offset(std::size_t(n) + 1), distance(n), previous(n), visited(n), settled(n), banned_vertex(n), banned_edge(m), queue(n) {
			edges.reserve(m);
		}

		// One ban epoch per accepted parent, not per spur: earlier root vertices
		// and outgoing bans stay forbidden as that parent's root grows.
		void next_search() {
			if (epoch == (std::numeric_limits<std::size_t>::max)()) {
				// Wrap is rare, but must not resurrect any earlier marks.
				std::ranges::fill(banned_vertex, 0);
				std::ranges::fill(banned_edge, 0);
				epoch = 1;
			} else
				++epoch;
		}

		void build_adjacency(bool is_reverse) {
			std::ranges::fill(offset, 0);
			for (auto const &e : edges) ++offset[(is_reverse ? e.to : e.from) + 1];
			for (std::size_t v = 1; v < offset.size(); ++v) offset[v] += offset[v - 1];
			auto fill = offset;
			adjacency.resize(edges.size());
			for (vertex_id id = 0; id < edges.size(); ++id) adjacency[fill[is_reverse ? edges[id].to : edges[id].from]++] = id;
		}

		template<bool UsesPotential, bool IsReverse = false>
		bool search(vertex_id source, vertex_id target, Key prefix = {}) {
			queue.clear();
			if (generation == (std::numeric_limits<std::size_t>::max)()) {
				std::ranges::fill(visited, 0);
				std::ranges::fill(settled, 0);
				generation = 1;
			} else
				++generation;
			if constexpr (UsesPotential)
				if (!can_reach[source]) return false;
			visited[source] = generation;
			distance[source] = prefix;
			queue.insert(priority<UsesPotential>(prefix, source), source);
			while (!queue.empty()) {
				auto const v = queue.pop();
				settled[v] = generation;
				if (v == target) return true;
				for (auto i = offset[v]; i < offset[v + 1]; ++i) {
					auto const id = adjacency[i];
					auto const &e = edges[id];
					auto const head = IsReverse ? e.from : e.to;
					if (settled[head] == generation || banned_vertex[head] == epoch || banned_edge[id] == epoch) continue;
					if constexpr (UsesPotential)
						if (!can_reach[head]) continue;
					auto const candidate = atl::graph::detail::walk_add(Key(distance[v]), e.weight);
					if (visited[head] != generation || candidate < distance[head]) {
						auto const key = priority<UsesPotential>(candidate, head);
						if (visited[head] != generation)
							queue.insert(key, head);
						else
							queue.decrease(key, head);
						visited[head] = generation;
						distance[head] = candidate;
						previous[head] = id;
					}
				}
			}
			return false;
		}

		template<bool UsesPotential>
		[[nodiscard]] Key priority(Key distance_to, [[maybe_unused]] vertex_id v) const {
			if constexpr (UsesPotential)
				return atl::graph::detail::walk_add(distance_to, Key(potential[v]));
			else
				return distance_to;
		}

		[[nodiscard]] std::vector<vertex_id> path(vertex_id source, vertex_id target) const {
			std::vector<vertex_id> ids;
			for (auto v = target; v != source; v = edges[previous[v]].from) ids.push_back(previous[v]);
			std::ranges::reverse(ids);
			return ids;
		}
	};

	struct path_prefix {
		std::map<vertex_id, std::size_t> children{};
		bool is_accepted{}, is_candidate{};
	};

	template<walk_length Key>
	struct path_candidate {
		Key length{};
		std::vector<vertex_id> ids{};
		std::size_t deviation{};
	};

	template<walk_length Key>
	struct path_longer {
		[[nodiscard]] bool operator()(path_candidate<Key> const &a, path_candidate<Key> const &b) const { return a.length > b.length; }
	};

	template<bool UsesLawler, bool UsesPotential, typename Sum, typename R>
		requires walk_input<R, Sum>
	void enumerate_paths(vertex_id n, R const &input, vertex_id source, vertex_id target, std::size_t k,
						 k_shortest_result<walk_length_t<Sum, R>> &out) {
		using Length = walk_length_t<Sum, R>;
		using Key = std::conditional_t<std::floating_point<Length>, floating_key_t<Length>, Length>;
		// Rounded reverse sums need not be consistent with forward sums. Keep
		// floating searches in forward Dijkstra order rather than assume exact A*.
		constexpr bool has_potential = UsesPotential && !std::floating_point<Key>;
		atl_assert(n < none && source < n && target < n);
		out.lengths.clear();
		out.offsets.resize(1);
		out.offsets[0] = 0;
		out.edge_ids.clear();
		auto const m = atl::graph::detail::checked_edge_count(input, none - 1);
		auto validate = [&](auto const &e) {
			auto const w = atl::graph::weight(e);
			atl_assert(atl::graph::source(e) < n && atl::graph::target(e) < n);
			if constexpr (std::numeric_limits<decltype(w)>::is_signed) atl_assert(w >= 0);
			atl_assert(w - w == 0);
			return Key(atl::graph::detail::walk_cast<Length>(w));
		};
		if (k == 0 || source == target) {
			for (auto it = std::ranges::begin(input); it != std::ranges::end(input); ++it) (void)validate(*it);
			if (k != 0) {
				out.lengths.push_back(Length{});
				out.offsets.push_back(0);
			}
			return;
		}
		path_workspace<Key> work(n, m);
		for (auto it = std::ranges::begin(input); it != std::ranges::end(input); ++it) {
			auto const &e = *it;
			auto const w = validate(e);
			work.edges.push_back({atl::graph::source(e), atl::graph::target(e), w});
		}
		if constexpr (has_potential) {
			work.build_adjacency(true);
			work.next_search();
			(void)work.template search<false, true>(target, none);
			work.potential = work.distance;
			work.can_reach.resize(n);
			for (vertex_id v = 0; v < n; ++v) work.can_reach[v] = work.visited[v] == work.generation;
		}
		work.build_adjacency(false);
		work.next_search();
		if (!work.template search<has_potential>(source, target)) return;
		using Candidate = path_candidate<Key>;
		std::vector<Candidate> candidates;
		path_longer<Key> compare;
		Candidate current{Key(work.distance[target]), work.path(source, target), 0};
		std::vector<path_prefix> trie(1);
		auto intern = [&](std::vector<vertex_id> const &ids, bool is_accepted) {
			std::size_t at = 0;
			for (auto id : ids) {
				auto const [it, was_inserted] = trie[at].children.try_emplace(id, trie.size());
				auto const child = it->second;
				if (was_inserted) trie.emplace_back();
				at = child;
				if (is_accepted) trie[at].is_accepted = true;
			}
			return at;
		};
		trie[intern(current.ids, false)].is_candidate = true;
		for (;;) {
			(void)intern(current.ids, true);
			Length const length = Length(current.length);
			if constexpr (std::floating_point<Length>) atl_assert(length - length == 0);
			out.lengths.push_back(length);
			out.edge_ids.insert(out.edge_ids.end(), current.ids.begin(), current.ids.end());
			out.offsets.push_back(out.edge_ids.size());
			if (out.lengths.size() == k) break;

			work.next_search();
			std::size_t root = 0;
			Key prefix{};
			vertex_id spur = source;
			// Plain Yen spurs from every root; Lawler starts at the parent's deviation.
			std::size_t first_spur = 0;
			if constexpr (UsesLawler) first_spur = current.deviation;
			for (std::size_t i = 0; i < current.ids.size(); ++i) {
				if (i >= first_spur) {
					// The roots are simple: the sum of their outgoing degrees is
					// at most m, even when the candidate trie is much larger.
					for (auto const &[id, child] : trie[root].children)
						if (trie[child].is_accepted) work.banned_edge[id] = work.epoch;
					if (work.template search<has_potential>(spur, target, prefix)) {
						auto suffix = work.path(spur, target);
						std::vector<vertex_id> ids;
						ids.reserve(i + suffix.size());
						for (std::size_t j = 0; j < i; ++j) ids.push_back(current.ids[j]);
						ids.insert(ids.end(), suffix.begin(), suffix.end());
						auto const leaf = intern(ids, false);
						if (!trie[leaf].is_candidate) {
							trie[leaf].is_candidate = true;
							candidates.push_back({Key(work.distance[target]), std::move(ids), i});
							std::ranges::push_heap(candidates, compare);
						}
					}
				}
				auto const edge = current.ids[i];
				root = trie[root].children.find(edge)->second;
				prefix = atl::graph::detail::walk_add(prefix, work.edges[edge].weight);
				work.banned_vertex[spur] = work.epoch;
				spur = work.edges[edge].to;
			}
			if (candidates.empty()) break;
			std::ranges::pop_heap(candidates, compare);
			current = std::move(candidates.back());
			candidates.pop_back();
		}
	}
}
