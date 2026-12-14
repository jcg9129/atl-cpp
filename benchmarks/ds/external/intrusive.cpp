/** @file
 * @brief Boost.Intrusive maps with adapter-owned, individually allocated nodes.
 * Boost is distributed under the Boost Software License 1.0.
 */
#include <boost/intrusive/avl_set.hpp>
#include <boost/intrusive/avl_set_hook.hpp>
#include <boost/intrusive/bs_set_hook.hpp>
#include <boost/intrusive/splay_set.hpp>
#include <boost/intrusive/treap_set.hpp>
#include <boost/version.hpp>
#include <memory>
#include <random>
#include "ds.hpp"

namespace ds_bench {
	namespace bi = boost::intrusive;

	template<bool HasPriority>
	struct priority_data {};

	template<>
	struct priority_data<true> {
		std::uint32_t priority;
	};

	template<typename Hook, bool HasPriority = false>
	struct owned_node : Hook, priority_data<HasPriority> {
		static constexpr bool has_priority = HasPriority;
		int key;
		value v;

		owned_node(int k, value mapped) : key(k), v(mapped) {}
	};

	struct key_less {
		template<typename Node>
		bool operator()(Node const &a, Node const &b) const { return a.key < b.key; }

		template<typename Node>
		bool operator()(int a, Node const &b) const { return a < b.key; }

		template<typename Node>
		bool operator()(Node const &a, int b) const { return a.key < b; }
	};

	struct priority_less {
		template<typename Node>
		bool operator()(Node const &a, Node const &b) const { return a.priority < b.priority; }
	};

	template<typename Tree>
	struct intrusive_map {
		using node = typename Tree::value_type;
		Tree tree;
		std::mt19937 rng{1};

		~intrusive_map() {
			tree.clear_and_dispose([](node *p) { delete p; });
		}

		void assign(int key, value v) {
			auto it = tree.find(key, key_less{});
			if (it != tree.end()) {
				it->v = v;
				return;
			}
			auto p = std::make_unique<node>(key, v);
			if constexpr (node::has_priority) p->priority = std::uint32_t(rng());
			tree.insert(*p);
			p.release();
		}

		bool erase(int key) {
			return tree.erase_and_dispose(key, key_less{}, [](node *p) { delete p; }) != 0;
		}

		value find(int key) {
			auto it = tree.find(key, key_less{});
			return it == tree.end() ? 0 : it->v;
		}

		template<typename Visit>
		void visit(Visit fn) const {
			for (auto const &p : tree) fn(p.key, p.v);
		}
	};

	template<typename Tree>
	checksum run_intrusive(std::vector<operation> const &ops) {
		intrusive_map<Tree> tree;
		return replay_map<map_workload::basic>(tree, ops);
	}

	checksum intrusive_run(std::vector<operation> const &ops, intrusive_kind kind) {
		using bst_node = owned_node<bi::bs_set_base_hook<>>;
		using treap_node = owned_node<bi::bs_set_base_hook<>, true>;
		using avl_node = owned_node<bi::avl_set_base_hook<>>;
		switch (kind) {
		case intrusive_kind::treap:
			return run_intrusive<bi::treap_set<treap_node, bi::compare<key_less>, bi::priority<priority_less>>>(ops);
		case intrusive_kind::splay:
			return run_intrusive<bi::splay_set<bst_node, bi::compare<key_less>>>(ops);
		default:
			return run_intrusive<bi::avl_set<avl_node, bi::compare<key_less>>>(ops);
		}
	}

	std::string intrusive_version() { return " [Boost " + std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100) + "]"; }
}
