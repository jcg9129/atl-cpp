#include <concepts>
#include <type_traits>
#include "support.hpp"

// 0 mirrors B-tree's find/at/insert_prepared; 1 mirrors splay's
// at/splay_exact/descend and insert/pool::make. No atl headers or tree engine.
#ifndef I140_SPLAY
#define I140_SPLAY 0
#endif

namespace {
	bool entered = false;

	template<typename Lookup, typename Key, typename Compare>
	concept ordered_lookup_key = std::same_as<Lookup, Key> || std::convertible_to<Lookup const &, Key>;

	template<typename Key, typename Value, typename Compare = std::less<>>
	class map_shape {
		static constexpr bool has_value = !std::is_void_v<Value>;

		struct pool {
			Value stored = i140::value(100);

			bool make(Key key, Value value = {}) {
				i140::require(key.size() == 52 && value == stored, "pool::make arguments");
				return true;
			}
		} storage;

		pool *pool_ = &storage;

		template<ordered_lookup_key<Key, Compare> Lookup>
		static decltype(auto) as_lookup(Lookup const &key) {
			if constexpr (std::same_as<Lookup, Key>)
				return (key);
			else
				return Key(key);
		}

		template<typename Probe>
		static unsigned descend(pool &p, unsigned root, Probe &&probe) {
			return std::forward<Probe>(probe)(p, root);
		}

		template<ordered_lookup_key<Key, Compare> Lookup>
		unsigned splay_exact(Lookup const &key) {
			return descend(*pool_, 1, [&key](pool &, unsigned root) { return key.empty() ? 0U : root; });
		}

		bool insert_prepared(unsigned route, Key &key, Value &value, bool assign) {
			i140::require(route == 1 && key.size() == 52 && value == storage.stored && !assign, "insert_prepared arguments");
			return true;
		}

	public:
		template<ordered_lookup_key<Key, Compare> Lookup = Key, typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		[[nodiscard]] V const *find(Lookup const &key) const {
			i140::require(!as_lookup(key).empty(), "find key");
			return &storage.stored;
		}

		template<ordered_lookup_key<Key, Compare> Lookup = Key, typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		[[nodiscard]] V const &at(Lookup const &key)
#if !I140_SPLAY
			const
#endif
		{
			std::puts("at() returning reference from template skeleton");
#if I140_SPLAY
			i140::require(splay_exact(as_lookup(key)) != 0, "splay lookup");
			return pool_->stored;
#else
			return *find(key);
#endif
		}

		template<typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		bool insert(Key key, std::type_identity_t<V> value) {
			entered = true;
			std::puts("callee entered (constrained member template)");
#if I140_SPLAY
			// Real splay insert also searches first, then moves into make.
			(void)splay_exact(key);
			return pool_->make(std::move(key), std::move(value));
#else
			return insert_prepared(1, key, value, false);
#endif
		}
	};

	void run(unsigned nth) {
		map_shape<std::string, std::string> values;
		auto const key = i140::value(9000);
		auto const old_key = i140::value(0);
		auto operation = [&](auto &current) { current.insert(key, current.at(old_key)); };
		bool const failed = i140::invoke_operation(nth, values, operation);
		i140::require(failed == (nth != 0), "expected argument copy to fail");
		i140::require(entered == !failed, "callee must not run on argument-copy failure");
		i140::require(values.at(old_key) == i140::value(100), "source unchanged");
		std::puts("source verified; destroying skeleton");
	}
}

int main(int argc, char **argv) {
	return i140::main(static_cast<unsigned>(argc), argv, I140_SPLAY ? "V2 splay shape" : "V2 B-tree shape", run);
}
