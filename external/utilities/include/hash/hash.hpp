#ifndef UTIL_HASH_HPP
#define UTIL_HASH_HPP
#include <cstddef>
#include <functional>
#include <tuple>
#include <utility>

namespace general_hash {

	inline void hash_combine(std::size_t &) {}

	template <typename T>
	struct hash : std::hash<T> {};

	template <typename T, typename... Rest>
	void hash_combine(std::size_t &seed, const T &value, const Rest &...rest) {
		seed ^= hash<T>{}(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
		hash_combine(seed, rest...);
	}

	template <typename U, typename V>
	struct hash<std::pair<U, V>> {
		std::size_t operator()(const std::pair<U, V> &vals) const {
			std::size_t seed = 0;
			hash_combine(seed, vals.first, vals.second);
			return seed;
		}
	};

	template <typename... Args>
	struct hash<std::tuple<Args...>> {
		std::size_t operator()(const std::tuple<Args...> &vals) const {
			return std::apply(
				[](const Args &...args) {
					std::size_t seed = 0;
					hash_combine(seed, args...);
					return seed;
				},
				vals);
		}
	};

} // namespace general_hash

#endif
