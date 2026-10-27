#ifndef NET_CONCEPTS_HPP
#define NET_CONCEPTS_HPP

#include <unordered_set>
#include <utility>
#include <hash/hash.hpp>

namespace net {

	// Callback concepts for absorb / contract
	template <typename F, typename NodeVal, typename EdgeVal, typename EdgeKey>
	concept AbsorbCallback = requires(const NodeVal & n, const EdgeVal & e, const EdgeKey & k, F f) {
		{ f(n, e, k) } -> std::convertible_to<NodeVal>;
	};

	template <typename F, typename NodeVal, typename EdgeKey>
	concept ContractCallback = requires(
		const NodeVal & n1,
		const NodeVal & n2,
		const std::unordered_set<std::pair<EdgeKey, EdgeKey>, general_hash::hash<std::pair<EdgeKey, EdgeKey>>> & pairs,
		F f)
	{
		{ f(n1, n2, pairs) } -> std::convertible_to<NodeVal>;
	};

	// Generic mapping concepts (for fmap, gfmap, fope, doubles)
	template <typename F, typename In, typename Out>
	concept UnaryMap = requires(const In & v, F f) {
		{ f(v) } -> std::convertible_to<Out>;
	};

	template <typename F, typename In1, typename In2, typename Out>
	concept BinaryMap = requires(const In1 & a, const In2 & b, F f) {
		{ f(a, b) } -> std::convertible_to<Out>;
	};

	// Visitor concepts (for visit)
	template <typename F, typename NodeKey, typename NodeVal>
	concept MutableNodeVisitor = requires(const NodeKey & k, NodeVal & v, F f) {
		f(k, v);
	};

	template <typename F, typename NodeKey, typename EdgeKey, typename EdgeVal>
	concept MutableEdgeVisitor = requires(const NodeKey & nk, const EdgeKey & ek, EdgeVal & ev, F f) {
		f(nk, ek, ev);
	};

	template <typename F, typename NodeKey, typename EdgeKey, typename EdgeVal>
	concept MutablePairEdgeVisitor = requires(const NodeKey & nk1, const NodeKey & nk2, const EdgeKey & ek1, const EdgeKey & ek2, EdgeVal & ev, F f) {
		f(nk1, nk2, ek1, ek2, ev);
	};

	template <typename F, typename NodeKey, typename NodeVal>
	concept ConstNodeVisitor = requires(const NodeKey & k, const NodeVal & v, F f) {
		f(k, v);
	};

	template <typename F, typename NodeKey, typename EdgeKey, typename EdgeVal>
	concept ConstEdgeVisitor = requires(const NodeKey & nk, const EdgeKey & ek, const EdgeVal & ev, F f) {
		f(nk, ek, ev);
	};

	template <typename F, typename NodeKey, typename EdgeKey, typename EdgeVal>
	concept ConstPairEdgeVisitor = requires(const NodeKey & nk1, const NodeKey & nk2, const EdgeKey & ek1, const EdgeKey & ek2, const EdgeVal & ev, F f) {
		f(nk1, nk2, ek1, ek2, ev);
	};

} // namespace net
#endif
