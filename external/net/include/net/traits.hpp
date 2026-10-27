#ifndef NET_TRAITS_HPP
#define NET_TRAITS_HPP
#include <ref_io/ref_io.hpp>
#include <istream>
#include <ostream>
#include <set>
#include <string>
#include <utility>

namespace net {

	using stdEdgeKey = std::string;
	// using stdEdgeKey=std::pair<std::string,std::string>;

	template <typename EdgeKey>
	struct base_edgekey_traits {
		static std::string edgekey_brief(const EdgeKey & edgekey) {
			std::stringstream a;
			ref_io::write_text(a, edgekey);
			return a.str();
		}
		using edgekey_less = std::less<EdgeKey>;

		template <typename OS>
		static OS && edgekey_write_text(OS && os, const EdgeKey & edgekey) {
			ref_io::write_text(os, edgekey);
			return std::forward<OS>(os);
		}
		template <typename IS>
		static IS && edgekey_read_text(IS && is, EdgeKey & edgekey) {
			ref_io::read_text(is, edgekey);
			return std::forward<IS>(is);
		}
		template <typename OS>
		static OS && edgekey_write_bin(OS && os, const EdgeKey & edgekey) {
			ref_io::write_bin(os, edgekey);
			return std::forward<OS>(os);
		}
		template <typename IS>
		static IS && edgekey_read_bin(IS && is, EdgeKey & edgekey) {
			ref_io::read_bin(is, edgekey);
			return std::forward<IS>(is);
		}
	};

	template <typename NodeKey>
	struct base_nodekey_traits {
		static std::string nodekey_brief(const NodeKey & nodekey) {
			std::stringstream a;
			ref_io::write_text(a, nodekey);
			return a.str();
		}
		using nodekey_less = std::less<NodeKey>;
		template <typename OS>
		static OS && nodekey_write_text(OS && os, const NodeKey & nodekey) {
			ref_io::write_text(os, nodekey);
			return std::forward<OS>(os);
		}
		template <typename IS>
		static IS && nodekey_read_text(IS && is, NodeKey & nodekey) {
			ref_io::read_text(is, nodekey);
			return std::forward<IS>(is);
		}
		template <typename OS>
		static OS && nodekey_write_bin(OS && os, const NodeKey & nodekey) {
			ref_io::write_bin(os, nodekey);
			return std::forward<OS>(os);
		}
		template <typename IS>
		static IS && nodekey_read_bin(IS && is, NodeKey & nodekey) {
			ref_io::read_bin(is, nodekey);
			return std::forward<IS>(is);
		}
	};

	template <typename EdgeVal>
	struct base_edgeval_traits {
		template <typename OS>
		static OS && edgeval_write_text(OS && os, const EdgeVal & edgeval) {
			ref_io::write_text(os, edgeval);
			return std::forward<OS>(os);
		}
		template <typename IS>
		static IS && edgeval_read_text(IS && is, EdgeVal & edgeval) {
			ref_io::read_text(is, edgeval);
			return std::forward<IS>(is);
		}
		template <typename OS>
		static OS && edgeval_write_bin(OS && os, const EdgeVal & edgeval) {
			ref_io::write_bin(os, edgeval);
			return std::forward<OS>(os);
		}
		template <typename IS>
		static IS && edgeval_read_bin(IS && is, EdgeVal & edgeval) {
			ref_io::read_bin(is, edgeval);
			return std::forward<IS>(is);
		}
	};

	template <typename NodeVal>
	struct base_nodeval_traits {
		template <typename OS>
		static OS && nodeval_write_text(OS && os, const NodeVal & nodeval) {
			ref_io::write_text(os, nodeval);
			return std::forward<OS>(os);
		}
		template <typename IS>
		static IS && nodeval_read_text(IS && is, NodeVal & nodeval) {
			ref_io::read_text(is, nodeval);
			return std::forward<IS>(is);
		}
		template <typename OS>
		static OS && nodeval_write_bin(OS && os, const NodeVal & nodeval) {
			ref_io::write_bin(os, nodeval);
			return std::forward<OS>(os);
		}
		template <typename IS>
		static IS && nodeval_read_bin(IS && is, NodeVal & nodeval) {
			ref_io::read_bin(is, nodeval);
			return std::forward<IS>(is);
		}
	};

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey>
	struct base_traits :
			base_nodeval_traits<NodeVal>,
			base_edgeval_traits<EdgeVal>,
			base_nodekey_traits<NodeKey>,
			base_edgekey_traits<EdgeKey> {};

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey>
	struct default_traits : base_traits<NodeVal, EdgeVal, NodeKey, EdgeKey> {};

	template <typename NodeVal, typename EdgeVal>
	struct default_traits<NodeVal, EdgeVal, std::string, std::string> : base_traits<NodeVal, EdgeVal, std::string, std::string> {
		static std::string edgekey_brief(const std::string & e) {
			return e.substr(e.find('.') + 1);
		}
	};


} // namespace net

#endif