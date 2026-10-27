#ifndef NET_NETWORK_IO_HPP
#define NET_NETWORK_IO_HPP

#include "network.hpp"
#include "node.hpp"
#include <map>
#include <vector>

namespace net {

	// text output
	template <typename OS, typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	OS && output_node_text(OS && os, const Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & s) {
		os << s.inds.size() << ' ';
		for (auto & i : s.inds) {
			Trait::edgekey_write_text(os, i.first);
			os << ' ';
			os << *(i.second.edge_order);
			os << ' ';
			Trait::edgeval_write_text(os, i.second.val);
			os << ' ';
		}
		Trait::nodekey_write_text(os, s.key);
		os << ' ';
		Trait::nodeval_write_text(os, s.val);
		return std::forward<OS>(os);
	}
	template <typename OS, typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	OS && operator<<(OS && os, const Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & n) {
		os << ' ';
		os << n.edges.size();
		n.edges.set_canonical_order();
		os << ' ';
		os << n.size();
		for (auto & i : n) {
			os << ' ';
			Trait::nodekey_write_text(os, i.first);
			os << ' ';
			output_node_text(os, i.second);
		}
		return std::forward<OS>(os);
	}

	// text input


	template <typename IS, typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	IS && input_node_text(IS && is, Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & s, typename std::map<NodeKey,Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>::iterator s_it, const std::vector<typename Edges<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::iterator> & edge_visiter) {
		std::size_t len;
		is >> len;
		EdgeKey a;
		s.inds.clear();
		for (std::size_t i = 0; i < len; ++i) {
			Trait::edgekey_read_text(is, a);
			int edge_no;
			is >> edge_no;
			//std::cout<<"edgekey is "<<a<<'\n'<<std::flush;
			auto [it,succ] = s.inds.insert({a, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(EdgeVal(),edge_visiter[edge_no],edge_visiter[edge_no]->order,s_it)});
			edge_visiter[edge_no]->push_back(it);
			Trait::edgeval_read_text(is, it->second.val);
		}
		Trait::nodekey_read_text(is, s.key);
		Trait::nodeval_read_text(is, s.val);
		return std::forward<IS>(is);
	}
	template <typename IS, typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	IS && operator>>(IS && is, Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & n) {
		n.clear();
		n.edges.clear();

		std::size_t len_edge;
		is >> len_edge;
		n.edges.resize(len_edge);
		std::vector<typename Edges<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::iterator> edge_visiter(len_edge);
		int i = 0;
		for (auto it = n.edges.begin(); it != n.edges.end(); ++it)
			edge_visiter[i++] = it;


		std::size_t len;
		is >> len;
		NodeKey a;
		for (int i = 0; i < len; ++i) {
			Trait::nodekey_read_text(is, a);
			n.insert({a,Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>()});
			input_node_text(is, n[a] , n.find(a), edge_visiter);
		}
		return std::forward<IS>(is);
	}


	// binary output

	template <typename OS, typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	OS && output_node_bin(OS && os, const Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & s) {
		std::size_t inds_len = s.inds.size();
		ref_io::write_bin(os, inds_len);
		for (auto & i : s.inds) {
			Trait::edgekey_write_bin(os, i.first);
			ref_io::write_bin(os, *(i.second.edge_order));
			Trait::edgeval_write_bin(os, i.second.val);
		}
		Trait::nodekey_write_bin(os, s.key);
		Trait::nodeval_write_bin(os, s.val);
		return std::forward<OS>(os);
	}
	template <typename OS, typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	OS && operator<(OS && os, const Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & n) {
		ref_io::write_bin(os, n.edges.size());
		n.edges.set_canonical_order();
		ref_io::write_bin(os, n.size());
		for (auto & i : n) {
			Trait::nodekey_write_bin(os, i.first);
			output_node_bin(os, i.second);
		}
		return std::forward<OS>(os);
	}


	// binary input

	template <typename IS, typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	IS && input_node_bin(IS && is, Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & s, typename std::map<NodeKey,Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>::iterator s_it, const std::vector<typename Edges<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::iterator> & edge_visiter) {
		std::size_t len;
		ref_io::read_bin(is, len);
		EdgeKey a;
		s.inds.clear();
		for (std::size_t i = 0; i < len; ++i) {
			Trait::edgekey_read_bin(is, a);
			int edge_no;
			ref_io::read_bin(is, edge_no);
			auto [it,succ] = s.inds.insert(std::pair<EdgeKey,Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>(a, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(EdgeVal(),edge_visiter[edge_no],edge_visiter[edge_no]->order,s_it)));
			edge_visiter[edge_no]->push_back(it);
			Trait::edgeval_read_bin(is, it->second.val);
		}
		Trait::nodekey_read_bin(is, s.key);
		Trait::nodeval_read_bin(is, s.val);
		return std::forward<IS>(is);
	}
	template <typename IS, typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	IS && operator>(IS && is, Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & n) {
		n.clear();
		n.edges.clear();

		std::size_t len_edge;
		ref_io::read_bin(is, len_edge);
		n.edges.resize(len_edge);
		std::vector<typename Edges<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::iterator> edge_visiter(len_edge);
		int i = 0;
		for (auto it = n.edges.begin(); it != n.edges.end(); ++it)
			edge_visiter[i++] = it;
		
		std::size_t len;
		ref_io::read_bin(is, len);
		NodeKey a;
		for (int i = 0; i < len; ++i) {
			Trait::nodekey_read_bin(is, a);
			n.insert({a,Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>()});
			input_node_bin(is, n[a], n.find(a), edge_visiter);
		}
		return std::forward<IS>(is);
	}

} // namespace net
#endif
