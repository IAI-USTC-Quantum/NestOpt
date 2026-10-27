#ifndef NET_GIANT_NODE_HPP
#define NET_GIANT_NODE_HPP

#include "traits.hpp"
#include "concepts.hpp"
#include <hash/hash.hpp>
#include <timer/timer.hpp>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <map>
#include <set>
#include <memory>
#include <stdexcept>
#include <vector>
#include <unordered_map>
#include <unordered_set>

//todo: trace

namespace net {


	template <typename NetType>
	class GiantNode {
	public:

		using NodeType = typename NetType::NodeType;
		using NodeKeyType = typename NetType::NodeKeyType;
		using NodeKeySetType = typename NetType::NodeKeySetType;
		using NodeValType = typename NetType::NodeValType;
		using EdgeKeyType = typename NetType::EdgeKeyType;
		using EdgeValType = typename NetType::EdgeValType;
		using TraitType = typename NetType::TraitType;

		NodeValType val;
		std::vector<typename NodeType::IndConstItrType> inds;

		GiantNode() = default;
		GiantNode(const NodeValType & v) : val(v){};
		GiantNode(const NodeType & n) : val(n.val) {
			inds.reserve(n.inds.size());
			for (auto ind_itr = n.inds.begin(); ind_itr != n.inds.end(); ++ind_itr)
				inds.push_back(ind_itr);
		};
		// copy constructor
		GiantNode(const GiantNode<NetType> &) = default;
		// copy assignment
		GiantNode<NetType> & operator=(const GiantNode<NetType> &) = default;
		// move constructor
		GiantNode(GiantNode<NetType> &&) = default;
		// move assignment
		GiantNode<NetType> & operator=(GiantNode<NetType> &&) = default;

		void set_tag(int a) const{

			for (auto & ind_itr : inds)
				ind_itr->second.edge_itr->tag = a;
		}

		void change_tag(int a, int b) const{

			for (auto & ind_itr : inds)
				if(ind_itr->second.edge_itr->tag == a)
					ind_itr->second.edge_itr->tag = b;
		}
		template <typename Action>
		void const_visit_ind(Action && action) const{

			for (auto & ind_itr : inds)
				action(ind_itr,ind_itr->second.edge_itr->tag);
		}
		template <typename Action>
		void visit_ind(Action && action){

			for (auto & ind_itr : inds)
				action(ind_itr,ind_itr->second.edge_itr->tag);
		}

	};

	// generated a giant node with correct indices and null value
	template <typename NodeType>
	GiantNode<typename NodeType::NetType> generate_giantnode_fake(const NodeType & n){
		GiantNode<typename NodeType::NetType> res;
		res.inds.reserve(n.inds.size());
		for (auto ind_itr = n.inds.begin(); ind_itr != n.inds.end(); ++ind_itr)
			res.inds.push_back(ind_itr);

		return res;
	}

	// generated a giant node with correct indices and null value
	template <typename NetType>
	GiantNode<NetType> generate_giantnode_fake(const NetType & l, const typename NetType::NodeKeySetType & key_set){

		GiantNode<NetType> res;
		std::size_t reserve_size = 0;
		for (auto & key : key_set)
			reserve_size += l.at(key).inds.size();
		res.inds.reserve(reserve_size);
		for (auto & key : key_set)
			for (auto ind_itr = l.at(key).inds.begin(); ind_itr != l.at(key).inds.end(); ++ind_itr){
				if(ind_itr->second.edge_size() == 1 || !key_set.contains(ind_itr->second.nb_key()))
					res.inds.push_back(ind_itr);
			}

		return res;
	}


	template <typename GiantNode, typename absorb_type, typename contract_type>
		requires AbsorbCallback<absorb_type, typename GiantNode::NodeValType, typename GiantNode::EdgeValType, typename GiantNode::EdgeKeyType> &&
		         ContractCallback<contract_type, typename GiantNode::NodeValType, typename GiantNode::EdgeKeyType>
	GiantNode giantnode_contract(const GiantNode & n1, const GiantNode & n2, absorb_type && absorb_fun, contract_type && contract_fun) {
		std::unordered_set<
			std::pair<typename GiantNode::EdgeKeyType, typename GiantNode::EdgeKeyType>,
			general_hash::hash<std::pair<typename GiantNode::EdgeKeyType, typename GiantNode::EdgeKeyType>>> ind_pairs;

		GiantNode res(n1.val);
		res.inds.reserve(n1.inds.size() + n2.inds.size());
		n1.set_tag(0);
		n2.set_tag(1);
		n1.change_tag(1,2);

		for (auto & ind_itr : n1.inds)
			if(ind_itr->second.edge_itr->tag == 0)
				res.inds.push_back(ind_itr);
			else if(ind_itr->second.edge_itr->tag == 2){
				ind_pairs.insert({ind_itr->first, ind_itr->second.nb_ind()->first});
				res.val = absorb_fun(res.val, ind_itr->second.val, ind_itr->first);
			}

		for (auto & ind_itr : n2.inds)
			if(ind_itr->second.edge_itr->tag == 1)
				res.inds.push_back(ind_itr);

		res.val = contract_fun(res.val, n2.val, ind_pairs);

		return res;
	}

	// contract giant nodes that gives correct indices and null value
	template <typename GiantNode>
	GiantNode giantnode_fake_contract(const GiantNode & n1, const GiantNode & n2) {

		GiantNode res(n1.val);
		res.inds.reserve(n1.inds.size() + n2.inds.size());
		n1.set_tag(0);
		n2.set_tag(1);

		for (auto & ind_itr : n1.inds)
			if(ind_itr->second.edge_itr->tag == 0)
				res.inds.push_back(ind_itr);
			else
				ind_itr->second.edge_itr->tag = 0;

		for (auto & ind_itr : n2.inds)
			if(ind_itr->second.edge_itr->tag == 1)
				res.inds.push_back(ind_itr);

		return res;
	}
}
#endif
