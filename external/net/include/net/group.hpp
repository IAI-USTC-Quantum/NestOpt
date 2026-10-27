#ifndef NET_GROUP_HPP
#define NET_GROUP_HPP

#include "network.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <map>
#include <set>

namespace net {
	template <typename NetType>
	struct group {
		// constructor
		group() = default;
		group(NetType & n){
			net = &n;
		}
		// copy constructor
		group(const group<NetType> &) = default;
		// copy assignment
		group<NetType> & operator=(const group<NetType> &) = default;
		// move constructor
		group(group<NetType> &&) = default;
		// move assignment
		group<NetType> & operator=(group<NetType> &&) = default;
		// destructor
		//~network();

		void belong(NetType & n){
			net = &n;
		}

		template <typename absorb_type, typename contract_type>
		void absorb(const typename NetType::NodeKeyType & key, absorb_type && absorb_fun, contract_type && contract_fun) {
			if(contains.size()>0)
				val = giantnode_contract(typename NetType::GiantNodeType(net->at(key)), val, absorb_fun, contract_fun);
			else
				val = typename NetType::GiantNodeType(net->at(key));
			contains.push_back(net->find(key));
		}

		void take(const typename NetType::NodeKeyType & key) {
			contains.push_back(net->find(key));
		}

		void clear(){
			contains.clear();
			val = typename NetType::GiantNodeType();
		}

		std::string gviz(const std::string & title, const bool label_bond, const std::map<typename NetType::NodeKeyType,std::pair<int,int>, typename NetType::TraitType::nodekey_less> & pos) const {
			std::set<typename NetType::NodeKeyType, typename NetType::TraitType::nodekey_less> group_nodes;
			for(const auto & it : contains)
				group_nodes.insert(it->first);
			return net->gviz(title, label_bond, {group_nodes}, pos);
		}

		typename NetType::NodeValType & value() & {
			return val.val;
		}
		const typename NetType::NodeValType & value() const & {
			return val.val;
		}
		typename NetType::NodeValType && value() && {
			return val.val;
		}

		NetType * net;
		typename NetType::GiantNodeType val;
		typename NetType::IterNodeVecType contains;
	};

	template <typename NetType, typename absorb_type, typename contract_type>
	group<NetType> group_contract( group<NetType> & G1, group<NetType> & G2, absorb_type && absorb_fun, contract_type && contract_fun) {
		if(G1.contains.size()==0)
			return G2;
		if(G2.contains.size()==0)
			return G1;
		group<NetType> G3;
		G3.net = G1.net;
		G3.contains = G1.contains;
		G3.contains.insert(G3.contains.end(), G2.contains.begin(), G2.contains.end());
		G3.val = giantnode_contract(G1.val, G2.val, absorb_fun, contract_fun);
		return G3;
	}

} // namespace net
#endif
