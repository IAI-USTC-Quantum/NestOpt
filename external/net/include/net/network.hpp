#ifndef NET_NETWORK_HPP
#define NET_NETWORK_HPP

#include "option.hpp"
#include "node.hpp"
#include "giant_node.hpp"
#include "traits.hpp"
#include "concepts.hpp"
#include <hash/hash.hpp>
#include <tree/tree.hpp>
#include <assert/assert.hpp>
#include <draw_gviz/draw_gviz.hpp>
#include <timer/timer.hpp>
#include <cstdlib>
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

	struct no_absorb {
		template <typename NodeVal, typename EdgeVal, typename EdgeKey>
		NodeVal operator()(const NodeVal & ten1, const EdgeVal & ten2, const EdgeKey & ind) const {
			return ten1;
		}
	};

	struct empty_contract {
		template <typename NodeVal, typename EdgeVal, typename IndType>
		NodeVal operator()(const NodeVal & ten1, const NodeVal & ten2, const IndType & inds) const {
			return NodeVal();
		}
	};

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey>
	struct default_traits;

	/**
	 * \brief 网络包含格点和格点上的半边，两个半边可以相连接
	 *
	 * 每个格点和半边拥有一个名字，网络可以通过格点名称寻找格点和半边
	 * \see node, ind
	 * \tparam NodeVal 每个格点中附着的信息类型
	 * \tparam EdgeVal 每个边上附着的信息类型
	 * \tparam NodeKey 格点名字的类型
	 * \tparam EdgeKey 边的名字的类型
	 * \tparam Trait 以上类型的特征，包括输入输出和比较
	 */

	template <
			typename NodeVal,
			typename EdgeVal,
			typename NodeKey = std::string,
			typename EdgeKey = stdEdgeKey,
			typename Trait = default_traits<NodeVal, EdgeVal, NodeKey, EdgeKey>>
	class Network : public std::map<NodeKey, Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>,typename Trait::nodekey_less> {

		/**
		 * \brief 网络的字符串输出
		 */
		template <typename OS, typename NodeVal1, typename EdgeVal1, typename NodeKey1, typename EdgeKey1, typename Trait1>
		friend OS && operator<<(OS &&, const Network<NodeVal1, EdgeVal1, NodeKey1, EdgeKey1, Trait1> &);

		/**
		 * \brief 网络的字符串输入
		 */
		template <typename IS, typename NodeVal1, typename EdgeVal1, typename NodeKey1, typename EdgeKey1, typename Trait1>
		friend IS && operator>>(IS &&, Network<NodeVal1, EdgeVal1, NodeKey1, EdgeKey1, Trait1> &);

		/**
		 * \brief 网络的二进制输出
		 */
		template <typename OS, typename NodeVal1, typename EdgeVal1, typename NodeKey1, typename EdgeKey1, typename Trait1>
		friend OS && operator<(OS &&, const Network<NodeVal1, EdgeVal1, NodeKey1, EdgeKey1, Trait1> &);

		/**
		 * \brief 网络的二进制输出
		 */
		template <typename IS, typename NodeVal1, typename EdgeVal1, typename NodeKey1, typename EdgeKey1, typename Trait1>
		friend IS && operator>(IS &&, Network<NodeVal1, EdgeVal1, NodeKey1, EdgeKey1, Trait1> &);

	public:
		using IterNode = typename Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::iterator;
		using NodeType = Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>;
		using NodeKeyType = NodeKey;
		using NodeKeySetType = std::set<NodeKey, typename Trait::nodekey_less>;
		using IterNodeVecType = std::vector<IterNode>;
		using NodeValType = NodeVal;
		using EdgeKeyType = EdgeKey;
		using EdgeValType = EdgeVal;
		using TraitType = Trait;
		using GiantNodeType = GiantNode<Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>;
		using EdgeType = Edge<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>;
		using EdgesType = Edges<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>;
		using NetworkType = Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>;

		EdgesType edges;	//

		// constructor
		Network() = default;
		// copy constructor
		Network(const NetworkType & N){
			std::map<NodeKey, NodeType,typename Trait::nodekey_less>::operator=(N);
			set_link();
		}
		// copy assignment
		NetworkType & operator=(const NetworkType & N){
			if (this != &N) {
				std::map<NodeKey, NodeType,typename Trait::nodekey_less>::operator=(N);
				set_link();
			}
			return *this;
		}
		// move constructor
		Network(NetworkType &&) = default;
		// move assignment
		NetworkType & operator=(NetworkType &&) = default;
		// destructor
		//~Network();


		// /**
		//  * \brief 向info追加信息，对左值不改变原来的对象的info
		//  */
		// Network append_info(const Info & ni) const &{
		// 	Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> res = *this;
		// 	res.info = info + ni;
		// 	return res;
		// }

		// Network && append_info(const Info & ni) && {
		// 	info = info + ni;
		// 	return std::move(*this);
		// }


		/**
		 * \brief 加一个格点，返回这个格点的iterator
		 */
		IterNode add(const NodeKey & nodekey){
			auto [s1, succ1] = this->insert(make_pair(nodekey, NodeType(nodekey)));
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , succ1, "node " + NODE_STRING(nodekey) + " already exists!")
			return s1;
		}

		/**
		 * \brief 加一个格点，返回这个格点的iterator
		 */
		IterNode add(const NodeKey & nodekey, const NodeVal & nodeval){
			auto [s1, succ1] = this->insert(make_pair(nodekey, NodeType(nodekey,nodeval)));
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , succ1, "node " + NODE_STRING(nodekey) + " already exists!")
			return s1;
		}


		/**
		 * \brief 加一个格点，返回这个格点的iterator
		 */
		IterNode add(const NodeKey & nodekey, const NodeVal & nodeval, const std::vector<EdgeKey> & eg){
			auto [it, succ1] = this->insert(make_pair(nodekey, NodeType(nodekey,nodeval)));
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , succ1, "node " + NODE_STRING(nodekey) + " already exists!")
			for (auto & s:eg)
				it->second.add_ind(edges,it,s,EdgeVal());
			return it;
		}
		/**
		 * \brief 加一个格点，返回这个格点的iterator
		 */
		IterNode add(const NodeKey & nodekey, const NodeVal & nodeval, const std::map<EdgeKey,EdgeVal,typename Trait::edgekey_less> & egs) {
			auto [it, succ1] = this->insert(make_pair(nodekey, NodeType(nodekey,nodeval)));
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , succ1, "node " + NODE_STRING(nodekey) + " already exists!")
			for (auto & s:egs)
				it->second.add_ind(edges,it,s.first,s.second);
			return it;
		}

		/**
		 * \brief 加一条边
		 */
		void add_edge(const NodeKey & nodekey1, const NodeKey & nodekey2, const EdgeKey & ind1, const EdgeKey & ind2, const EdgeVal & edgeval = EdgeVal()){

			auto node_itr1 = this->find(nodekey1);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr1 != this->end(), "node " + NODE_STRING(nodekey1) + " is not found!")
			auto node_itr2 = this->find(nodekey2);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr2 != this->end(), "node " + NODE_STRING(nodekey2) + " is not found!")

			add_edge_node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edges,node_itr1,node_itr2,ind1,ind2,edgeval);
		}

		/**
		 * \brief 加一条边
		 */
		void add_edge(IterNode it1, IterNode it2, const EdgeKey & ind1, const EdgeKey & ind2, const EdgeVal & edgeval = EdgeVal()){
			// std::cout<<"this is called \n";
			// std::cout<<edgeval<<" \n";
			add_edge_node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edges,it1,it2,ind1,ind2,edgeval);
		}

		void add_hyperedge(const std::vector<std::pair<NodeKey, EdgeKey>> & endpoints, const EdgeVal & edgeval = EdgeVal(), bool open = false){
			std::vector<std::pair<IterNode, EdgeKey>> resolved;
			resolved.reserve(endpoints.size());
			for (const auto & [nodekey, indkey] : endpoints) {
				auto node_itr = this->find(nodekey);
				UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr != this->end(), "node " + NODE_STRING(nodekey) + " is not found!")
				resolved.emplace_back(node_itr, indkey);
			}
			add_hyperedge_node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edges, resolved, edgeval, open);
		}

		void add_hyperedge(const std::vector<std::pair<IterNode, EdgeKey>> & endpoints, const EdgeVal & edgeval = EdgeVal(), bool open = false){
			add_hyperedge_node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edges, endpoints, edgeval, open);
		}

		/**
		 * \brief 连接两条半边
		 */
		void connect_edge(const NodeKey & nodekey1, const NodeKey & nodekey2, const EdgeKey & ind1, const EdgeKey & ind2){
			auto node_itr1 = this->find(nodekey1);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr1 != this->end(), "node " + NODE_STRING(nodekey1) + " is not found!")
			auto node_itr2 = this->find(nodekey2);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr2 != this->end(), "node " + NODE_STRING(nodekey2) + " is not found!")
			connect_edge_node<Trait>(edges,node_itr1,node_itr2,ind1,ind2);
		}

		/**
		 * \brief 连接两条半边
		 */
		void connect_edge(IterNode it1, IterNode it2, const EdgeKey & ind1, const EdgeKey & ind2){
			connect_edge_node<Trait>(edges,it1,it2,ind1,ind2);
		}
		/**
		 * \brief 加一条半边
		 */
		void add_ind(IterNode it, const EdgeKey & ind, const EdgeVal & edgeval = EdgeVal()) {
			it->second.add_ind(edges,it,ind,edgeval);
		}
		
		/**
		 * \brief 加一条半边
		 */
		void add_ind(const NodeKey & nodekey, const EdgeKey & ind, const EdgeVal & edgeval = EdgeVal()) {
			auto node_itr = this->find(nodekey);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr != this->end(), "node " + NODE_STRING(nodekey) + " is not found!")
			node_itr->second.add_ind(edges,node_itr,ind,edgeval);
		}

		/**
		 * \brief 删除一个格点
		 */

		void del(const NodeKey & nodekey){
			auto node_itr = this->find(nodekey);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr != this->end(), "node " + NODE_STRING(nodekey) + " is not found!")

			node_itr->second.delete_ind(edges);
			this->erase(node_itr);
		}
		/**
		 * \brief 删除一个格点
		 */

		void del(IterNode it){
			it->second.delete_ind(edges);
			this->erase(it);
		}

		/**
		 * \brief 删除两个格点之间的所有边
		 */
		void del_edges(IterNode it1, IterNode it2){
			it1->second.delete_edge(edges,[&](auto & ind_itr) { return ind_itr->second.nb_node() == it2;});
		}

		/**
		 * \brief 删除两个格点之间的所有边
		 */

		void del_edges(const NodeKey & nodekey1, const NodeKey & nodekey2){
			auto node_itr1 = this->find(nodekey1);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr1 != this->end(), "node " + NODE_STRING(nodekey1) + " is not found!")

			auto node_itr2 = this->find(nodekey2);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr2 != this->end(), "node " + NODE_STRING(nodekey2) + " is not found!")

			del_edges(node_itr1,node_itr2);
		}

		/**
		 * \brief 删除一个腿连着的边
		 */
		void del_edge(const NodeKey & nodekey, const EdgeKey & ind){
			auto node_itr = this->find(nodekey);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr != this->end(), "node " + NODE_STRING(nodekey) + " is not found!")
			node_itr->second.delete_edge(edges,[&](auto & ind_itr) { return ind_itr->first == ind;});
		}

		/**
		 * \brief 删除一个腿连着的边
		 */
		void del_edge(IterNode it, const EdgeKey & ind){
			it->second.delete_edge(edges,[&](auto & ind_itr) { return ind_itr->first == ind;});
		}

		/**
		 * \brief 删除一个半边
		 */
		void del_ind(const NodeKey & nodekey, const EdgeKey & ind){
			auto node_itr = this->find(nodekey);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr != this->end(), "node " + NODE_STRING(nodekey) + " is not found!")
			node_itr->second.delete_ind(edges,[&](auto & ind_itr) { return ind_itr->first == ind;});
		}

		/**
		 * \brief 删除一个半边
		 */
		void del_ind(IterNode it, const EdgeKey & ind){
			it->second.delete_ind(edges,[&](auto & ind_itr) { return ind_itr->first == ind;});
		}

		/**
		 * \brief 将一个半边组成的边拆开
		 */
		void break_edge(const NodeKey & nodekey, const EdgeKey & ind){
			auto node_itr = this->find(nodekey);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr != this->end(), "node " + NODE_STRING(nodekey) + " is not found!")
			node_itr->second.break_edge(edges,[&](auto & ind_itr) { return ind_itr->first == ind;});
		}

		/**
		 * \brief 将一个半边组成的边拆开
		 */
		void break_edge(IterNode it, const EdgeKey & ind) {
			it->second.break_edge(edges,[&](auto & ind_itr) { return ind_itr->first == ind;});
		}

		EdgeVal & ind_val(const NodeKey & nodekey, const EdgeKey & edgekey) &{
			auto node_itr = this->find(nodekey);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr != this->end(), "node " + NODE_STRING(nodekey) + " is not found!")
			return node_itr->second.ind_val(edgekey);
		}
		const EdgeVal & ind_val(const NodeKey & nodekey, const EdgeKey & edgekey) const &{
			auto node_itr = this->find(nodekey);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr != this->end(), "node " + NODE_STRING(nodekey) + " is not found!")
			return node_itr->second.ind_val(edgekey);
		}

		EdgeVal & ind_val(IterNode it, const EdgeKey & edgekey) &{
			return it->second.ind_val(edgekey);
		}
		const EdgeVal & ind_val(IterNode it, const EdgeKey & edgekey) const &{
			return it->second.ind_val(edgekey);
		}

		/**
		 * \brief 重命名一个格点
		 */

		IterNode rename(const NodeKey & old_key, const NodeKey & new_key) {
			if(old_key == new_key)
				return this->find(old_key);
			else{
				auto node_handle = this->extract(old_key);
				UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , !node_handle.empty(), "node " + NODE_STRING(old_key) + " is not found!")
				node_handle.key() = new_key;

				auto status = this->insert(std::move(node_handle));
				UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , status.inserted, "node " + NODE_STRING(new_key) + " already exists!")
				status.position->second.reset_node(status.position);

				return status.position;
			}
		}
		/**
		 * \brief 重命名一个格点
		 */

		IterNode rename(const IterNode & it, const NodeKey & new_key) {
			if(it->first == new_key)
				return it;
			else{
				auto node_handle = this->extract(it);
				UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , !node_handle.empty(), "node " + NODE_STRING(it->first) + " is not found!")
				node_handle.key() = new_key;

				auto status = this->insert(std::move(node_handle));
				UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , status.inserted, "node " + NODE_STRING(new_key) + " already exists!")
				status.position->second.reset_node(status.position);

				return status.position;
			}
		}

		/**
		 * \brief 重命名一条边
		 */

		void rename_edge(const NodeKey & node_key, const EdgeKey & old_key, const EdgeKey & new_key) {
			auto it = this->find(node_key);
			it->second.rename(old_key,new_key);
		}

		/**
		 * \brief 重命名一条边
		 */

		void rename_edge(const IterNode & it, const EdgeKey & old_key, const EdgeKey & new_key) {
			it->second.rename(old_key,new_key);
		}

		/**
		 * \brief 返回边数目
		 */
		int ind_num(const NodeKey & nk) {
			return (*this)[nk].inds.size();
		}

		/**
		 * \brief 返回边数目
		 */
		int ind_num(const IterNode & it) {
			return it->second.inds.size();
		}

		/**
		 * \brief 利用格点上的信息的函数和边上信息的函数从一个网络得到另一个网络
		 */
		template <typename NetType2, typename F1, typename F2>
			requires std::is_same_v<typename NetType2::NodeKeyType, NodeKey> &&
			         std::is_same_v<typename NetType2::EdgeKeyType, EdgeKey> &&
			         UnaryMap<F1, NodeVal, typename NetType2::NodeValType> &&
			         UnaryMap<F2, EdgeVal, typename NetType2::EdgeValType>
		NetType2 fmap(F1 && f1, F2 && f2) const {

			NetType2 result;
			for (auto & s : *this)
				result[s.first] = s.second.template fmap<typename NetType2::NodeType>(s.first,f1, f2);
			result.set_link();
			return result;
		}
		/**
		 * \brief
		 * 利用格点上的信息的函数和边上信息的函数从一个网络得到另一个网络，同时做sitekey和edgekey的变换
		 */

		template <typename NetType2, typename F1, typename F2, typename F3, typename F4>
			requires UnaryMap<F1, NodeVal, typename NetType2::NodeValType> &&
			         UnaryMap<F2, EdgeVal, typename NetType2::EdgeValType> &&
			         UnaryMap<F3, NodeKey, typename NetType2::NodeKeyType> &&
			         UnaryMap<F4, EdgeKey, typename NetType2::EdgeKeyType>
		NetType2 fmap(F1 && f1, F2 && f2, F3 && f3, F4 && f4) const {

			NetType2 result;
			for (auto & s : *this)
				result[f3(s.first)] = s.second.template fmap<typename NetType2::NodeType>(f3(s.first), f1, f2, f3, f4);
			result.set_link();
			return result;
		}

		/**
		 * \brief
		 * 利用格点上的信息的函数和边上信息的函数从一个网络得到另一个网络
		 */

		template <typename NetType2, typename F1, typename F2>
			requires std::is_same_v<typename NetType2::NodeKeyType, NodeKey> &&
			         std::is_same_v<typename NetType2::EdgeKeyType, EdgeKey> &&
			         UnaryMap<F1, NodeType, typename NetType2::NodeValType> &&
			         BinaryMap<F2, NodeType, EdgeKey, typename NetType2::EdgeValType>
		NetType2 gfmap(F1 && f1, F2 && f2) const {

			NetType2 result;
			for (auto & s : *this)
				result[s.first] = s.second.template gfmap<typename NetType2::NodeType>(s.first, f1, f2);
			result.set_link();
			return result;
		}

		template <typename F1, typename F2, typename F3>
			requires MutableNodeVisitor<F1, NodeKey, NodeVal> &&
			         MutablePairEdgeVisitor<F2, NodeKey, EdgeKey, EdgeVal> &&
			         MutableEdgeVisitor<F3, NodeKey, EdgeKey, EdgeVal>
		void visit(F1 && f1, F2 && f2, F3 && f3) {
			for (auto & s : *this)
				s.second.visit(f1, f2, f3);
		}

		template <typename F1, typename F2, typename F3>
			requires ConstNodeVisitor<F1, NodeKey, NodeVal> &&
			         ConstPairEdgeVisitor<F2, NodeKey, EdgeKey, EdgeVal> &&
			         ConstEdgeVisitor<F3, NodeKey, EdgeKey, EdgeVal>
		void visit(F1 && f1, F2 && f2, F3 && f3) const {
			for (auto & s : *this)
				s.second.visit(f1, f2, f3);
		}

		/**
		 * \brief
		 * 利用函数更新格点和边上的信息
		 */

		template <typename F1, typename F2>
			requires UnaryMap<F1, NodeVal, NodeVal> &&
			         UnaryMap<F2, EdgeVal, EdgeVal>
		void fope(F1 && f1, F2 && f2) {
			for (auto & s : *this)
				s.second.fope(f1, f2);
		}
		/**
		 * \brief
		 * 利用函数更新格点和边上的信息，可用于初始化
		 */

		template <typename F1, typename F2>
			requires UnaryMap<F1, NodeType, NodeVal> &&
			         BinaryMap<F2, NodeType, EdgeKey, EdgeVal>
		void gfope(F1 && f1, F2 && f2) {
			for (auto & s : *this)
				s.second.gfope(f1, f2);
		}


		NetworkType subnet(const NodeKeySetType & scope) const{
			NetworkType res;
			for (auto & s : scope)
				res.insert(std::make_pair(s,this->at(s)));
			res.set_link();
			return res;
		}

		/**
		 * \brief 加一个网络，并连接悬空的腿
		 * unmodified
		 */

		void zip_with(const NetworkType & n,const std::map<std::pair<NodeKey,EdgeKey>,std::pair<NodeKey,EdgeKey>> & legs) {

			n.edges.set_canonical_order();
			auto edge_visiter = edges.expand(n.edges.size());

			for (auto & s : n){
				auto [it,succ]  = this->insert(s);
				for(auto ind_itr = it->second.inds.begin(); ind_itr != it->second.inds.end(); ++ ind_itr){
					ind_itr->second.edge_itr = edge_visiter[*(ind_itr->second.edge_order)];
					ind_itr->second.edge_itr->open = ind_itr->second.edge_itr->open || ind_itr->second.is_open;
					ind_itr->second.edge_itr->push_back(ind_itr);
					ind_itr->second.edge_order = ind_itr->second.edge_itr->order;
					ind_itr->second.node_itr = it;
				}
			}

			for(auto & l:legs)
				connect_edge(l.first.first,l.second.first,l.first.second,l.second.second);
		}
		/**
		 * \brief 替换网络的一部分
		 * unmodified
		 */

		void replace(const std::vector<NodeKey> & ori_sites,const NetworkType & n, const std::map<std::pair<NodeKey,EdgeKey>,std::pair<NodeKey,EdgeKey>> & legs){

			auto n_connect = n;
			std::map<std::pair<NodeKey,EdgeKey>,std::pair<NodeKey,EdgeKey>> zipper;
			for (auto & [oldp,newp] : legs){
				auto old_itr = this->find(oldp.first);
				auto ind_itr = old_itr->second.inds.find(oldp.second);
				if(ind_itr->second.edge_size()==2){
					std::pair<NodeKey,EdgeKey> nbp = {ind_itr->second.nb_key(),ind_itr->second.nb_ind()->first};
					if(legs.contains(nbp))
						n_connect.connect_edge(newp.first,legs.at(nbp).first,newp.second,legs.at(nbp).second);
					else
						zipper[nbp]=newp;
				}
			}
			for (auto & s : ori_sites)
				del(s);
			zip_with(n_connect,zipper);
		}


		template <typename F1, typename F2, typename F3, typename F4>
			requires UnaryMap<F1, NodeVal, NodeVal> &&
			         UnaryMap<F2, EdgeVal, EdgeVal> &&
			         UnaryMap<F3, NodeKey, NodeKey> &&
			         UnaryMap<F4, EdgeKey, EdgeKey>
		void doubles(F1 && f1, F2 && f2, F3 && f3, F4 && f4, bool auto_link = true) {

			std::map<std::pair<NodeKey,EdgeKey>,std::pair<NodeKey,EdgeKey>> zipper;
			if(auto_link)
				for(auto & [k,n] : *this)
					for(auto & [s,b] : n.inds)
						if(b.edge_size() == 1)
							zipper.insert({{k,s},{f3(k),f4(s)}});
			zip_with(fmap<NetworkType>(std::forward<F1>(f1), std::forward<F2>(f2), std::forward<F3>(f3), std::forward<F4>(f4)), zipper);

		}

		/**
		 * \brief 缩并两个格点，以及它们相连的边
		 */
		template <typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		void absorb(
				const NodeKey & nodekey1,
				const NodeKey & nodekey2,
				absorb_type && absorb_fun,
				contract_type && contract_fun) {
			auto node_itr1 = this->find(nodekey1);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr1 != this->end(), "node " + NODE_STRING(nodekey1) + " is not found!")
			auto node_itr2 = this->find(nodekey2);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , node_itr2 != this->end(), "node " + NODE_STRING(nodekey2) + " is not found!")

			node_itr1->second.absorb(edges,node_itr1,node_itr2, absorb_fun, contract_fun);
			this->erase(node_itr2);
		}

		/**
		 * \brief 缩并两个格点，以及它们相连的边
		 */
		template <typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		void absorb(
				IterNode node_itr1,
				IterNode node_itr2,
				absorb_type && absorb_fun,
				contract_type && contract_fun) {
			node_itr1->second.absorb(edges,node_itr1,node_itr2, absorb_fun, contract_fun);
			this->erase(node_itr2);
		}

		/**
		 * \brief 缩并一部分网络（改变网络）
		 */
		template <typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		NodeKey absorb(
				NodeKeySetType part,
				absorb_type && absorb_fun,
				contract_type && contract_fun) {
			if(part.size()==0){
				return NodeKey();
			}else{
				auto it0=part.begin();
				for(auto it =part.begin();it!=part.end();++it){
					if(it!=it0) absorb(*it0,*it,absorb_fun,contract_fun);
				}
				return *it0;
			}
		}

		/**
		 * \brief 缩并一个树（改变网络）
		 */
		template <typename TreeType, typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		IterNode absorb_by_tree_itr(std::shared_ptr<TreeType> ctree, absorb_type && absorb_fun, contract_type && contract_fun){

			#if (NET_CHECK_LEVEL >= 2)
				std::unordered_set<NodeKey> treated;
			#endif
			if (!ctree)
				return this->end();
			else
				return ctree->template reduce<IterNode>(
					[&](TreeType::DataType & v,const IterNode & x,const IterNode & y){
						absorb(x, y, absorb_fun, contract_fun);
						return x;},
					[&](TreeType::DataType & v,const IterNode & x){
						return x;},
					[&](TreeType::DataType & v){
						auto name = absorb(v.node_set, absorb_fun, contract_fun);
						#if (NET_CHECK_LEVEL >= 2)
							for(const auto & t : v.node_set)
								if(treated.contains(t) || !this->contains(t))
									UTIL_ALWAYS_ASSERT("net", true, "incorrect contraction tree")
						#endif
						return this->find(name);
					});
		}

		template <typename TreeType, typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		NodeKey absorb_by_tree(std::shared_ptr<TreeType> ctree, absorb_type && absorb_fun, contract_type && contract_fun){

			if (!ctree)
				return NodeKey();
			else
				return absorb_by_tree_itr(ctree,absorb_fun,contract_fun)->first;

		}

		template <typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		NodeKey absorb_by_path(const std::vector<std::pair<NodeKey,NodeKey>> & path, absorb_type && absorb_fun, contract_type && contract_fun){

			for(auto & sites: path)
					absorb(sites.first,sites.second, absorb_fun, contract_fun);
			
			return path.back().first;
		}
		/**
		 * \brief 缩并整个网络（不改变网络，只得到值）
		 */
		template <typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		GiantNodeType contract_inner(absorb_type && absorb_fun, contract_type && contract_fun) const {
			GiantNodeType tot;
			bool first_time = true;
			// std::cout<<"Network contract process: \n";
			for (auto & [key,node] : *this){
				if(first_time){
					tot = GiantNodeType(node);
					first_time = false;
				}else
					tot = giantnode_contract(tot, GiantNodeType(node), absorb_fun, contract_fun);

				// std::cout<<tot.val << '\n';
			}
			return tot;
		}
		/**
		 * \brief 缩并整个网络（不改变网络，只得到值）
		 */
		template <typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		NodeVal contract(absorb_type && absorb_fun, contract_type && contract_fun) const {
			
			return contract_inner(absorb_fun,contract_fun).val;
		}
		/**
		 * \brief 缩并一部分网络（不改变网络，只得到值）
		 */
		template <typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		GiantNodeType contract_inner(
				const NodeKeySetType & part,
				absorb_type && absorb_fun,
				contract_type && contract_fun) const {
			GiantNodeType tot;
			bool first_time = true;
			for (auto & p : part)
				if(first_time){
					tot = GiantNodeType(this->at(p));
					first_time = false;
				}else
					tot = giantnode_contract(tot, GiantNodeType(this->at(p)), absorb_fun, contract_fun);
			return tot;
		}

		/**
		 * \brief 缩并一部分网络（不改变网络，只得到值）
		 */
		template <typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		NodeVal contract(const NodeKeySetType & part, absorb_type && absorb_fun, contract_type && contract_fun) const{
			return contract_inner(part,absorb_fun,contract_fun).val;
		}

		/**
		 * \brief 缩并一个树（不改变网络，只得到值）
		 */
		template <typename TreeType, typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		NodeVal contract_by_tree(std::shared_ptr<TreeType> ctree, absorb_type && absorb_fun, contract_type && contract_fun) const {

			#if (NET_CHECK_LEVEL >= 2)
				std::unordered_set<NodeKey> treated;
			#endif
			if (!ctree)
				return NodeVal();
			else{
				GiantNodeType tot;
				tot = ctree->template reduce<GiantNodeType>(
					[&](TreeType::DataType & v,const GiantNodeType & x,const GiantNodeType & y){
						return giantnode_contract(x, y, absorb_fun, contract_fun);},
					[&](TreeType::DataType & v,const GiantNodeType & x){
						return x;},
					[&](TreeType::DataType & v){
						#if (NET_CHECK_LEVEL >= 2)
							for(const auto & t : v.node_set)
								if(treated.contains(t) || !this->contains(t))
									UTIL_ALWAYS_ASSERT("net", true, "incorrect contraction tree")
						#endif
						return contract_inner(v.node_set, absorb_fun, contract_fun);
					});
				return tot.val;
			}
		}

		/**
		 * \brief 将格点1分解为格点2和格点3，inds为属于格点3的半边，格点2和格点3通过半边ind2和ind3相连。
		 */

		template <typename split_type>
		std::pair<IterNode,IterNode> split( IterNode s1, const NodeKey & nodekey2, const NodeKey & nodekey3, const std::unordered_set<EdgeKey> & inds_to3, const EdgeKey & ind2, const EdgeKey & ind3, const split_type & split_fun) {
			auto s2 = add(nodekey2);
			auto s3 = add(nodekey3);

			s1->second.transfer_edge(s2, s3, [&](auto & ind_itr) { return !inds_to3.contains(ind_itr->first); });

			EdgeVal env;
			split_fun(s1->second.val, s2->second.val, s3->second.val, inds_to3, ind2, ind3, env);
			add_edge_node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edges,s2,s3,ind2,ind3,env);
			this->erase(s1);
			return {s2, s3};
		}

		/**
		 * \brief 将格点1分解为格点2和格点3，inds为属于格点2的半边，格点2和格点3通过半边ind2和ind3相连。
		 */

		template <typename split_type>
		std::pair<IterNode,IterNode> split2( IterNode s1, const NodeKey & nodekey2, const NodeKey & nodekey3, const std::unordered_set<EdgeKey> & inds_to2, const EdgeKey & ind2, const EdgeKey & ind3, const split_type & split_fun) {
			auto s2 = add(nodekey2);
			auto s3 = add(nodekey3);

			s1->second.transfer_edge(s2, s3, [&](auto & ind_itr) { return inds_to2.contains(ind_itr->first); });

			EdgeVal env;
			split_fun(s1->second.val, s3->second.val, s2->second.val, inds_to2, ind3, ind2, env);
			add_edge_node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edges,s2,s3,ind2,ind3,env);
			this->erase(s1);
			return {s2, s3};
		}
		/**
		 * \brief 将格点1分解为格点2和格点3，inds为属于格点3的半边，格点2和格点3通过半边ind2和ind3相连。
		 */

		template <typename split_type>
		void split( const NodeKey & nodekey1, const NodeKey & nodekey2, const NodeKey & nodekey3, const std::unordered_set<EdgeKey> & inds_to3, const EdgeKey & ind2, const EdgeKey & ind3, const split_type & split_fun) {
			auto s1 = this->find(nodekey1);
			split(s1, nodekey2, nodekey3, inds_to3, ind2, ind3, split_fun);
		}
		/**
		 * \brief 将格点1分解为格点2和格点3，inds为属于格点2的半边，格点2和格点3通过半边ind2和ind3相连。
		 */

		template <typename split_type>
		void split2( const NodeKey & nodekey1, const NodeKey & nodekey2, const NodeKey & nodekey3, const std::unordered_set<EdgeKey> & inds_to2, const EdgeKey & ind2, const EdgeKey & ind3, const split_type & split_fun) {
			auto s1 = this->find(nodekey1);
			split2(s1, nodekey2, nodekey3, inds_to2, ind2, ind3, split_fun);
		}
		/**
		 * \brief 将格点1分解为格点1和格点2，inds为属于格点2的半边，格点1和格点2通过半边ind1和ind2相连。
		 */

		template <typename split_type>
		IterNode split( IterNode s1, const NodeKey & nodekey2, const std::unordered_set<EdgeKey> & inds_to2, const EdgeKey & ind1, const EdgeKey & ind2, const split_type & split_fun) {
			auto s2 = add(nodekey2);

			s1->second.transfer_edge(s2, [&](auto & egitr) { return inds_to2.contains(egitr->first); });

			auto temp = s1->second.val;
			EdgeVal env;
			split_fun(temp, s1->second.val, s2->second.val, inds_to2, ind1, ind2, env);
			// s1->second.set_edge(ind1, nodekey2, ind2, s2, env);
			// s2->second.set_edge(ind2, s1->first, ind1, s1, env);
			add_edge_node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edges,s1,s2,ind1,ind2,env);
			return s2;
		}
		/**
		 * \brief 将格点1分解为格点1和格点2，inds为属于格点1的半边，格点1和格点2通过半边ind1和ind2相连。
		 */

		template <typename split_type>
		IterNode split2( IterNode s1, const NodeKey & nodekey2, const std::unordered_set<EdgeKey> & inds_to1, const EdgeKey & ind1, const EdgeKey & ind2, const split_type & split_fun) {
			auto s2 = add(nodekey2);

			s1->second.transfer_edge(s2, [&](auto & egitr) { return !inds_to1.contains(egitr->first); });

			auto temp = s1->second.val;
			EdgeVal env;
			split_fun(temp, s2->second.val, s1->second.val, inds_to1, ind2, ind1, env);
			// s1->second.set_edge(ind1, nodekey2, ind2, s2, env);
			// s2->second.set_edge(ind2, s1->first, ind1, s1, env);
			add_edge_node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edges,s1,s2,ind1,ind2,env);
			return s2;
		}
		/**
		 * \brief 将格点1分解为格点1和格点2，inds为属于格点2的半边，格点1和格点2通过半边ind1和ind2相连。
		 */

		template <typename split_type>
		void split( const NodeKey & nodekey1, const NodeKey & nodekey2, const std::unordered_set<EdgeKey> & inds_to2, const EdgeKey & ind1, const EdgeKey & ind2, const split_type & split_fun) {

			auto s1 = this->find(nodekey1);
			split(s1, nodekey2, inds_to2, ind1, ind2, split_fun);
		}
		/**
		 * \brief 将格点1分解为格点1和格点2，inds为属于格点1的半边，格点1和格点2通过半边ind1和ind2相连。
		 */

		template <typename split_type>
		void split2( const NodeKey & nodekey1, const NodeKey & nodekey2, const std::unordered_set<EdgeKey> & inds_to1, const EdgeKey & ind1, const EdgeKey & ind2, const split_type & split_fun) {

			auto s1 = this->find(nodekey1);
			split2(s1, nodekey2, inds_to1, ind1, ind2, split_fun);
		}
		/**
		 * \brief 将网络转化为graphviz格式的字符串
		 */

		std::string gviz(const std::string &, const bool = true, const std::vector<std::set<NodeKey, typename Trait::nodekey_less>> & = {{}}, const std::map<NodeKey,std::pair<int,int>, typename Trait::nodekey_less> & = {}) const;

		/**
		 * \brief 将网络转化为SVG格式的字符串（手动指定位置）
		 */
		std::string svg(
			const std::string & title,
			int width, int height,
			const std::map<NodeKey, std::pair<double, double>, typename Trait::nodekey_less> & pos,
			double node_radius = 25,
			bool label_bond = true) const;

		/**
		 * \brief 将网络转化为SVG格式的字符串（自动弹簧布局）
		 */
		std::string svg(
			const std::string & title,
			int width, int height,
			double node_radius = 25,
			bool label_bond = true) const;

		/**
		 * \brief 将网络转化为SVG格式的字符串（传入布局策略）
		 */
		template <typename Layout>
		std::string svg(
			const std::string & title,
			int width, int height,
			double node_radius,
			bool label_bond,
			Layout layout) const;

		/**
		 * \brief 判断网络是否是没有冲突
		 */

		bool consistency(std::ostream & diagnosis) const {
			bool ok = true;
			for (auto & s : *this) {
				if (!s.second.consistency(s.first, diagnosis)) {
					diagnosis << "Error at node " << NODE_STRING(s.first) << '\n';
					ok = false;
				}
			}
			if(!edges.consistency(*this, diagnosis)){
				diagnosis << "Error at edges \n";
				ok = false;
			}
			return ok;
		}

		/**
		 * \brief 打印网络格点信息
		 */

		template <typename PrintNodeVal,typename PrintEdgeVal>
		void show_info(std::ostream & os, PrintNodeVal && printnodefun, PrintEdgeVal && printedgefun) const{
			os<<"=================show info===================\n";
			for (auto & s : *this)
				s.second.show_info(os,printnodefun,printedgefun);
			os<<"=============================================\n";
		}

		void set_link(){
			// TIMER::benchmark.start("evolve_evolve_zip_setlink");

			for (auto & node : *this)
				for(auto & [key,ind] : node.second.inds)
					*(ind.edge_order) = -2;
			edges.set_all_order(-1);
			int size = 0;
			for (auto & node : *this)
				for(auto & [key,ind] : node.second.inds)
					if(*(ind.edge_order) == -2)
						*(ind.edge_order) = size++;
			auto edge_visiter = edges.expand(size);

			for (auto it = this->begin(); it != this->end(); ++it)
				for(auto ind_itr = it->second.inds.begin(); ind_itr != it->second.inds.end(); ++ ind_itr){
					if(*(ind_itr->second.edge_order) >= 0){
						ind_itr->second.edge_itr = edge_visiter[*(ind_itr->second.edge_order)];
						ind_itr->second.edge_itr->open = ind_itr->second.edge_itr->open || ind_itr->second.is_open;
						ind_itr->second.edge_itr->push_back(ind_itr);
						ind_itr->second.edge_order = ind_itr->second.edge_itr->order;
					}
					ind_itr->second.node_itr = it;
				}
			// TIMER::benchmark.stop("evolve_evolve_zip_setlink");
		}

		std::unordered_set<std::pair<EdgeKey,EdgeKey>, general_hash::hash<std::pair<EdgeKey, EdgeKey>>> trace_inds(IterNode it) {
			std::unordered_set<EdgeKey> treated;
			std::unordered_set<std::pair<EdgeKey,EdgeKey>, general_hash::hash<std::pair<EdgeKey, EdgeKey>>> res;
			for(const auto & [key,ind] : it->second.inds) 
				if(ind.edge_size() == 2 && ind.nb_node() == it && !treated.contains(key) && !treated.contains(ind.nb_edgekey())){
					treated.insert(key);
					treated.insert(ind.nb_edgekey());
					res.insert({key,ind.nb_edgekey()});
				}
			for(auto & [a,b] : res)
				this->del_edge(it,a);
			return res;
		}

		std::unordered_set<std::pair<EdgeKey,EdgeKey>, general_hash::hash<std::pair<EdgeKey, EdgeKey>>> trace_inds(const NodeKey & nk) {

			return trace_inds(this->find(nk));
		}


	};

	template <typename NetType>
	NetType UniNet(const typename NetType::NodeValType &ten,const typename NetType::NodeKeyType &key,const std::vector<typename NetType::EdgeKeyType> &eg){
		NetType net;
		auto it = net.add(key,ten);
		for (auto & s:eg)
			net.add_ind(it,s,typename NetType::EdgeValType());
		return net;
	}

} // namespace net
#endif
