#ifndef NET_NODE_HPP
#define NET_NODE_HPP

#include "option.hpp"
#include "traits.hpp"
#include "concepts.hpp"
#include <timer/timer.hpp>
#include <assert/assert.hpp>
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
#include <list>
#include <hash/hash.hpp>

#define EDGE_STRING(a) (static_cast<std::stringstream&&>(Trait::edgekey_write_text(std::stringstream(),a)).str())
#define NODE_STRING(a) (static_cast<std::stringstream&&>(Trait::nodekey_write_text(std::stringstream(),a)).str())
//todo: trace

namespace net {
	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	struct Network;

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	struct Ind;

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	using IndItrType = typename std::map<EdgeKey, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>, typename Trait::edgekey_less>::iterator ;

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	using ConstIndItrType = typename std::map<EdgeKey, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>, typename Trait::edgekey_less>::const_iterator ;


	// Edge is a collection of reference to some inds.
	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	struct Edge : public std::vector<IndItrType<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>{
	public:

		using std::vector<IndItrType<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>::vector;
		using std::vector<IndItrType<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>::operator=;

		mutable int tag = 0;	// used in giant node contracting as state of ind
																// mutable so altering tag is const!

		bool open = false;	// true for an external output hyperedge that never closes on contraction

		std::shared_ptr<int> order = std::make_shared<int>(0);	// used for serialization of edges,
																// such as in I/O, copy, fmap ...
																// shared_ptr so that all Inds on this edge see the same order value

		void erase_ind(ConstIndItrType<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> itr){

			for (auto it = this->begin(); it != this->end();)
				if(&(*it)->second == &itr->second)
					it = this->erase(it);
				else
					++it;

		}

		IndItrType<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> nb_ind(const Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> * nd) const{
			for (auto & ind_itr :*this)
				if(&ind_itr->second != nd)
					return ind_itr;

			UTIL_ALWAYS_ASSERT("net", NET_CHECK_LEVEL >= 1 , "ind is dangling or self-pointed!")
			return (*this)[0];
		}

		IndItrType<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> this_ind(const Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> * nd) const{
			for (auto & ind_itr :*this)
				if(&ind_itr->second == nd)
					return ind_itr;

			UTIL_ALWAYS_ASSERT("net", NET_CHECK_LEVEL >= 1 , "edge is inconsistent!")
			return (*this)[0];
		}


	};

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	struct Edges: public std::list<Edge<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>{

	public:

		using EdgeType = Edge<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>;

		typename std::list<EdgeType>::iterator new_edge(){
			return this->insert(this->end(),EdgeType());
		}
		typename std::list<EdgeType>::iterator new_edge(const EdgeType & edge){
			return this->insert(this->end(),EdgeType(edge));
		}

		void set_all_order(int val) const{
			for (auto & eg : *this)
				*(eg.order) = val;
		}

		void set_canonical_order() const{
			int i = 0;
			for (auto & eg : *this)
				*(eg.order) = i++;
		}

		std::vector<typename std::list<EdgeType>::iterator> expand(std::size_t size){
			// add several empty edges and return the vector of iterators of these edges.
			std::vector<typename std::list<EdgeType>::iterator> res(size);
			for(std::size_t i = 0; i < size; ++i){
				res[i] = this->insert(this->end(), EdgeType());
			}
			return res;
		}

		bool consistency(const Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & nodes, std::ostream & diagnosis) const{
			bool ok = true;
			int num_inds_nodes = 0;
			int num_inds_edges = 0;
			// let f be map from inds of edges to inds of nodes
			for(auto eg_itr = this->begin(); eg_itr != this->end(); ++eg_itr){
				if (eg_itr->size() == 0) {
					diagnosis << "Network is not consistent: orphan edge with no indices!\n";
					ok = false;
					continue;
				}
				num_inds_edges += eg_itr->size();
				for (std::size_t i = 0; i < eg_itr->size(); ++i) {
					for (std::size_t j = i + 1; j < eg_itr->size(); ++j) {
						if ((*eg_itr)[i]->second.node_itr == (*eg_itr)[j]->second.node_itr) {
							diagnosis << "Network is not consistent: node " + NODE_STRING((*eg_itr)[i]->second.node_itr->first) + " has two indices from one edge!\n";
							ok = false;
						}
					}
				}
				for(auto & ind_itr : *eg_itr){
					if(ind_itr->second.edge_itr != eg_itr) { // ensure f is injective
						diagnosis << "Network is not consistent: index " + EDGE_STRING(ind_itr->first) + " at edge is not pointed correctly!\n";
						ok = false;
					}
					if(ind_itr->second.node_itr != nodes.find(ind_itr->second.node_itr->first) || ind_itr->second.node_itr->second.inds.find(ind_itr->first) != ind_itr) { // ensure f has correct codomain
						diagnosis << "Network is not consistent: index " + EDGE_STRING(ind_itr->first) + " at edge is not pointed correctly!\n";
						ok = false;
					}
				}
			}
			for(auto & n : nodes)
				num_inds_nodes += n.second.inds.size();
			if(num_inds_nodes != num_inds_edges) { // ensure f is surjective
				diagnosis << "Network is not consistent: number of indices at nodes (" << num_inds_nodes << ") does not match number at edges (" << num_inds_edges << ")!\n";
				ok = false;
			}

			return ok;
		}


	};

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	class Node;


	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	class Ind{
	public:

		using EdgeType = std::vector<IndItrType<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>;

		EdgeVal val;
		typename Edges<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::iterator edge_itr;
		typename std::map<NodeKey,Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>::iterator node_itr;
		std::shared_ptr<int> edge_order;	// should be identical edge_itr->order. 
											// We need this since the type of edge_itr may be changed during fmap
											// So it's invalid temporarily during fmap.
											// However edge_order is still valid and can be used to re-build the edge
		bool is_open = false;

		Ind(const EdgeVal & v, typename Edges<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::iterator eg, std::shared_ptr<int> ord, typename std::map<NodeKey,Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>::iterator nd, bool open = false):val(v),edge_itr(eg),node_itr(nd),edge_order(ord),is_open(open){};
		Ind(const EdgeVal & v, std::shared_ptr<int> ord, typename std::map<NodeKey,Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>::iterator nd, bool open = false):val(v),node_itr(nd),edge_order(ord),is_open(open){};
		Ind(const EdgeVal & v, std::shared_ptr<int> ord, bool open = false):val(v),edge_order(ord),is_open(open){};

		EdgeType & edge(){
			return *edge_itr;
		}
		const EdgeType & edge() const{
			return *edge_itr;
		}
		int edge_size() const{
			return edge_itr->size();
		}
		bool is_open_edge() const{
			return edge_itr->open;
		}
		bool is_dangling() const{
			return edge_itr->size() == 1;
		}
		IndItrType<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> nb_ind() const{

			return edge_itr->nb_ind(this);
		}
		const NodeKey & nb_key() const{

			return edge_itr->nb_ind(this)->second.node_itr->first;
		}
		const EdgeKey & nb_edgekey() const{

			return edge_itr->nb_ind(this)->first;
		}
		
		IndItrType<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> this_ind() const{

			return edge_itr->this_ind(this);
		}
		const NodeKey & this_key() const{

			return node_itr->first;
		}
		const EdgeKey & this_edgekey() const{

			return edge_itr->this_ind(this)->first;
		}

		typename std::map<NodeKey,Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>::iterator nb_node() const{

			return edge_itr->nb_ind(this)->second.node_itr;
		}

	};


	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	class Network;


	/**
	 * \brief 存储了网络中一个格点内的信息
	 *
	 * 每个格点中有一个中心元素val, 和一些半边
	 * 每个边拥有一个名字和一个half edge对象
	 * \see network
	 * \see half_edge
	 * \tparam NodeVal 每个格点中附着的信息类型
	 * \tparam EdgeVal 每个边上附着的信息类型
	 * \tparam NodeKey 格点名字的类型
	 * \tparam EdgeKey 边的名字的类型
	 * \tparam Trait 以上类型的特征，包括输入输出和比较
	 */
	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	class Node {
		/**
		 * \brief 格点的字符串输出
		 */
		template <typename OS, typename NodeVal1, typename EdgeVal1, typename NodeKey1, typename EdgeKey1, typename Trait1>
		friend OS && output_node_text(OS &&, const Node<NodeVal1, EdgeVal1, NodeKey1, EdgeKey1, Trait1> &);

		/**
		 * \brief 格点的字符串输入
		 */
		template <typename IS, typename NodeVal1, typename EdgeVal1, typename NodeKey1, typename EdgeKey1, typename Trait1>
		friend IS && input_node_text(IS &&, Node<NodeVal1, EdgeVal1, NodeKey1, EdgeKey1, Trait1> &);

		/**
		 * \brief 格点的二进制输出
		 */
		template <typename OS, typename NodeVal1, typename EdgeVal1, typename NodeKey1, typename EdgeKey1, typename Trait1>
		friend OS && output_node_bin(OS &&, const Node<NodeVal1, EdgeVal1, NodeKey1, EdgeKey1, Trait1> &);

		/**
		 * \brief 格点的二进制输入
		 */
		template <typename IS, typename NodeVal1, typename EdgeVal1, typename NodeKey1, typename EdgeKey1, typename Trait1>
		friend IS && input_node_bin(IS &&, Node<NodeVal1, EdgeVal1, NodeKey1, EdgeKey1, Trait1> &);

	public:
		// constructor
		Node() = default;
		Node(const NodeKey & k) : key(k){};
		Node(const NodeKey & k, const NodeVal & s) : key(k),val(s){};
		// copy constructor
		Node(const Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> &) = default;
		// copy assignment
		Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & operator=(const Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> &) = default;
		// move constructor
		Node(Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> &&) = default;
		// move assignment
		Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> & operator=(Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait> &&) = default;

		using NodeKeyType = NodeKey;
		using NodeValType = NodeVal;
		using EdgeKeyType = EdgeKey;
		using EdgeValType = EdgeVal;
		using TraitType = Trait;
		using EdgesType = Edges<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>;
		using IndType = Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>;
		using IndItrType = typename std::map<EdgeKey, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>, typename Trait::edgekey_less>::iterator;
		using IndConstItrType = typename std::map<EdgeKey, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>, typename Trait::edgekey_less>::const_iterator;
		using NodeItrType = typename std::map<NodeKey,Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>>::iterator;
		using NetType = Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>;

		void set_tag(int a) const{

			for (auto & [key,ind] : inds)
				ind.edge_itr->tag = a;
		}

		void change_tag(int a, int b) const{

			for (auto & [key,ind] : inds)
				if(ind.edge_itr->tag == a)
					ind.edge_itr->tag = b;
		}
		template <typename Action>
		void const_visit_ind(Action && action) const{

			for (auto & [key,ind] : inds)
				action(ind,ind.edge_itr->tag);
		}
		template <typename Action>
		void visit_ind(Action && action){

			for (auto & [key,ind] : inds)
				action(ind,ind.edge_itr->tag);
		}

		/**
		 * \brief
		 * 添加一个脚
		 */

		void add_ind(EdgesType & edges,  NodeItrType this_it, const EdgeKey & ind1, const EdgeVal & edgev) {

			auto edge_itr = edges.new_edge();
			auto [ind_iter, succ1] = inds.insert({ind1,Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edgev, edge_itr,edge_itr->order,this_it)});
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , succ1,"ind " + EDGE_STRING(ind1) + " already exist!")
			edge_itr->push_back(ind_iter);
		}

		/**
		 * \brief
		 * 得到一个脚上的值
		 */

		EdgeVal & ind_val(const EdgeKey & ind) &{
			auto ind_itr = inds.find(ind);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , ind_itr != inds.end(),"ind " + EDGE_STRING(ind) + " is not found!")
			return ind_itr->second.val;
		}
		const EdgeVal & ind_val(const EdgeKey & ind) const &{
			auto ind_itr = inds.find(ind);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , ind_itr != inds.end(),"ind " + EDGE_STRING(ind) + " is not found!")
			return ind_itr->second.val;
		}

		/**
		 * \brief 根据条件cond(edge_itr)是否为真，决定是否将一条边变成一个悬空的半边
		 *
		 */
		template <typename Condition>
		void break_edge(EdgesType & edges, Condition && cond) {
			for (auto ind_itr = inds.begin(); ind_itr != inds.end();++ind_itr) {
				if (cond(ind_itr))
					if(ind_itr->second.edge_size()>=2){
						ind_itr->second.edge_itr->erase_ind(ind_itr);
						ind_itr->second.edge_itr = edges.new_edge({ind_itr});
						ind_itr->second.edge_itr->open = ind_itr->second.is_open;
						ind_itr->second.edge_order = ind_itr->second.edge_itr->order;
					}
			}
		}

		/**
		 * \brief 删除所有半边
		 *
		 * 如果要删除的半边连接着另一条半边，那么保留另一条半边，使之悬空
		 */
		void delete_ind(EdgesType & edges) {

			for (auto ind_itr = inds.begin(); ind_itr != inds.end(); ++ind_itr) {
				if(ind_itr->second.edge_size()==1)
					edges.erase(ind_itr->second.edge_itr);
				else
					ind_itr->second.edge_itr->erase_ind(ind_itr);
			}
			inds.clear();
		}
		/**
		 * \brief 对每一条半边，根据条件cond(edge_itr)是否为真，决定是否删除这条半边
		 *
		 * 如果要删除的半边连接着另一条半边，那么保留另一条半边，使之悬空
		 */
		template <typename Condition>
		void delete_ind(EdgesType & edges, Condition && cond) {
			for (auto ind_itr = inds.begin(); ind_itr != inds.end();) {
				if (cond(ind_itr)) {
					if(ind_itr->second.edge_size()==1)
						edges.erase(ind_itr->second.edge_itr);
					else
						ind_itr->second.edge_itr->erase_ind(ind_itr);
					ind_itr = inds.erase(ind_itr);
				} else {
					++ind_itr;
				}
			}
		}

		/**
		 * \brief 删除所有半边及所连接的另一条半边
		 *
		 */
		void delete_edge(EdgesType & edges) {
			for (auto ind_itr = inds.begin(); ind_itr != inds.end();++ind_itr) {
				for (auto & nb_ind_it : ind_itr->second.edge())
					if(nb_ind_it != ind_itr)
						nb_ind_it->second.node_itr->second.inds.erase(nb_ind_it);
				edges.erase(ind_itr->second.edge_itr);
			}
			inds.clear();
		}

		/**
		 * \brief 根据条件cond(edge_itr)是否为真，决定是否删除一条半边，同时删除与其相连的半边
		 *
		 */
		template <typename Condition>
		void delete_edge(EdgesType & edges, Condition && cond) {
			for (auto ind_itr = inds.begin(); ind_itr != inds.end();) {
				if (cond(ind_itr)) {
					for (auto & nb_ind_it : ind_itr->second.edge())
						if(nb_ind_it != ind_itr)
							nb_ind_it->second.node_itr->second.inds.erase(nb_ind_it);
					edges.erase(ind_itr->second.edge_itr);
					ind_itr = inds.erase(ind_itr);
				} else {
					++ind_itr;
				}
			}
		}

		/**
		 * \brief 返回条件cond(edge_itr)为真的半边的集合
		 */
		template <typename Condition>
		std::unordered_set<EdgeKey> get_inds(Condition && cond){

			std::unordered_set<EdgeKey> result;
			for (auto ind_itr = inds.begin(); ind_itr != inds.end(); ++ind_itr)
				if (cond(ind_itr)) 
					result.insert(ind_itr->first);
			return result;
		}


		std::vector<std::tuple<EdgeKey, EdgeVal, NodeKey, EdgeKey, EdgeVal>> paired_edges() const &{

			std::vector<std::tuple<EdgeKey, EdgeVal, NodeKey, EdgeKey, EdgeVal>> result;
			for (auto ind_itr = inds.begin(); ind_itr != inds.end(); ++ind_itr)
				if (ind_itr->second.edge_size() == 2) 
					result.push_back({ind_itr->first,ind_itr->second.val,ind_itr->second.nb_key(),ind_itr->second.nb_ind()->first,ind_itr->second.nb_ind()->second.val});
			return result;
		}

		std::vector<std::pair<EdgeKey, EdgeVal>> dangling_edges() const &{

			std::vector<std::pair<EdgeKey, EdgeVal>> result;
			for (auto ind_itr = inds.begin(); ind_itr != inds.end(); ++ind_itr)
				if (ind_itr->second.edge_size() == 1) 
					result.push_back({ind_itr->first,ind_itr->second.val});
			return result;
		}

		std::vector<std::pair<EdgeKey, EdgeVal>> all_edges() const &{

			std::vector<std::pair<EdgeKey, EdgeVal>> result;
			for (auto ind_itr = inds.begin(); ind_itr != inds.end(); ++ind_itr)
				result.push_back({ind_itr->first,ind_itr->second.val});
			return result;
		}

		/**
		 * \brief  边的改名。
		 */
		void rename(const EdgeKey & old_key, const EdgeKey & new_key) {
			auto node_handle = inds.extract(old_key);
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , !node_handle.empty(),"ind " + EDGE_STRING(old_key) + " is not found!")
			node_handle.key() = new_key;

			auto status = inds.insert(std::move(node_handle));
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , status.inserted,"ind " + EDGE_STRING(new_key) + " already exists!")

		}

		/**
		 * \brief  对格点的指定nbkey每一条边，记录这条边的(ind,nbind)，吸收边的val到格点的val，然后删掉这条边。
		 *
		 *  A(this) <----> B(nb) <----> C   =>  A <----> C
		 */
		template <typename absorb_type, typename contract_type>
			requires AbsorbCallback<absorb_type, NodeVal, EdgeVal, EdgeKey> &&
			         ContractCallback<contract_type, NodeVal, EdgeKey>
		void absorb(
				EdgesType & edges, NodeItrType this_it, NodeItrType nb_it,
				absorb_type && absorb_fun,
				contract_type && contract_fun) {
			std::unordered_set<std::pair<EdgeKey, EdgeKey>, general_hash::hash<std::pair<EdgeKey, EdgeKey>>> ind_pairs;

			// set ind_pairs and update/erase shared edges (including hyperedges and open edges)
			for (auto ind_itr = inds.begin(); ind_itr != inds.end();) {
				auto edge_itr = ind_itr->second.edge_itr;
				bool shared_with_nb = false;
				IndItrType nb_ind_itr;
				if (edge_itr->size() == 2) {
					nb_ind_itr = ind_itr->second.nb_ind();
					shared_with_nb = (nb_ind_itr->second.node_itr == nb_it);
				} else if (edge_itr->size() > 2) {
					for (auto & ep : *edge_itr) {
						if (ep->second.node_itr == nb_it) {
							nb_ind_itr = ep;
							shared_with_nb = true;
							break;
						}
					}
				}
				if (shared_with_nb) {
					ind_pairs.insert({ind_itr->first, nb_ind_itr->first});
					val = absorb_fun(val, ind_itr->second.val, ind_itr->first);
					edge_itr->erase_ind(nb_ind_itr);
					nb_it->second.inds.erase(nb_ind_itr);
					if (edge_itr->size() == 1 && !edge_itr->open) {
						edges.erase(edge_itr);
						ind_itr = inds.erase(ind_itr);
					} else {
						++ind_itr;
					}
				} else {
					++ind_itr;
				}
			}
			//TIMER::benchmark.start("absorb_kernel");
			val = contract_fun(val, nb_it->second.val, ind_pairs);
			//TIMER::benchmark.stop("absorb_kernel");
			for (auto nb_ind_itr = nb_it->second.inds.begin(); nb_ind_itr != nb_it->second.inds.end();) {
				auto old_itr = nb_ind_itr++;
				auto nh = nb_it->second.inds.extract(old_itr);
				auto insert_ret = inds.insert(std::move(nh));
				insert_ret.position->second.node_itr = this_it;
				for (auto & ep : *insert_ret.position->second.edge_itr) {
					if (ep == old_itr) {
						ep = insert_ret.position;
						break;
					}
				}
			}
		}


		/**
		 * \brief
		 * 对格点的每一条边，如果条件成立，将它和邻居的这条边转移为格点newit和邻居的边
		 *
		 */

		template <typename Condition>
		void transfer_edge(NodeItrType new_node_itr, Condition && cond) {
			for (auto ind_itr = inds.begin(); ind_itr != inds.end();) {
				if (cond(ind_itr)) {
					auto nh = inds.extract(ind_itr++);
					auto insert_ret = new_node_itr->second.inds.insert(std::move(nh));
					insert_ret.position->second.node_itr = new_node_itr;
				} else {
					++ind_itr;
				}
			}
		}

		/**
		 * \brief
		 * 对格点的每一条边，如果条件成立，将它和邻居的这条边转移为格点newit和邻居的边;
		 *                       否则，将它和邻居的这条边转移为格点newit2和邻居的边
		 */

		template <typename Condition>
		void transfer_edge(NodeItrType new_node_itr, NodeItrType new_node_itr2, Condition && cond) {
			for (auto ind_itr = inds.begin(); ind_itr != inds.end();) {
				bool keep = cond(ind_itr);
				auto nh = inds.extract(ind_itr++);
				if (keep) {
					nh.value().node_itr = new_node_itr;
					new_node_itr->second.inds.insert(std::move(nh));
				} else {
					nh.value().node_itr = new_node_itr2;
					new_node_itr2->second.inds.insert(std::move(nh));
				}
			}
		}


		/**
		 * \brief  对格点的每一条边，更新格点指针。用于格点的改名。
		 *
		 */
		 
		void reset_node(NodeItrType this_it) {
			for (auto ind_itr = inds.begin(); ind_itr != inds.end(); ++ind_itr)
				ind_itr->second.node_itr = this_it;
			key = this_it->first;
		}

		/**
		 * \brief
		 * 从旧的格点得到新的格点，其格点和边上的信息由旧的格点通过映射得到
		 */
		template <typename NodeType2, typename F1, typename F2>
			requires UnaryMap<F1, Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>, typename NodeType2::NodeValType> &&
			         BinaryMap<F2, Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>, EdgeKey, typename NodeType2::EdgeValType>
		NodeType2 gfmap( const NodeKey & this_key,
				F1 && f1,
				F2 && f2) const {
			NodeType2 result(this_key,f1(*this));
			// std::cout<<"key = "<<this_key<<'\n';
			for (auto & b : inds)
				auto [it,succ] = result.inds.insert({b.first, typename NodeType2::IndType(f2(*this, b.first),b.second.edge_order,b.second.is_open)});
			return result;
		}

		/**
		 * \brief
		 * 从旧的格点得到新的格点，其格点和边上的信息由旧的格点通过映射得到
		 */

		template <typename NodeType2, typename F1, typename F2>
			requires UnaryMap<F1, NodeVal, typename NodeType2::NodeValType> &&
			         UnaryMap<F2, EdgeVal, typename NodeType2::EdgeValType>
		NodeType2 fmap( const NodeKey & this_key,
				F1 && f1,
				F2 && f2) const {
			NodeType2 result(this_key, f1(val));
			for (auto & b : inds)
				auto [it,succ] = result.inds.insert({b.first, typename NodeType2::IndType(f2(b.second.val),b.second.edge_order,b.second.is_open)});
				
			return result;
		}

		/**
		 * \brief
		 * 从旧的格点得到新的格点，其格点和边的名字，以及格点和边上的信息，由旧的格点通过映射得到
		 */

		template <typename NodeType2, typename F1, typename F2, typename F3, typename F4>
			requires UnaryMap<F1, NodeVal, typename NodeType2::NodeValType> &&
			         UnaryMap<F2, EdgeVal, typename NodeType2::EdgeValType> &&
			         UnaryMap<F3, NodeKey, typename NodeType2::NodeKeyType> &&
			         UnaryMap<F4, EdgeKey, typename NodeType2::EdgeKeyType>
		NodeType2 fmap( const NodeKey & new_key,
				F1 && f1,
				F2 && f2,
				F3 && f3,
				F4 && f4) const {
			NodeType2 result(new_key,f1(val));
			for (auto & b : inds)
				auto [it,succ] = result.inds.insert({f4(b.first), typename NodeType2::IndType(f2(b.second.val),b.second.edge_order,b.second.is_open)});
			return result;
		}
		/**
		 * \brief
		 * 访问节点和每条边，可能改变值
		 */
		template <typename F1, typename F2, typename F3>
			requires MutableNodeVisitor<F1, NodeKey, NodeVal> &&
			         MutablePairEdgeVisitor<F2, NodeKey, EdgeKey, EdgeVal> &&
			         MutableEdgeVisitor<F3, NodeKey, EdgeKey, EdgeVal>
		void visit(F1 && f1, F2 && f2, F3 && f3) {
			f1(key,val);
			for (auto & b : inds)
				if(b.second.edge_size() == 1)
					f3(key,b.first,b.second.val);
				else
					f2(key,b.second.nb_node()->first,b.first,b.second.nb_ind()->first,b.second.val);
		}
		/**
		 * \brief
		 * 访问节点和每条边，不改变值
		 */
		template <typename F1, typename F2, typename F3>
			requires ConstNodeVisitor<F1, NodeKey, NodeVal> &&
			         ConstPairEdgeVisitor<F2, NodeKey, EdgeKey, EdgeVal> &&
			         ConstEdgeVisitor<F3, NodeKey, EdgeKey, EdgeVal>
		void visit(F1 && f1, F2 && f2, F3 && f3) const {
			f1(key,val);
			for (auto & b : inds)
				if(b.second.edge_size() == 1)
					f3(key,b.first,b.second.val);
				else
					f2(key,b.second.nb_node()->first,b.first,b.second.nb_ind()->first,b.second.val);
		}

		/**
		 * \brief
		 * 利用函数更新格点和边上的信息
		 */
		template <typename F1, typename F2>
			requires UnaryMap<F1, NodeVal, NodeVal> &&
			         UnaryMap<F2, EdgeVal, EdgeVal>
		void fope(F1 && f1, F2 && f2) {
			val = f1(val);
			for (auto & b : inds)
				b.second.val = f2(b.second.val);
		}
		/**
		 * \brief
		 * 利用函数更新格点和边上的信息
		 */
		template <typename F1, typename F2>
			requires UnaryMap<F1, Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>, NodeVal> &&
			         BinaryMap<F2, Node<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>, EdgeKey, EdgeVal>
		void gfope(F1 && f1, F2 && f2) {
			auto temp = f1(*this);
			for (auto & b : inds)
				b.second.val = f2(*this,b.first);
			val = temp;
		}
		/**
		 * \brief
		 * 打印格点信息
		 */
		template <typename PrintNodeVal,typename PrintEdgeVal>
		void show_info(std::ostream & os, PrintNodeVal && printnodefun, PrintEdgeVal && printedgefun) const{
			os << "node " + NODE_STRING(key)<<":\n";
			printnodefun(os,val);
			for (auto & [key,ind] : inds) {
				os << "---- edge (";
				for (auto & i : ind.edge()) 
					os << NODE_STRING(i->second.node_itr->first)<<" : "<<EDGE_STRING(i->first)<<" ";
				os << ")\n";
				printedgefun(os,ind.val);
			}

		}

		/**
		 * \brief
		 * 检查格点的一致性
		 */
		bool consistency(const NodeKey & this_key, std::ostream & diagnosis) const {
			bool ok = true;
			if(key != this_key){
				diagnosis << "Network is not consistent: node at " + NODE_STRING(this_key) + " has wrong key!\n";
				ok = false;
			}
			for (auto ind_itr = inds.begin(); ind_itr != inds.end(); ++ind_itr){
				if(&ind_itr->second.node_itr->second != this) {
					diagnosis << "Network is not consistent: index " + EDGE_STRING(ind_itr->first) + " does not point to the node correctly!\n";
					ok = false;
				}
				if(ind_itr->second.edge_order != ind_itr->second.edge_itr->order) {
					diagnosis << "Network is not consistent: index " + EDGE_STRING(ind_itr->first) + " has wrong edge order!\n";
					ok = false;
				}
			}

			return ok;
		}


		/**
		 * \brief 格点的名字
		 */
		NodeKey key;
		/**
		 * \brief 格点上附着的信息
		 */
		NodeVal val;
		/**
		 * \brief 格点所包含的边
		 * \see half_edge
		 */
		std::map<EdgeKey, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>, typename Trait::edgekey_less> inds;

	};


	/**
	 * \brief
	 * 添加两条半边并连起来
	 */
	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait, typename EdgesType, typename NodeItr>
	void add_edge_node(EdgesType & edges, NodeItr it1, NodeItr it2, const EdgeKey & ind1,const EdgeKey & ind2, const EdgeVal & edgev) {

		auto edge_itr = edges.new_edge();
		auto [ind_iter1, succ1] = it1->second.inds.insert({ind1, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edgev, edge_itr,edge_itr->order,it1)});
		UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , succ1,"ind " + EDGE_STRING(ind1) + " already exist!")
		auto [ind_iter2, succ2] = it2->second.inds.insert({ind2, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edgev, edge_itr,edge_itr->order,it2)});
		UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , succ2,"ind " + EDGE_STRING(ind2) + " already exist!")
		edge_itr->push_back(ind_iter1);
		edge_itr->push_back(ind_iter2);
	}

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait, typename EdgesType, typename NodeItr>
	void add_hyperedge_node(EdgesType & edges, const std::vector<std::pair<NodeItr, EdgeKey>> & endpoints, const EdgeVal & edgev, bool open = false) {
		UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1, !endpoints.empty(), "hyperedge must have at least one endpoint!")
		auto edge_itr = edges.new_edge();
		edge_itr->open = open;
		edge_itr->reserve(endpoints.size());
		for (const auto & [it, ind_key] : endpoints) {
			auto [ind_iter, succ] = it->second.inds.insert(
				{ind_key, Ind<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>(edgev, edge_itr, edge_itr->order, it, open)});
			UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1, succ, "ind " + EDGE_STRING(ind_key) + " already exist!")
			edge_itr->push_back(ind_iter);
		}
	}


	/**
	 * \brief
	 * 将两条半边连起来
	 */
	template <typename Trait, typename EdgesType, typename NodeItr, typename EdgeKey>
	void connect_edge_node(EdgesType & edges, NodeItr it1, NodeItr it2, const EdgeKey & ind1,const EdgeKey & ind2) {

		auto ind_iter1 = it1->second.inds.find(ind1);
		UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , ind_iter1 != it1->second.inds.end(),"ind " + EDGE_STRING(ind1) + " is not found!")
		UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , ind_iter1->second.edge().size() == 1,"ind " + EDGE_STRING(ind1) + " already linked!")
		auto ind_iter2 = it2->second.inds.find(ind2);
		UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , ind_iter2 != it2->second.inds.end(),"ind " + EDGE_STRING(ind2) + " is not found!")
		UTIL_ASSERT("net", NET_CHECK_LEVEL >= 1 , ind_iter2->second.edge().size() == 1,"ind " + EDGE_STRING(ind2) + " already linked!")

		ind_iter1->second.edge().push_back(ind_iter2);
		edges.erase(ind_iter2->second.edge_itr);
		ind_iter2->second.edge_itr = ind_iter1->second.edge_itr;
		ind_iter2->second.edge_order = ind_iter1->second.edge_order;

	}


}

#endif
