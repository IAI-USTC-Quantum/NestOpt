/**
 * \file tree.hpp
 * 
 * \brief This libirary is for the purpose to manipulate tree data
 * structure.
 * 
 * Copyright (C) 2023 Wang Chao<1023649157@qq.com>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */


#ifndef UTIL_TREE_HPP
#define UTIL_TREE_HPP
#include "gviz_themes.hpp"
#include <assert/assert.hpp>
#include <memory>
#include <sstream>
#include <iostream>
#include <functional>
#include <stack>

namespace tree {

	/**
	 * \brief 树，每个节点包含一个值
	 * 
	 */

	template <typename Tree,typename Apply>
	void traverse(std::shared_ptr<Tree> tree,Apply fun);

	template <typename Data>
	struct tree {
		using DataType = Data;

		Data val;

		std::shared_ptr<tree<Data>> left_child = nullptr;
		std::shared_ptr<tree<Data>> right_child = nullptr;
		tree<Data> * parent = nullptr;

		tree() = default;
		tree(const Data & D) : val(D){};
		tree(const Data & D, std::shared_ptr<tree<Data>> Tree1, std::shared_ptr<tree<Data>> Tree2) : val(D), left_child(Tree1), right_child(Tree2){
			if(left_child)
				left_child -> parent = this;
			if(right_child)
				right_child -> parent = this;
		};
		tree(const tree<Data> &) = default;
		tree<Data> & operator=(const tree<Data> &) = default;
		tree(tree<Data> &&) = default;
		tree<Data> & operator=(tree<Data> &&) = default;
		~tree() = default;

		std::shared_ptr<tree<Data>> get_self(std::shared_ptr<tree<Data>> root){
			if(! parent)
				return root;
			else if (this == parent->left_child.get())
				return parent->left_child;
			else
				return parent->right_child;
		}

		std::shared_ptr<tree<Data>> sibling(){
			if(! parent)
				return nullptr;
			else if (this == parent->left_child.get())
				return parent->right_child;
			else
				return parent->left_child;
		}

		bool is_left_child(){
			return parent && this == parent->left_child.get();
		}

		bool is_right_child(){
			return parent && this == parent->right_child.get();
		}

		// template <typename OP>
		// Data evaluate(OP&& op)
		template <typename show_val_type>
		std::string gviz(show_val_type && show_val) const;

		void produce_left_child(const Data & D){
			left_child = std::make_shared<tree<Data>>(D);
			left_child-> parent = this;
		}

		void produce_left_child(){
			left_child = std::make_shared<tree<Data>>();
			left_child-> parent = this;
		}

		void produce_right_child(const Data & D){
			right_child = std::make_shared<tree<Data>>(D);
			right_child-> parent = this;
		}

		void produce_right_child(){
			right_child = std::make_shared<tree<Data>>();
			right_child-> parent = this;
		}


		void clear(){
			std::shared_ptr<tree<Data>> left_child = nullptr;
			std::shared_ptr<tree<Data>> right_child = nullptr;
			val = Data();
		}

		template <typename TreeType2>
		std::shared_ptr<TreeType2> fmap(std::function<typename TreeType2::DataType(const DataType &)> f ) const { // first child then self
			std::shared_ptr<TreeType2> result = std::make_shared<TreeType2>(f(val));
			if (left_child){
				result->left_child = left_child->template fmap<TreeType2>(f);
				result->left_child->parent = &(*result);
			}
			if (right_child){
				result->right_child = right_child->template fmap<TreeType2>(f);
				result->right_child->parent = &(*result);
			}

			return result;
		}

		std::shared_ptr<tree<Data>> copy(std::function<Data(const Data &)> f ) const { // first child then self, copy lose parent
			std::shared_ptr<tree<Data>> result = std::make_shared<tree<Data>>();
			if (left_child){
				result->left_child = left_child->copy(f);
				result->left_child->parent = &(*result);
			}
			if (right_child){
				result->right_child = right_child->copy(f);
				result->right_child->parent = &(*result);
			}
			result->val=f(val);

			return result;
		}

		std::shared_ptr<tree<Data>> copy() const { // first child then self

			return copy([&](const Data & a)->Data{return a;});
		}

		// check_descedant is replaced by contains
		bool contains(tree<Data> * sub_tree) const{
			return (this = sub_tree) || (left_child && left_child->contains(sub_tree)) || (right_child && right_child->contains(sub_tree));
		}

		bool is_descendent_of(tree<Data> * ancestor) const{
			return this->parent && ((this->parent == ancestor) || this->parent->is_descendent_of(ancestor));
		}
		bool is_weak_descendent_of(tree<Data> * ancestor) const{
			return (this == ancestor) || is_descendent_of(ancestor);
		}

		int size() const { 
			int res = 1;
			if (left_child)
				res += left_child->size();
			if (right_child)
				res += right_child->size();
			return res;
		}

		bool is_leaf() const { 
			return !left_child && !right_child;
		}

		int leaf_size() const { 
			int res = is_leaf() ? 1 : 0;
			if (left_child)
				res += left_child->leaf_size();
			if (right_child)
				res += right_child->leaf_size();
			return res;
		}

		void fope(std::function<DataType(const DataType &)> f ) { // first child then self
			if (left_child)
				left_child->fope(f);
			if (right_child)
				right_child->fope(f);
			val=f(val);
		}

		void replace_by (const tree<Data> & t ) { // first child then self
			val = t.val;
			left_child = t.left_child;
			right_child = t.right_child;
			if(left_child)
				left_child->parent = this;
			if(right_child)
				right_child->parent = this;
		}


		template<typename ResultType>
		class track_item{
		public:
			tree<Data> * pos;
			ResultType * this_val = nullptr;
			ResultType left_child_val;
			ResultType right_child_val;

			track_item(tree<Data> * p,ResultType& v):pos(p),this_val(&v){};

			void calc(std::function<ResultType(Data &,const ResultType &,const ResultType &)> f3,
				std::function<ResultType(Data &,const ResultType &)> f2,
				std::function<ResultType(Data &)> f1 ){			
				if (!pos->right_child && !pos->left_child)
					*this_val = f1(pos->val);
				else if (pos->right_child && !pos->left_child)
					*this_val = f2(pos->val,right_child_val);
				else if (!pos->right_child && pos->left_child)
					*this_val = f2(pos->val,left_child_val);
				else
					*this_val = f3(pos->val,left_child_val,right_child_val);
			}
		};

		int depth(){
			return reduce<int>(
			[&](auto & thisval,const auto & left_child,const auto & right_child){
				return std::max(left_child,right_child) + 1;
			},[&](auto & thisval,const auto & single_child){
				return single_child + 1;
			},[&](auto & thisval){
				return 1;
			});
		}

		std::vector<int> pos(){
			std::vector<int> rev_result;
			tree<Data> * a = this;
			while(a->parent){
				if(a == a->parent->left_child.get())
					rev_result.push_back(0);
				else
					rev_result.push_back(1);
				a = a->parent;
			}
			
			return std::vector<int>(rev_result.rbegin(),rev_result.rend());
			
		}

		std::vector<int> pos(std::shared_ptr<tree<Data>> root){
			std::vector<int> rev_result;
			tree<Data> * a = this;
			while(a->parent != root.get()){
				UTIL_ALWAYS_ASSERT("tree", a->parent, "in pos, root is not actually a root!")
				if(a == a->parent->left_child.get())
					rev_result.push_back(0);
				else
					rev_result.push_back(1);
			}
			return std::vector<int>(rev_result.rbegin(),rev_result.rend());
			
		}

		std::shared_ptr<tree<Data>> at(std::shared_ptr<tree<Data>> from, const std::vector<int> & pos){
			std::shared_ptr<tree<Data>> result = from;
			for(auto & i : pos){
				UTIL_ALWAYS_ASSERT("tree", result, "in at, pos exceed range!")
				if(i == 0)
					result = result->left_child;
				else
					result = result->right_child;
			}
			return result;

		}

		template<typename ResultType> // sequential version, in case of program stack overflow
		ResultType reduce(std::function<ResultType(Data &,const ResultType &,const ResultType &)> f3,
			std::function<ResultType(Data &,const ResultType &)> f2,
			std::function<ResultType(Data &)> f1 ) {  // depth first algorithm

			std::stack<track_item<ResultType>> track;
			ResultType res;
			track.push(track_item<ResultType>(this,res));
			tree<Data> * node_saved;
			bool first_time = true;
			while(true){
				if(! first_time){
					while(true){
						track.top().calc(f3,f2,f1);
						node_saved = track.top().pos;
						track.pop();
						if (track.empty())
							return res;
						if (node_saved == &*track.top().pos->left_child && track.top().pos->right_child){
							track.push(track_item<ResultType>(&*track.top().pos->right_child,track.top().right_child_val));
							break;
						}
					}	
				}
				first_time = false;

				while(track.top().pos->left_child || track.top().pos->right_child ){
					if(track.top().pos->left_child)
						track.push(track_item<ResultType>(&*track.top().pos->left_child,track.top().left_child_val));
					else
						track.push(track_item<ResultType>(&*track.top().pos->right_child,track.top().right_child_val));
				}


			}
		}

		template<typename ResultType>
		ResultType reduce_rec(std::function<ResultType(DataType &,const ResultType &,const ResultType &)> f3,
		std::function<ResultType(DataType &,const ResultType &)> f2,
		std::function<ResultType(DataType &)> f1 ) { 
			if (!left_child && !right_child)
				return f1(val);
			else if (right_child && !left_child)
				return f2(val,right_child->reduce_rec(f3,f2,f1));
			else if (!right_child && left_child)
				return f2(val,left_child->reduce_rec(f3,f2,f1));
			else
				return f3(val,left_child->reduce_rec(f3,f2,f1),right_child->reduce_rec(f3,f2,f1));
		}

		int leaf_num(){
			return reduce<int>(
				[&](auto & thisval,const auto & left_child,const auto & right_child){
					return left_child + right_child;
				},[&](auto & thisval,const auto & single_child){
					return single_child;
				},[&](auto & thisval){
					return 1;
				});
		}

		/**
		 * \brief 递归地输出树
		 * 
		 */
		template <typename OS, typename output_type>
		void output(OS && os, output_type&& output_fun, bool verbose, std::string prefix = "") const {

			if(verbose || (! left_child && !right_child)){
				os << prefix << ' ';
				output_fun(val);
			}
			if(left_child) left_child->output(os, output_fun, verbose, prefix + 'l');
			if(right_child) right_child->output(os, output_fun, verbose, prefix + 'r');
		}

		template <typename OS, typename output_type>
		bool write( OS && os,output_type&& output_fun) const {
			os<< size()<<'\n';
			if(os.fail()){
				std::cout << "fail to write!\n";
				return false;
			}
			int ord = 0;
			return write_inner(os,output_fun,ord);
		}

		template <typename OS, typename output_type>
		bool write_inner(OS && os,output_type&& output_fun, int & ord) const {

			int left_child_id = -1, right_child_id = -1;
			if(left_child) {
				left_child -> write_inner(os,output_fun, ord);
				left_child_id = ord - 1;
			}
			if(right_child) {
				right_child -> write_inner(os,output_fun, ord);
				right_child_id = ord - 1;
			}
			os << ord << ' ' << bool(left_child) << ' ' << left_child_id << ' ' << bool(right_child) << ' ' << right_child_id <<'\n';
			if(os.fail()){
				std::cout << "fail to write!\n";
				return false;
			}
			ord ++;
			output_fun(os,val);
			return os.fail();
		}


		template <typename IS, typename input_type>
		bool read(IS && is,input_type&& input_fun) {
			int size;
			is >> size;
			if(is.fail()){
				std::cout << "fail to read!\n";
				return false;
			}
			// std::cout<<size<<std::endl;
			std::vector<std::shared_ptr<tree<Data>>> nodes(size);
			for(int i=0;i<size;++i){
				int ord;
				bool left_child_exist,right_child_exist;
				int left_child_id,right_child_id;
				std::shared_ptr<tree<Data>> left_child,right_child;
				is >> ord >> left_child_exist >> left_child_id >> right_child_exist >> right_child_id;
				if(is.fail())
					return false;
				// std::cout<<"ord "<<ord<<std::endl;
				// std::cout<<"left_child_exist "<<left_child_exist<<std::endl;
				// std::cout<<"left_child_id "<<left_child_id<<std::endl;
				// std::cout<<"right_child_exist "<<right_child_exist<<std::endl;
				// std::cout<<"right_child_id "<<right_child_id<<std::endl;
				if(left_child_exist)
					left_child = nodes[left_child_id];
				if(right_child_exist)
					right_child = nodes[right_child_id];
				Data val;
				input_fun(is,val);
				if(is.fail())
					return false;
				if(left_child_exist && right_child_exist)
					nodes[ord] = std::make_shared<tree<Data>>(val,left_child,right_child);
				else 
					nodes[ord] = std::make_shared<tree<Data>>(val);
				// std::cout << "reading " << ord << " " << nodes[ord]->consistency() << "\n";
			} 
			// std::cout<<"A\n";
			// std::cout<<bool(nodes.back())<<"\n";
			// std::cout<<bool(this)<<"\n";
			// nodes.back()->val.write(std::cout);
			// std::cout<<nodes.back()->val.node_set.size()<<"\n";

			val = nodes.back()->val;
			// std::cout<<"Aa" << std::endl;
			left_child = nodes.back()->left_child;
			// std::cout<<"As" << std::endl;
			right_child = nodes.back()->right_child;
			if(left_child)
				left_child->parent = this;
			if(right_child)
				right_child->parent = this;
			// std::cout<<"Ar\n";
			// nodes.back()->val.write(std::cout);
			// *this = *(nodes.back());
			// std::cout<<"B"<<std::endl;
			return is.fail();
		}
		bool consistency_non_root(){
			bool res = true;
			if(left_child){
				res = res && (left_child->parent == this);
				if(! (left_child->parent == this))
					std::cout << "left_child parent inconsistency\n";
				res = res && left_child->consistency_non_root();
			}
			if(right_child){
				res = res && (right_child->parent == this);
				if(! (right_child->parent == this))
					std::cout << "right_child parent inconsistency\n";
				res = res && right_child->consistency_non_root();
			}
			if(left_child && right_child){
				res = res && (left_child != right_child);
				if(left_child == right_child)
					std::cout << "two childs same\n";
			}
			return res;
		}
		bool consistency(){
			if(parent != nullptr)
				std::cout << "root parent not null\n";
			return (parent == nullptr) && consistency_non_root();
		}
		bool binary_consistency(){
			if(parent != nullptr)
				std::cout << "root parent not null\n";
			return (parent == nullptr) && binary_consistency_non_root();
		}
		bool binary_consistency_non_root(){
			bool res = true;
			if(left_child){
				res = res && (left_child->parent == this);
				if(! (left_child->parent == this))
					std::cout << "left_child parent inconsistency\n";
				res = res && left_child->binary_consistency_non_root();
			}
			if(right_child){
				res = res && (right_child->parent == this);
				if(! (right_child->parent == this))
					std::cout << "right_child parent inconsistency\n";
				res = res && right_child->binary_consistency_non_root();
			}
			if(left_child && !(right_child) || !(left_child) && right_child){
				res = false;
				std::cout << "not binary\n";
			}
			if(left_child && right_child){
				res = res && (left_child != right_child);
				if(left_child == right_child)
					std::cout << "two childs same\n";
			}
			return res;
		}
	};


		template <typename Tree,typename Apply> // sequential version, in case of program stack overflow
		void traverse(std::shared_ptr<Tree> tree,Apply fun) {

			std::stack<std::shared_ptr<Tree>> track;
			track.push(tree);
			std::shared_ptr<Tree> node_saved;
			bool first_time = true;
			while(true){
				if(! first_time){
					while(true){
						fun(track.top());
						node_saved = track.top();
						track.pop();
						if (track.empty())
							return;
						if (node_saved == track.top()->left_child && track.top()->right_child){
							track.push(track.top()->right_child);
							break;
						}
					}	
				}
				first_time = false;

				while(track.top()->left_child || track.top()->right_child ){
					if(track.top()->left_child)
						track.push(track.top()->left_child);
					else
						track.push(track.top()->right_child);
				}
			}
		}

		template <typename Tree,typename Apply>
		void traverse_rec(std::shared_ptr<Tree> tree,Apply fun) {
			// std::cout << bool(tree) << " " << bool(tree->left_child) << " " << bool(tree->right_child) << std::endl;;
			if (tree->left_child)
				traverse_rec(tree->left_child,fun);
			if (tree->right_child)
				traverse_rec(tree->right_child,fun);
			fun(tree);
		}


	// /**
	//  * \brief 对数的data进行递归地op操作，返回最终值
	//  * 
	//  */

	// template <typename OP>
	// template <typename Data>
	// Data tree<Data>::evaluate(OP&& op){

	// 	if(left_child && right_child)
	// 		return op(left_child->evaluate(op),right_child->evaluate(op));
	// 	else if(left_child)
	// 		return left_child->evaluate(op);
	// 	else if (right_child)
	// 		return right_child->evaluate(op);
	// 	else
	// 		return val;
	// }

	// Tree is a functor!

	/**
	 * \brief 对树的操作：两个树生成一个新的树
	 * 
	 */
	template <typename contract_type>
	struct Tree_combine {
		template <typename Data, typename NoUse>
		std::shared_ptr<tree<Data>> operator()(std::shared_ptr<tree<Data>> const & a, std::shared_ptr<tree<Data>> const & b, const NoUse & c) const {
			// std::cout<<"tree\n";
			// for (auto & test: b->val.node_set){
			// 	std::cout<<'\n';
			// 	std::cout<<test<<' ';
			// 	std::cout<<'\n';
			// } 
			return std::make_shared<tree<Data>>(contract_type::contract(a->val, b->val), a, b);
		}
	};

	/**
	 * \brief 对树的操作：根节点的值进行改变
	 * 
	 */
	template <typename absorb_type>
	struct Tree_act {
		template <typename Data, typename Data2, typename NoUse>
		std::shared_ptr<tree<Data>> operator()(std::shared_ptr<tree<Data>> const & a, const Data2 & b, const NoUse & c) const {
			a->val = absorb_type::absorb(a->val, b);
			return a;
		}
	};


	/**
	 * \brief 递归地将树的节点转化为dot脚本
	 * 
	 */
	template <typename Data, typename show_val_type>
	void gviz_nodes(const tree<Data> & node, std::ostream & dot_content, const std::string & nodename,show_val_type && show_val) {
		std::string nodelable = show_val(node.val);
		dot_content << "  " << nodename << " [ color=" << gviz_theme["node_strokecolor"] << ", label = \"" << nodelable
						<< "\", fontcolor=" << gviz_theme["node_fontcolor"] << ", fontname=" << gviz_theme["node_fontname"] << "];\n";

		if (node.left_child) {
			dot_content << "  " << nodename << " -> " << nodename << "l"
							<< " [fontcolor=" << gviz_theme["edge_fontcolor"] << ", fontname=" << gviz_theme["edge_fontname"]
							<< ", color=" << gviz_theme["edge_strokecolor"] << "];\n";
			gviz_nodes<Data>(*(node.left_child), dot_content, nodename + 'l',show_val);
		}
		if (node.right_child) {
			dot_content << "  " << nodename << " -> " << nodename << "r"
							<< " [fontcolor=" << gviz_theme["edge_fontcolor"] << ", fontname=" << gviz_theme["edge_fontname"]
							<< ", color=" << gviz_theme["edge_strokecolor"] << "];\n";
			gviz_nodes<Data>(*(node.right_child), dot_content, nodename + 'r',show_val);
		}
	}

	/**
	 * \brief 将树转化为dot脚本用于作图
	 * 
	 */
	template <typename Data>
	template <typename show_val_type>
	std::string tree<Data>::gviz(show_val_type && show_val) const {
		std::stringstream dot_content;
		std::string grp;

		dot_content << "digraph G {\n";
		dot_content << "  scale=2\n";
		dot_content << "  dpi=160\n";
		dot_content << "  bgcolor=" << gviz_theme["global_bgcolor"] << "\n";
		dot_content << "  fontcolor=" << gviz_theme["global_fontcolor"] << "\n";
		dot_content << "  fontname=" << gviz_theme["global_fontname"] << "\n";
		dot_content << "  label = \"figure of tree\"\n";

		std::string nodename = "t";

		gviz_nodes<Data>(*this, dot_content, nodename, show_val);

		dot_content << "}\n";

		// std::cout<<dot_content.str();
		return dot_content.str();
	}

} // namespace net
#endif