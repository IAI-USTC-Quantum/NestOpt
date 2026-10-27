/**
 * \file raw_tree.hpp
 *
 * \brief Raw-pointer tree node.
 */

#ifndef UTIL_RAW_TREE_HPP
#define UTIL_RAW_TREE_HPP

#include <algorithm>
#include <assert/assert.hpp>
#include <functional>
#include <iostream>
#include <stack>
#include <string>
#include <vector>

namespace tree {

	template <typename Tree, typename Apply>
	void traverse(Tree * tree, Apply fun);

	template <typename Data>
	struct raw_tree {
		using DataType = Data;

		Data val;

		raw_tree<Data> * left_child = nullptr;
		raw_tree<Data> * right_child = nullptr;
		raw_tree<Data> * parent = nullptr;

		raw_tree() = default;
		raw_tree(const Data & D) : val(D){};
		raw_tree(const Data & D, raw_tree<Data> * Tree1, raw_tree<Data> * Tree2) :
			val(D), left_child(Tree1), right_child(Tree2) {
			if(left_child)
				left_child->parent = this;
			if(right_child)
				right_child->parent = this;
		};
		raw_tree(const raw_tree<Data> &) = default;
		raw_tree<Data> & operator=(const raw_tree<Data> &) = default;
		raw_tree(raw_tree<Data> &&) = default;
		raw_tree<Data> & operator=(raw_tree<Data> &&) = default;
		~raw_tree() = default;

		raw_tree<Data> * get_self(raw_tree<Data> * root){
			if(!parent)
				return root;
			else if(this == parent->left_child)
				return parent->left_child;
			else
				return parent->right_child;
		}

		raw_tree<Data> * sibling(){
			if(!parent)
				return nullptr;
			else if(this == parent->left_child)
				return parent->right_child;
			else
				return parent->left_child;
		}

		bool is_left_child(){
			return parent && this == parent->left_child;
		}

		bool is_right_child(){
			return parent && this == parent->right_child;
		}

		void set_left_child(raw_tree<Data> * child){
			left_child = child;
			if(left_child)
				left_child->parent = this;
		}

		void set_right_child(raw_tree<Data> * child){
			right_child = child;
			if(right_child)
				right_child->parent = this;
		}

		void set_children(raw_tree<Data> * left, raw_tree<Data> * right){
			set_left_child(left);
			set_right_child(right);
		}

		raw_tree<Data> * produce_left_child(const Data & D){
			left_child = new raw_tree<Data>(D);
			left_child->parent = this;
			return left_child;
		}

		raw_tree<Data> * produce_left_child(){
			left_child = new raw_tree<Data>();
			left_child->parent = this;
			return left_child;
		}

		raw_tree<Data> * produce_right_child(const Data & D){
			right_child = new raw_tree<Data>(D);
			right_child->parent = this;
			return right_child;
		}

		raw_tree<Data> * produce_right_child(){
			right_child = new raw_tree<Data>();
			right_child->parent = this;
			return right_child;
		}

		void clear(){
			left_child = nullptr;
			right_child = nullptr;
			parent = nullptr;
			val = Data();
		}

		template <typename TreeType2>
		TreeType2 * fmap(std::function<typename TreeType2::DataType(const DataType &)> f) const {
			TreeType2 * result = new TreeType2(f(val));
			if(left_child){
				result->left_child = left_child->template fmap<TreeType2>(f);
				result->left_child->parent = result;
			}
			if(right_child){
				result->right_child = right_child->template fmap<TreeType2>(f);
				result->right_child->parent = result;
			}
			return result;
		}

		raw_tree<Data> * copy(std::function<Data(const Data &)> f) const {
			raw_tree<Data> * result = new raw_tree<Data>();
			if(left_child){
				result->left_child = left_child->copy(f);
				result->left_child->parent = result;
			}
			if(right_child){
				result->right_child = right_child->copy(f);
				result->right_child->parent = result;
			}
			result->val = f(val);
			return result;
		}

		raw_tree<Data> * copy() const {
			return copy([&](const Data & a)->Data{return a;});
		}

		bool contains(raw_tree<Data> * sub_tree) const{
			return (this == sub_tree) ||
				(left_child && left_child->contains(sub_tree)) ||
				(right_child && right_child->contains(sub_tree));
		}

		bool is_descendent_of(raw_tree<Data> * ancestor) const{
			return parent && ((parent == ancestor) || parent->is_descendent_of(ancestor));
		}

		bool is_weak_descendent_of(raw_tree<Data> * ancestor) const{
			return (this == ancestor) || is_descendent_of(ancestor);
		}

		int size() const {
			int res = 1;
			if(left_child)
				res += left_child->size();
			if(right_child)
				res += right_child->size();
			return res;
		}

		bool is_leaf() const {
			return !left_child && !right_child;
		}

		int leaf_size() const {
			int res = is_leaf() ? 1 : 0;
			if(left_child)
				res += left_child->leaf_size();
			if(right_child)
				res += right_child->leaf_size();
			return res;
		}

		void fope(std::function<DataType(const DataType &)> f) {
			if(left_child)
				left_child->fope(f);
			if(right_child)
				right_child->fope(f);
			val = f(val);
		}

		void replace_by(const raw_tree<Data> & t) {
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
			raw_tree<Data> * pos;
			ResultType * this_val = nullptr;
			ResultType left_child_val;
			ResultType right_child_val;

			track_item(raw_tree<Data> * p, ResultType & v) : pos(p), this_val(&v){};

			void calc(std::function<ResultType(Data &, const ResultType &, const ResultType &)> f3,
				std::function<ResultType(Data &, const ResultType &)> f2,
				std::function<ResultType(Data &)> f1 ){
				if(!pos->right_child && !pos->left_child)
					*this_val = f1(pos->val);
				else if(pos->right_child && !pos->left_child)
					*this_val = f2(pos->val, right_child_val);
				else if(!pos->right_child && pos->left_child)
					*this_val = f2(pos->val, left_child_val);
				else
					*this_val = f3(pos->val, left_child_val, right_child_val);
			}
		};

		int depth(){
			return reduce<int>(
			[&](auto & thisval, const auto & left_child, const auto & right_child){
				return std::max(left_child, right_child) + 1;
			}, [&](auto & thisval, const auto & single_child){
				return single_child + 1;
			}, [&](auto & thisval){
				return 1;
			});
		}

		std::vector<int> pos(){
			std::vector<int> rev_result;
			raw_tree<Data> * a = this;
			while(a->parent){
				if(a == a->parent->left_child)
					rev_result.push_back(0);
				else
					rev_result.push_back(1);
				a = a->parent;
			}
			return std::vector<int>(rev_result.rbegin(), rev_result.rend());
		}

		std::vector<int> pos(raw_tree<Data> * root){
			std::vector<int> rev_result;
			raw_tree<Data> * a = this;
			while(a->parent != root){
				UTIL_ALWAYS_ASSERT("raw_tree", a->parent, "in pos, root is not actually a root!")
				if(a == a->parent->left_child)
					rev_result.push_back(0);
				else
					rev_result.push_back(1);
				a = a->parent;
			}
			return std::vector<int>(rev_result.rbegin(), rev_result.rend());
		}

		raw_tree<Data> * at(raw_tree<Data> * from, const std::vector<int> & pos){
			raw_tree<Data> * result = from;
			for(auto & i : pos){
				UTIL_ALWAYS_ASSERT("raw_tree", result, "in at, pos exceed range!")
				if(i == 0)
					result = result->left_child;
				else
					result = result->right_child;
			}
			return result;
		}

		template<typename ResultType>
		ResultType reduce(std::function<ResultType(Data &, const ResultType &, const ResultType &)> f3,
			std::function<ResultType(Data &, const ResultType &)> f2,
			std::function<ResultType(Data &)> f1) {

			std::stack<track_item<ResultType>> track;
			ResultType res;
			track.push(track_item<ResultType>(this, res));
			raw_tree<Data> * node_saved;
			bool first_time = true;
			while(true){
				if(!first_time){
					while(true){
						track.top().calc(f3, f2, f1);
						node_saved = track.top().pos;
						track.pop();
						if(track.empty())
							return res;
						if(node_saved == track.top().pos->left_child && track.top().pos->right_child){
							track.push(track_item<ResultType>(track.top().pos->right_child, track.top().right_child_val));
							break;
						}
					}
				}
				first_time = false;

				while(track.top().pos->left_child || track.top().pos->right_child){
					if(track.top().pos->left_child)
						track.push(track_item<ResultType>(track.top().pos->left_child, track.top().left_child_val));
					else
						track.push(track_item<ResultType>(track.top().pos->right_child, track.top().right_child_val));
				}
			}
		}

		template<typename ResultType>
		ResultType reduce_rec(std::function<ResultType(DataType &, const ResultType &, const ResultType &)> f3,
			std::function<ResultType(DataType &, const ResultType &)> f2,
			std::function<ResultType(DataType &)> f1) {
			if(!left_child && !right_child)
				return f1(val);
			else if(right_child && !left_child)
				return f2(val, right_child->reduce_rec(f3, f2, f1));
			else if(!right_child && left_child)
				return f2(val, left_child->reduce_rec(f3, f2, f1));
			else
				return f3(val, left_child->reduce_rec(f3, f2, f1), right_child->reduce_rec(f3, f2, f1));
		}

		int leaf_num(){
			return reduce<int>(
				[&](auto & thisval, const auto & left_child, const auto & right_child){
					return left_child + right_child;
				}, [&](auto & thisval, const auto & single_child){
					return single_child;
				}, [&](auto & thisval){
					return 1;
				});
		}

		template <typename OS, typename OutputType>
		void output(OS && os, OutputType && output_fun, bool verbose, std::string prefix = "") const {
			if(verbose || (!left_child && !right_child)){
				os << prefix << ' ';
				output_fun(val);
			}
			if(left_child)
				left_child->output(os, output_fun, verbose, prefix + 'l');
			if(right_child)
				right_child->output(os, output_fun, verbose, prefix + 'r');
		}

		template <typename OS, typename OutputType>
		bool write(OS && os, OutputType && output_fun) const {
			os << size() << '\n';
			if(os.fail()){
				std::cout << "fail to write!\n";
				return false;
			}
			int ord = 0;
			return write_inner(os, output_fun, ord);
		}

		template <typename OS, typename OutputType>
		bool write_inner(OS && os, OutputType && output_fun, int & ord) const {
			int left_child_id = -1, right_child_id = -1;
			if(left_child){
				left_child->write_inner(os, output_fun, ord);
				left_child_id = ord - 1;
			}
			if(right_child){
				right_child->write_inner(os, output_fun, ord);
				right_child_id = ord - 1;
			}
			os << ord << ' ' << bool(left_child) << ' ' << left_child_id << ' ' <<
				bool(right_child) << ' ' << right_child_id << '\n';
			if(os.fail()){
				std::cout << "fail to write!\n";
				return false;
			}
			ord++;
			output_fun(os, val);
			return os.fail();
		}

		template <typename IS, typename InputType>
		bool read(IS && is, InputType && input_fun) {
			int tree_size;
			is >> tree_size;
			if(is.fail()){
				std::cout << "fail to read!\n";
				return false;
			}

			std::vector<raw_tree<Data> *> nodes(tree_size);
			for(int i = 0; i < tree_size; ++i){
				int ord;
				bool left_child_exist, right_child_exist;
				int left_child_id, right_child_id;
				raw_tree<Data> * left = nullptr;
				raw_tree<Data> * right = nullptr;
				is >> ord >> left_child_exist >> left_child_id >> right_child_exist >> right_child_id;
				if(is.fail())
					return false;
				if(left_child_exist)
					left = nodes[left_child_id];
				if(right_child_exist)
					right = nodes[right_child_id];
				Data this_val;
				input_fun(is, this_val);
				if(is.fail())
					return false;
				if(ord == tree_size - 1){
					val = this_val;
					left_child = left;
					right_child = right;
					parent = nullptr;
					if(left_child)
						left_child->parent = this;
					if(right_child)
						right_child->parent = this;
					nodes[ord] = this;
				}else{
					nodes[ord] = new raw_tree<Data>(this_val, left, right);
				}
			}
			return is.fail();
		}

		bool consistency_non_root(){
			bool res = true;
			if(left_child){
				res = res && (left_child->parent == this);
				if(!(left_child->parent == this))
					std::cout << "left_child parent inconsistency\n";
				res = res && left_child->consistency_non_root();
			}
			if(right_child){
				res = res && (right_child->parent == this);
				if(!(right_child->parent == this))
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
				if(!(left_child->parent == this))
					std::cout << "left_child parent inconsistency\n";
				res = res && left_child->binary_consistency_non_root();
			}
			if(right_child){
				res = res && (right_child->parent == this);
				if(!(right_child->parent == this))
					std::cout << "right_child parent inconsistency\n";
				res = res && right_child->binary_consistency_non_root();
			}
			if((left_child && !right_child) || (!left_child && right_child)){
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

	template <typename Data>
	void delete_subtree(raw_tree<Data> * root){
		if(!root)
			return;
		delete_subtree(root->left_child);
		delete_subtree(root->right_child);
		delete root;
	}

	template <typename Tree, typename Apply>
	void traverse(Tree * tree, Apply fun) {
		std::stack<Tree *> track;
		track.push(tree);
		Tree * node_saved;
		bool first_time = true;
		while(true){
			if(!first_time){
				while(true){
					fun(track.top());
					node_saved = track.top();
					track.pop();
					if(track.empty())
						return;
					if(node_saved == track.top()->left_child && track.top()->right_child){
						track.push(track.top()->right_child);
						break;
					}
				}
			}
			first_time = false;

			while(track.top()->left_child || track.top()->right_child){
				if(track.top()->left_child)
					track.push(track.top()->left_child);
				else
					track.push(track.top()->right_child);
			}
		}
	}

	template <typename Tree, typename Apply>
	void traverse_rec(Tree * tree, Apply fun) {
		if(tree->left_child)
			traverse_rec(tree->left_child, fun);
		if(tree->right_child)
			traverse_rec(tree->right_child, fun);
		fun(tree);
	}

	template <typename contract_type>
	struct Raw_tree_combine {
		template <typename Data, typename NoUse>
		raw_tree<Data> * operator()(raw_tree<Data> * const & a, raw_tree<Data> * const & b,
			const NoUse & c) const {
			(void)c;
			return new raw_tree<Data>(contract_type::contract(a->val, b->val), a, b);
		}
	};

	template <typename absorb_type>
	struct Raw_tree_act {
		template <typename Data, typename Data2, typename NoUse>
		raw_tree<Data> * operator()(raw_tree<Data> * const & a, const Data2 & b, const NoUse & c) const {
			(void)c;
			a->val = absorb_type::absorb(a->val, b);
			return a;
		}
	};
}

#endif
