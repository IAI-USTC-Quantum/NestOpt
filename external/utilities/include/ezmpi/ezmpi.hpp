/**
 * \file ezmpi.hpp
 * 
 * \brief This libirary is for the purpose as an easy to use API for
 * the MPI package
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

#ifndef UTIL_EZMPI_HPP
#define UTIL_EZMPI_HPP

#include <vector>
#include <complex>
#include <chrono>
#include <iostream>
#include <mpi.h>

namespace ezmpi {

	struct mpi_t {
		int size = 1;
		int rank = 0;
		std::vector<int> mpi_loc_temp;
		static bool initialized() {
			int result;
			MPI_Initialized(&result);
			return result;
		}
		static bool finalized() {
			int result;
			MPI_Finalized(&result);
			return result;
		}
		mpi_t() noexcept {
			if (!initialized()) 
				MPI_Init(nullptr, nullptr);
			MPI_Comm_size(MPI_COMM_WORLD, &size);
			MPI_Comm_rank(MPI_COMM_WORLD, &rank);
			mpi_loc_temp.resize(size*8);
		}
		~mpi_t() noexcept {
			if (!finalized()) 
				MPI_Finalize();
		}

		static void barrier(MPI_Comm Comm = MPI_COMM_WORLD) {
			MPI_Barrier(Comm);
		}

		template<typename Type>
		void broadcast(Type& val, int root, MPI_Comm = MPI_COMM_WORLD) const{
			return val.bcast(root);
		};

		template<typename Type>
		void broadcast_ptr(Type* val, int root, MPI_Comm = MPI_COMM_WORLD) const;

		template<typename Type>
		Type reduce(const Type&, int, MPI_Comm = MPI_COMM_WORLD) const;

		template<typename Type>
		Type all_reduce(const Type& val, MPI_Comm = MPI_COMM_WORLD) const{
			return val.all_reduce();
		};

		template<typename Type>
		void broadcast_ptr(Type *, int, int, MPI_Comm = MPI_COMM_WORLD) const;

		template<typename Type>
		void reduce_ptr(const Type *, Type *, int, int, MPI_Comm = MPI_COMM_WORLD) const;

		template<typename Type>
		void all_reduce_ptr(const Type * , Type *, int, MPI_Comm = MPI_COMM_WORLD) const;

		template<typename Type>
		void transmit(const Type &, Type &, int, int) const;

		template<typename Type>
		void transmit(Type &, int, int) const;

		template<typename Type, typename Pack, typename Unpack>
		void broadcast_mannually(Type&, int, Pack &&, Unpack &&) const;

		template<typename Type, typename AddEqFun, typename Pack, typename Unpack>
		Type reduce_mannually(const Type&, int, AddEqFun &&, Pack &&, Unpack &&);

		template<typename Type, typename AddEqFun, typename Pack, typename Unpack>
		Type reduce_mannually(const Type&, int, const std::vector<int> &, AddEqFun &&, Pack &&, Unpack &&);

		template<typename Type, typename AddEqFun, typename Pack, typename Unpack>
		Type all_reduce_mannually(const Type&, AddEqFun &&, Pack &&, Unpack &&);

		template<typename Type, typename AddEqFun, typename Pack, typename Unpack>
		Type all_reduce_mannually(const Type&, const std::vector<int> &, AddEqFun &&, Pack &&, Unpack &&);

		template<typename Type, typename Pack, typename Unpack>
		void transmit_mannually(const Type &, Type &, int, int, Pack &&, Unpack &&);

		template<typename Type, typename Pack, typename Unpack>
		void transmit_mannually(Type &, int, int, Pack &&, Unpack &&);

		int create_mpi_loc(std::vector<int> &, const std::vector<int> &);
		int create_mpi_loc(std::vector<int> &);

	};
	inline mpi_t mpi;

	template<typename IOS>
	struct mask {
		IOS io;
		IOS & io_r;
		int io_rank;
		mask(IOS& io_in, int io_rank_in) : io_r(io_in), io(NULL), io_rank(io_rank_in) {}
		mask(IOS&& io_in, int io_rank_in) : io_r(io), io(std::move(io_in)), io_rank(io_rank_in) {}
		mask(IOS& io_in) : io_r(io_in), io(NULL), io_rank(0) {}
		mask(IOS&& io_in) : io_r(io), io(std::move(io_in)), io_rank(0) {}

		IOS& stream(){
			return io_r;
		}

		template<typename Type>
		mask<IOS>& operator<<(const Type& value) & {
			if (mpi.rank == io_rank) {
				io_r << value;
			}
			return *this;
		}

		template<typename Type>
		mask<IOS>&& operator<<(const Type& value) && {
			if (mpi.rank == io_rank) {
				io_r << value;
			}
			return std::move(*this);
		}
		
		template<typename Type>
		mask<IOS>& operator>>(const Type& value) & {
			if (mpi.rank == io_rank) {
				io_r >> value;
			}
			return *this;
		}

		template<typename Type>
		mask<IOS>&& operator>>(const Type& value) && {
			if (mpi.rank == io_rank) {
				io_r >> value;
			}
			return std::move(*this);
		}

		mask<IOS>&& flush() && {
			if (mpi.rank == io_rank) {
				io_r.flush();
			}
			return std::move(*this);
		}
		
		mask<IOS>& flush() & {
			if (mpi.rank == io_rank) {
				io_r.flush();
			}
			return *this;
		}
	};

	template<typename Type, typename Pack, typename Unpack>
	void mpi_t::broadcast_mannually(Type& v, int root, Pack && pack, Unpack && unpack) const{
		std::string str_value;
		if(rank == root)
			str_value=pack(v);
		broadcast(str_value,root);
		v=unpack(str_value);
	}

#define QCTN_DEFINE_BCAST_SCALAR(CTYPE, TYPE) \
	template<> \
	void mpi_t::broadcast<CTYPE>(CTYPE & v, int root, MPI_Comm comm) const { \
		MPI_Bcast(&v, 1, TYPE, root, comm); \
	}

	QCTN_DEFINE_BCAST_SCALAR(std::complex<double>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_BCAST_SCALAR(double,MPI_DOUBLE)
	QCTN_DEFINE_BCAST_SCALAR(int,MPI_INT)

#define QCTN_DEFINE_BCAST_VECTOR(CTYPE, TYPE) \
	template<> \
	void mpi_t::broadcast<CTYPE>(CTYPE & v, int root, MPI_Comm comm) const { \
		int s; \
		if(rank == root) \
			s = v.size(); \
		MPI_Bcast(&s, 1, MPI_INT, root, comm); \
		v.resize(s); \
		MPI_Bcast(v.data(), v.size(), TYPE, root, comm); \
	}

	QCTN_DEFINE_BCAST_VECTOR(std::vector<std::complex<double>>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_BCAST_VECTOR(std::vector<double>,MPI_DOUBLE)
	QCTN_DEFINE_BCAST_VECTOR(std::vector<int>,MPI_INT)
	QCTN_DEFINE_BCAST_VECTOR(std::string,MPI_CHAR)

#define QCTN_DEFINE_BCAST_POINTER(CTYPE, TYPE) \
	template<> \
	void mpi_t::broadcast_ptr<CTYPE>(CTYPE * v, int length, int root, MPI_Comm comm) const { \
		MPI_Bcast(v, length, TYPE, root, comm); \
	}

	QCTN_DEFINE_BCAST_POINTER(std::complex<double>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_BCAST_POINTER(double,MPI_DOUBLE)
	QCTN_DEFINE_BCAST_POINTER(int,MPI_INT)

#define QCTN_DEFINE_ALLREDUCE_SCALAR(CTYPE, TYPE) \
	template<> \
	CTYPE mpi_t::all_reduce<CTYPE>(const CTYPE& value, MPI_Comm comm) const{ \
		CTYPE res; \
		MPI_Allreduce(&value,&res,1,TYPE,MPI_SUM,comm); \
		return res; \
	}

	QCTN_DEFINE_ALLREDUCE_SCALAR(std::complex<double>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_ALLREDUCE_SCALAR(double,MPI_DOUBLE)
	QCTN_DEFINE_ALLREDUCE_SCALAR(int,MPI_INT)

#define QCTN_DEFINE_ALLREDUCE_VECTOR(CTYPE, TYPE) \
	template<> \
	CTYPE mpi_t::all_reduce<CTYPE>(const CTYPE& value, MPI_Comm comm) const{ \
		CTYPE res(value.size()); \
		MPI_Allreduce(&value,&res,value.size(),TYPE,MPI_SUM,comm); \
		return res; \
	}

	QCTN_DEFINE_ALLREDUCE_VECTOR(std::vector<std::complex<double>>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_ALLREDUCE_VECTOR(std::vector<double>,MPI_DOUBLE)
	QCTN_DEFINE_ALLREDUCE_VECTOR(std::vector<int>,MPI_INT)

#define QCTN_DEFINE_ALLREDUCE_POINTER(CTYPE, TYPE) \
	template<> \
	void mpi_t::all_reduce_ptr<CTYPE>(const CTYPE * ptr, CTYPE * dest, int length, MPI_Comm comm) const{ \
		if(ptr == dest) \
			MPI_Allreduce(MPI_IN_PLACE,dest,length,TYPE,MPI_SUM,comm); \
		else \
			MPI_Allreduce(ptr,dest,length,TYPE,MPI_SUM,comm); \
	}

	QCTN_DEFINE_ALLREDUCE_POINTER(std::complex<double>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_ALLREDUCE_POINTER(double,MPI_DOUBLE)
	QCTN_DEFINE_ALLREDUCE_POINTER(int,MPI_INT)

#define QCTN_DEFINE_REDUCE_SCALAR(CTYPE, TYPE) \
	template<> \
	CTYPE mpi_t::reduce<CTYPE>(const CTYPE& value, int root, MPI_Comm comm) const{ \
		CTYPE res; \
		MPI_Reduce(&value,&res,1,TYPE,MPI_SUM,root,comm); \
		return res; \
	}

	QCTN_DEFINE_REDUCE_SCALAR(std::complex<double>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_REDUCE_SCALAR(double,MPI_DOUBLE)
	QCTN_DEFINE_REDUCE_SCALAR(int,MPI_INT)

#define QCTN_DEFINE_REDUCE_VECTOR(CTYPE, TYPE) \
	template<> \
	CTYPE mpi_t::reduce<CTYPE>(const CTYPE& value, int root, MPI_Comm comm) const{ \
		CTYPE res(value.size()); \
		MPI_Reduce(&value,&res,value.size(),TYPE,MPI_SUM,root,comm); \
		return res; \
	}

	QCTN_DEFINE_REDUCE_VECTOR(std::vector<std::complex<double>>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_REDUCE_VECTOR(std::vector<double>,MPI_DOUBLE)
	QCTN_DEFINE_REDUCE_VECTOR(std::vector<int>,MPI_INT)

#define QCTN_DEFINE_REDUCE_POINTER(CTYPE, TYPE) \
	template<> \
	void mpi_t::reduce_ptr<CTYPE>(const CTYPE * ptr, CTYPE * dest, int length, int root, MPI_Comm comm) const{ \
		if(ptr == dest){ \
			if(rank == root) \
				MPI_Reduce(MPI_IN_PLACE,dest,length,TYPE,MPI_SUM,root,comm); \
			else \
				MPI_Reduce(ptr,dest,length,TYPE,MPI_SUM,root,comm); \
		}else \
			MPI_Reduce(ptr,dest,length,TYPE,MPI_SUM,root,comm); \
	}

	QCTN_DEFINE_REDUCE_POINTER(std::complex<double>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_REDUCE_POINTER(double,MPI_DOUBLE)
	QCTN_DEFINE_REDUCE_POINTER(int,MPI_INT)

#define QCTN_DEFINE_TRANSMIT_SCALAR(CTYPE, TYPE) \
	template<> \
	void mpi_t::transmit<CTYPE>(const CTYPE & value_send, CTYPE & value_receive, int mpi_send, int mpi_receive) const{ \
		MPI_Status stat; \
		if(rank==mpi_send) \
			MPI_Send(&value_send, 1, TYPE, mpi_receive, 0, MPI_COMM_WORLD); \
		if(rank==mpi_receive) \
			MPI_Recv(&value_receive, 1, TYPE, mpi_send, 0, MPI_COMM_WORLD, &stat); \
	}

	QCTN_DEFINE_TRANSMIT_SCALAR(std::complex<double>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_TRANSMIT_SCALAR(double,MPI_DOUBLE)
	QCTN_DEFINE_TRANSMIT_SCALAR(int,MPI_INT)

#define QCTN_DEFINE_TRANSMIT_VECTOR(CTYPE, TYPE) \
	template<> \
	void mpi_t::transmit<CTYPE>(const CTYPE & value_send, CTYPE & value_receive, int mpi_send, int mpi_receive) const{ \
		int value_size; \
		MPI_Status stat; \
		if(rank==mpi_send){ \
			value_size = value_send.size(); \
			MPI_Send(&value_size, 1, MPI_INT, mpi_receive, 0, MPI_COMM_WORLD); \
			MPI_Send(value_send.data(), value_size, TYPE, mpi_receive, 0, MPI_COMM_WORLD); \
		} \
		if(rank==mpi_receive){ \
			MPI_Recv(&value_size, 1, MPI_INT, mpi_send, 0, MPI_COMM_WORLD, &stat); \
			value_receive.resize(value_size); \
			MPI_Recv(value_receive.data(), value_size, TYPE, mpi_send, 0, MPI_COMM_WORLD, &stat); \
		} \
	}

	QCTN_DEFINE_TRANSMIT_VECTOR(std::string,MPI_CHAR)
	QCTN_DEFINE_TRANSMIT_VECTOR(std::vector<std::complex<double>>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_TRANSMIT_VECTOR(std::vector<double>,MPI_DOUBLE)
	QCTN_DEFINE_TRANSMIT_VECTOR(std::vector<int>,MPI_INT)

#define QCTN_DEFINE_TRANSMIT_INPLACE_SCALAR(CTYPE, TYPE) \
	template<> \
	void mpi_t::transmit<CTYPE>(CTYPE & value_send_receive, int mpi_send, int mpi_receive) const{ \
		MPI_Status stat; \
		if(rank==mpi_send) \
			MPI_Send(&value_send_receive, 1, TYPE, mpi_receive, 0, MPI_COMM_WORLD); \
		if(rank==mpi_receive) \
			MPI_Recv(&value_send_receive, 1, TYPE, mpi_send, 0, MPI_COMM_WORLD, &stat); \
	}

	QCTN_DEFINE_TRANSMIT_INPLACE_SCALAR(std::complex<double>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_TRANSMIT_INPLACE_SCALAR(double,MPI_DOUBLE)
	QCTN_DEFINE_TRANSMIT_INPLACE_SCALAR(int,MPI_INT)

#define QCTN_DEFINE_TRANSMIT_INPLACE_VECTOR(CTYPE, TYPE) \
	template<> \
	void mpi_t::transmit<CTYPE>(CTYPE & value_send_receive, int mpi_send, int mpi_receive) const{ \
		int value_size; \
		MPI_Status stat; \
		if(rank==mpi_send){ \
			value_size = value_send_receive.size(); \
			MPI_Send(&value_size, 1, MPI_INT, mpi_receive, 0, MPI_COMM_WORLD); \
			MPI_Send(value_send_receive.data(), value_size, TYPE, mpi_receive, 0, MPI_COMM_WORLD); \
		} \
		if(rank==mpi_receive){ \
			MPI_Recv(&value_size, 1, MPI_INT, mpi_send, 0, MPI_COMM_WORLD, &stat); \
			value_send_receive.resize(value_size); \
			MPI_Recv(value_send_receive.data(), value_size, TYPE, mpi_send, 0, MPI_COMM_WORLD, &stat); \
		} \
	}

	QCTN_DEFINE_TRANSMIT_INPLACE_VECTOR(std::string,MPI_CHAR)
	QCTN_DEFINE_TRANSMIT_INPLACE_VECTOR(std::vector<std::complex<double>>,MPI_CXX_DOUBLE_COMPLEX)
	QCTN_DEFINE_TRANSMIT_INPLACE_VECTOR(std::vector<double>,MPI_DOUBLE)
	QCTN_DEFINE_TRANSMIT_INPLACE_VECTOR(std::vector<int>,MPI_INT)

	template<typename Type, typename Pack, typename Unpack>
	void mpi_t::transmit_mannually(const Type & value_send, Type & value_receive, int mpi_send, int mpi_receive, Pack && pack, Unpack && unpack){
		int str_size;
		decltype((pack(value_send))) pack_value;
		MPI_Status stat;
		if(rank==mpi_send)
			pack_value = pack(value_send);
		transmit(pack_value,mpi_send,mpi_receive);
		if(rank==mpi_receive)
			value_receive = unpack(pack_value);
	}

	template<typename Type, typename Pack, typename Unpack>
	void mpi_t::transmit_mannually(Type & value_send_receive, int mpi_send, int mpi_receive, Pack && pack, Unpack && unpack){
		int str_size;
		decltype((pack(value_send_receive))) pack_value;
		MPI_Status stat;
		if(rank==mpi_send)
			pack_value = pack(value_send_receive);
		transmit(pack_value,mpi_send,mpi_receive);
		if(rank==mpi_receive)
			value_send_receive = unpack(pack_value);
	}

	int mpi_t::create_mpi_loc(std::vector<int> & mpi_loc, const std::vector<int> & procs){ // binary tree topology
		int steps=0;
		std::vector<int> untreated=procs;
		int untreated_num=procs.size();
		int treating_num;
		while(untreated_num>1){
			treating_num=untreated_num;
			untreated_num=0;
			for(int i=0;i<treating_num;i+=2){
				if(i == treating_num-1){
					untreated[untreated_num++]=untreated[i];
				}else{
					mpi_loc[2*steps]=untreated[i];
					mpi_loc[2*steps+1]=untreated[i+1];
					steps++;
					untreated[untreated_num++]=untreated[i+1];
				}
			}
		}
		return steps;
	}

	int mpi_t::create_mpi_loc(std::vector<int> & mpi_loc){ // binary tree topology
		int steps=0;
		std::vector<int> untreated(size);
		for(int i=0;i<size;++i)
			untreated[i]=i;
		int untreated_num=size;
		int treating_num;
		while(untreated_num>1){
			treating_num=untreated_num;
			untreated_num=0;
			for(int i=0;i<treating_num;i+=2){
				if(i == treating_num-1){
					untreated[untreated_num++]=untreated[i];
				}else{
					mpi_loc[2*steps]=untreated[i];
					mpi_loc[2*steps+1]=untreated[i+1];
					steps++;
					untreated[untreated_num++]=untreated[i+1];
				}
			}
		}
		return steps;
	}

	template<typename Type, typename AddEqFun, typename Pack, typename Unpack>
	Type mpi_t::all_reduce_mannually(const Type& value, const std::vector<int> & procs, AddEqFun && addeq, Pack && pack, Unpack && unpack){

		int steps = create_mpi_loc(mpi_loc_temp,procs);
		Type value_cumu=value;
		Type value_receive;
		for(int i=0;i<steps;++i){
			transmit_mannually(value_cumu,value_receive,mpi_loc_temp[2*i],mpi_loc_temp[2*i+1],pack,unpack);
			if(rank == mpi_loc_temp[2*i+1])
				addeq(value_cumu,value_receive);
		}
		for(int i=steps-1;i>=0;--i)
			transmit_mannually(value_cumu,value_cumu,mpi_loc_temp[2*i+1],mpi_loc_temp[2*i],pack,unpack);
		return value_cumu;
	}

	template<typename Type, typename AddEqFun, typename Pack, typename Unpack>
	Type mpi_t::all_reduce_mannually(const Type& value, AddEqFun && addeq, Pack && pack, Unpack && unpack){

		int steps = create_mpi_loc(mpi_loc_temp);
		Type value_cumu=value;
		Type value_receive;
		for(int i=0;i<steps;++i){
			//mask(std::cout,0)<<"phase 1 from "<<mpi_loc_temp[2*i]<<" to "<<mpi_loc_temp[2*i+1]<<'\n';
			transmit_mannually(value_cumu,value_receive,mpi_loc_temp[2*i],mpi_loc_temp[2*i+1],pack,unpack);
			if(rank == mpi_loc_temp[2*i+1])
				addeq(value_cumu,value_receive);
		}
		for(int i=steps-1;i>=0;--i){
			//mask(std::cout,0)<<"phase 2 from "<<mpi_loc_temp[2*i+1]<<" to "<<mpi_loc_temp[2*i]<<'\n';
			transmit_mannually(value_cumu,value_cumu,mpi_loc_temp[2*i+1],mpi_loc_temp[2*i],pack,unpack);
		}
		return value_cumu;
	}

	template<typename Type, typename AddEqFun, typename Pack, typename Unpack>
	Type mpi_t::reduce_mannually(const Type& value, int root, const std::vector<int> & procs, AddEqFun && addeq, Pack && pack, Unpack && unpack){

		int steps = create_mpi_loc(mpi_loc_temp,procs);
		Type value_cumu=value;
		Type value_receive;
		for(int i=0;i<steps;++i){
			transmit_mannually(value_cumu,value_receive,mpi_loc_temp[2*i],mpi_loc_temp[2*i+1],pack,unpack);
			if(rank == mpi_loc_temp[2*i+1])
				addeq(value_cumu,value_receive);
		}
		transmit_mannually(value_cumu,value_cumu,mpi_loc_temp[2*steps-1],root,pack,unpack);
		return value_cumu;
	}

	template<typename Type, typename AddEqFun, typename Pack, typename Unpack>
	Type mpi_t::reduce_mannually(const Type& value, int root, AddEqFun && addeq, Pack && pack, Unpack && unpack){

		int steps = create_mpi_loc(mpi_loc_temp);
		Type value_cumu=value;
		Type value_receive;
		for(int i=0;i<steps;++i){
			transmit_mannually(value_cumu,value_receive,mpi_loc_temp[2*i],mpi_loc_temp[2*i+1],pack,unpack);
			if(rank == mpi_loc_temp[2*i+1])
				addeq(value_cumu,value_receive);
		}
		transmit_mannually(value_cumu,value_cumu,mpi_loc_temp[2*steps-1],root,pack,unpack);
		return value_cumu;
	}

}
#endif