// error detection
#ifndef UTIL_ASSERT_HPP
#define UTIL_ASSERT_HPP
#include <iostream>
	
#define UTIL_ALWAYS_ASSERT(mod, expr,log)\
	if (!(expr)){ \
		std::cerr << "[" << mod << "] Error at line " << __LINE__ << " in " << __FILE__ << ": " << (log)<<std::endl; \
		std::abort(); \
	}

#define UTIL_ASSERT(mod, switch, expr, log) \
	if (switch) { \
		UTIL_ALWAYS_ASSERT(mod, expr,log) \
	}

#endif