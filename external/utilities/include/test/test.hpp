#ifndef UTIL_TEST_TEST_HPP
#define UTIL_TEST_TEST_HPP

#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#define UTIL_TEST_HAS_FORK 1
#endif

struct TestResult {
	bool passed = true;
	int checks = 0;
};

struct TestRunner {
	using Fn = std::function<void(TestResult&)>;

	struct Case {
		std::string name;
		Fn fn;
	};

	static std::vector<Case>& suite() {
		static std::vector<Case> s;
		return s;
	}

	static void add(const std::string& name, Fn fn) {
		suite().push_back({name, std::move(fn)});
	}

	static void add(const std::string& name, void (*fn)()) {
		add(name, [fn](TestResult&) { fn(); });
	}

	static void check(bool condition, const std::string& message, const char* file, int line) {
		record_check();
		if(condition)
			return;
		record_failure();
		std::cerr << "  [FAIL] " << message << " at " << file << ":" << line << "\n";
	}

	static void require(bool condition, const std::string& message, const char* file, int line) {
		record_check();
		if(condition)
			return;
		throw std::runtime_error(message + " at " + file + ":" + std::to_string(line));
	}

	static int run_all(bool isolate = true) {
		return run_selected({}, isolate);
	}

	static int run_selected(const std::vector<std::string>& names, bool isolate = true) {
		std::cout.setf(std::ios::unitbuf);
		std::cerr.setf(std::ios::unitbuf);
		int passed = 0;
		int total = 0;
		for(const auto& test_case : suite()) {
			if(!names.empty() && !contains(names, test_case.name))
				continue;
			++total;
			std::cout << "[RUN ] " << test_case.name << '\n' << std::flush;
			const bool ok = isolate ? run_isolated(test_case) : run_direct(test_case);
			if(ok) {
				std::cout << "[PASS] " << test_case.name << '\n';
				++passed;
			}
		}
		for(const auto& name : names) {
			if(!contains_suite(name))
				std::cerr << "[FAIL] " << name << ": unknown test case\n";
		}
		std::cout << "\n" << passed << "/" << total << " tests passed.\n";
		return passed == total && total == static_cast<int>(names.empty() ? suite().size() : names.size()) ? 0 : 1;
	}

private:
	static TestResult*& current_result() {
		static thread_local TestResult* result = nullptr;
		return result;
	}

	static void record_check() {
		if(current_result() != nullptr)
			++current_result()->checks;
	}

	static void record_failure() {
		if(current_result() != nullptr)
			current_result()->passed = false;
	}

	static bool contains(const std::vector<std::string>& names, const std::string& name) {
		for(const auto& candidate : names)
			if(candidate == name)
				return true;
		return false;
	}

	static bool contains_suite(const std::string& name) {
		for(const auto& test_case : suite())
			if(test_case.name == name)
				return true;
		return false;
	}

	static bool run_direct(const Case& test_case) {
		TestResult result;
		current_result() = &result;
		try {
			test_case.fn(result);
		} catch(const std::exception& e) {
			current_result() = nullptr;
			std::cerr << "[FAIL] " << test_case.name << ": " << e.what() << '\n';
			return false;
		} catch(...) {
			current_result() = nullptr;
			std::cerr << "[FAIL] " << test_case.name << ": unknown exception\n";
			return false;
		}
		current_result() = nullptr;
		if(result.passed)
			return true;
		std::cerr << "[FAIL] " << test_case.name << ": check failed\n";
		return false;
	}

	static bool run_isolated(const Case& test_case) {
#ifndef UTIL_TEST_HAS_FORK
		return run_direct(test_case);
#else
		const pid_t pid = fork();
		if(pid == 0) {
			const bool ok = run_direct(test_case);
			::_exit(ok ? 0 : 1);
		}
		if(pid < 0) {
			std::cerr << "[FAIL] " << test_case.name << ": fork failed\n";
			return false;
		}

		int status = 0;
		if(waitpid(pid, &status, 0) < 0) {
			std::cerr << "[FAIL] " << test_case.name << ": waitpid failed\n";
			return false;
		}
		if(WIFEXITED(status) && WEXITSTATUS(status) == 0)
			return true;
		if(WIFSIGNALED(status))
			std::cerr << "[FAIL] " << test_case.name << ": crashed with signal " << WTERMSIG(status) << '\n';
		else
			std::cerr << "[FAIL] " << test_case.name << ": exit code " << WEXITSTATUS(status) << '\n';
		return false;
#endif
	}
};

#define TEST_CAT_IMPL(a, b) a##b
#define TEST_CAT(a, b) TEST_CAT_IMPL(a, b)
#define TEST_UID(p) TEST_CAT(p, __COUNTER__)

#define TEST_CASE(name) TEST_CASE_IMPL(name, TEST_UID(_fn))

#define TEST_CASE_IMPL(name, fn_name)                                  \
	static void fn_name(TestResult&);                                    \
	namespace {                                                          \
		[[maybe_unused]] static const bool TEST_CAT(_reg_, fn_name) = [] { \
			TestRunner::add(name, fn_name);                                  \
			return true;                                                     \
		}();                                                               \
	}                                                                    \
	static void fn_name(TestResult& _test_result)

#define CHECK(expr)                                                    \
	do {                                                                 \
		TestRunner::check((expr), #expr, __FILE__, __LINE__);              \
	} while(0)

#define CHECK_MSG(expr, message)                                       \
	do {                                                                 \
		TestRunner::check((expr), (message), __FILE__, __LINE__);          \
	} while(0)

#define CHECK_EQ(a, b)                                                 \
	do {                                                                 \
		TestRunner::check(((a) == (b)), #a " == " #b, __FILE__, __LINE__); \
	} while(0)

#define CHECK_EQ_MSG(a, b, message)                                    \
	do {                                                                 \
		TestRunner::check(((a) == (b)), (message), __FILE__, __LINE__);    \
	} while(0)

#define REQUIRE(expr)                                                  \
	do {                                                                 \
		TestRunner::require((expr), "REQUIRE: " #expr, __FILE__, __LINE__); \
	} while(0)

#define REQUIRE_MSG(expr, message)                                     \
	do {                                                                 \
		TestRunner::require((expr), (message), __FILE__, __LINE__);        \
	} while(0)

#define CHECK_THROWS(expr)                                             \
	do {                                                                 \
		bool _ok = false;                                                 \
		try { expr; } catch(...) { _ok = true; }                          \
		TestRunner::check(_ok, #expr " throws", __FILE__, __LINE__);      \
	} while(0)

#endif
