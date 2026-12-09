cmake_minimum_required(VERSION 3.22)
project(nestopt VERSION 1.1 LANGUAGES CXX)

set(NESTOPT_UTILITIES_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/utilities"
	CACHE PATH "Path to utilities (defaults to the bundled copy)")
set(NESTOPT_NET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/net"
	CACHE PATH "Path to net (defaults to the bundled copy)")
set(NESTOPT_COST_DOMAIN "LINEAR" CACHE STRING "Cost domain: LINEAR or LOG")
set_property(CACHE NESTOPT_COST_DOMAIN PROPERTY STRINGS LINEAR LOG)
option(NESTOPT_BUILD_CLI "Build the nestopt, nestopt-slice, and nestopt-plan commands" ${PROJECT_IS_TOP_LEVEL})
option(NESTOPT_BUILD_TESTS "Build library regression tests" ON)
option(NESTOPT_BUILD_EXAMPLES "Build the optimization examples" ON)
option(NESTOPT_ENABLE_NATIVE_FAST_MATH "Use -Ofast -march=native" ON)
option(NESTOPT_ENABLE_FRAME_POINTER "Keep frame pointers for profiling" ON)
option(NESTOPT_ENABLE_DEBUG_CHECKS "Keep structural checks in optimized builds" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()
if(NOT EXISTS "${NESTOPT_UTILITIES_DIR}/include/tree/raw_tree.hpp")
	message(FATAL_ERROR "Set NESTOPT_UTILITIES_DIR to the utilities project")
endif()
if(NOT EXISTS "${NESTOPT_NET_DIR}/include/net/network.hpp")
	message(FATAL_ERROR "Set NESTOPT_NET_DIR to the net project")
endif()

add_library(nestopt_core INTERFACE)
add_library(nestopt::core ALIAS nestopt_core)
target_compile_features(nestopt_core INTERFACE cxx_std_23)
target_include_directories(nestopt_core INTERFACE
	"${CMAKE_CURRENT_SOURCE_DIR}/include"
	"${NESTOPT_UTILITIES_DIR}/include"
	"${NESTOPT_NET_DIR}/include"
)
string(TOUPPER "${NESTOPT_COST_DOMAIN}" cost_domain)
if(cost_domain STREQUAL "LINEAR")
	target_compile_definitions(nestopt_core INTERFACE TN_LINEAR_COST_DOMAIN=1)
elseif(NOT cost_domain STREQUAL "LOG")
	message(FATAL_ERROR "NESTOPT_COST_DOMAIN must be LINEAR or LOG")
endif()
if(NESTOPT_ENABLE_NATIVE_FAST_MATH)
	target_compile_options(nestopt_core INTERFACE
		$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Ofast>
		$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-march=native>
	)
endif()
if(NESTOPT_ENABLE_FRAME_POINTER)
	target_compile_options(nestopt_core INTERFACE
		$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fno-omit-frame-pointer>
	)
endif()
if(NESTOPT_ENABLE_DEBUG_CHECKS)
	target_compile_options(nestopt_core INTERFACE
		$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-UNDEBUG>
	)
endif()

if(NESTOPT_BUILD_CLI OR NESTOPT_BUILD_EXAMPLES)
	# The public CLI and the legacy solver.out use the same compiled solver.
	add_library(nestopt_solver_main OBJECT source/run_solver.cpp)
	target_link_libraries(nestopt_solver_main PRIVATE nestopt::core)
endif()
if(NESTOPT_BUILD_CLI)
	add_executable(nestopt $<TARGET_OBJECTS:nestopt_solver_main>)
	add_executable(nestopt-slice source/run_slice.cpp)
	target_link_libraries(nestopt-slice PRIVATE nestopt::core)
	add_executable(nestopt-plan source/run_plan.cpp)
	target_link_libraries(nestopt-plan PRIVATE nestopt::core)
	include(GNUInstallDirs)
	install(TARGETS nestopt nestopt-slice nestopt-plan RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(NESTOPT_BUILD_EXAMPLES)
	add_executable(nestopt_transfer source/run_transfer.cpp)
	target_link_libraries(nestopt_transfer PRIVATE nestopt::core)
	set_target_properties(nestopt_transfer PROPERTIES OUTPUT_NAME transfer.out)
	add_executable(nestopt_squeeze source/run_squeeze.cpp)
	target_link_libraries(nestopt_squeeze PRIVATE nestopt::core)
	set_target_properties(nestopt_squeeze PROPERTIES OUTPUT_NAME squeeze.out)
	add_executable(nestopt_solver $<TARGET_OBJECTS:nestopt_solver_main>)
	set_target_properties(nestopt_solver PROPERTIES OUTPUT_NAME solver.out)
	add_executable(nestopt_search_history tools/search_history.cpp)
	target_compile_features(nestopt_search_history PRIVATE cxx_std_23)
	set_target_properties(nestopt_search_history PROPERTIES OUTPUT_NAME search_history.out)
	add_executable(nestopt_one_level source/run_one_level.cpp)
	target_link_libraries(nestopt_one_level PRIVATE nestopt::core)
	set_target_properties(nestopt_one_level PROPERTIES OUTPUT_NAME one_level.out)
	add_executable(nestopt_two_level source/run_two_level.cpp)
	target_link_libraries(nestopt_two_level PRIVATE nestopt::core)
	set_target_properties(nestopt_two_level PROPERTIES OUTPUT_NAME two_level.out)
	add_executable(nestopt_simulated_annealing source/run_simulated_annealing.cpp)
	target_link_libraries(nestopt_simulated_annealing PRIVATE nestopt::core)
	set_target_properties(nestopt_simulated_annealing PROPERTIES OUTPUT_NAME simulated_annealing.out)
	add_executable(nestopt_slice_annealing source/run_slice_annealing.cpp)
	target_link_libraries(nestopt_slice_annealing PRIVATE nestopt::core)
	set_target_properties(nestopt_slice_annealing PROPERTIES OUTPUT_NAME slice_annealing.out)
	add_executable(nestopt_forest source/run_forest.cpp)
	target_link_libraries(nestopt_forest PRIVATE nestopt::core)
	set_target_properties(nestopt_forest PROPERTIES OUTPUT_NAME forest.out)
	add_executable(nestopt_cotengra source/run_cotengra.cpp)
	target_link_libraries(nestopt_cotengra PRIVATE nestopt::core)
	set_target_properties(nestopt_cotengra PROPERTIES OUTPUT_NAME cotengra.out)
endif()

if(NESTOPT_BUILD_TESTS)
	enable_testing()
	if(TARGET nestopt)
		add_test(NAME solver_cli COMMAND ${CMAKE_COMMAND}
			-DPROGRAM=$<TARGET_FILE:nestopt>
			-DNETWORK=${CMAKE_CURRENT_SOURCE_DIR}/examples/matrix_chain.txt
			-DWORK=${CMAKE_CURRENT_BINARY_DIR}/solver_cli
			-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_solver_cli.cmake)
		find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
		if(Python3_Interpreter_FOUND)
			add_test(NAME workflow_cli COMMAND "${Python3_EXECUTABLE}"
				"${CMAKE_CURRENT_SOURCE_DIR}/tests/test_workflow_cli.py"
				$<TARGET_FILE:nestopt-slice> $<TARGET_FILE:nestopt-plan>)
		endif()
	endif()
	if(UNIX
		AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/sync_dependencies.sh"
		AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sync_dependencies.cmake")
		find_program(NESTOPT_RSYNC_EXECUTABLE rsync)
		if(NESTOPT_RSYNC_EXECUTABLE)
			add_test(NAME sync_dependencies COMMAND ${CMAKE_COMMAND}
				-DSCRIPT=${CMAKE_CURRENT_SOURCE_DIR}/tools/sync_dependencies.sh
				-DWORK=${CMAKE_CURRENT_BINARY_DIR}/test_sync_dependencies
				-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sync_dependencies.cmake)
		endif()
	endif()
	foreach(name IN ITEMS option periodic_timer budget_timer logsum tree_window window_strategies tree_exact tree_ordered tree_slice squeeze transfer greedy_builder simulated_annealing slice_annealing restarts forest nested components cotengra_optimizers solver hyperedge)
		add_executable(test_${name} tests/test_${name}.cpp)
		target_link_libraries(test_${name} PRIVATE nestopt::core)
		set_target_properties(test_${name} PROPERTIES OUTPUT_NAME test_${name}.out)
		add_test(NAME ${name} COMMAND test_${name})
	endforeach()
	target_sources(test_tree_window PRIVATE tests/test_tree_window_peer.cpp)
	add_executable(test_tensor_network tests/test_tensor_network.cpp)
	target_link_libraries(test_tensor_network PRIVATE nestopt::core)
	add_test(NAME tensor_network COMMAND test_tensor_network "${CMAKE_CURRENT_SOURCE_DIR}/tn")
	if(NESTOPT_BUILD_EXAMPLES)
		find_package(Python3 COMPONENTS Interpreter QUIET)
		if(Python3_Interpreter_FOUND)
			add_test(NAME search_history COMMAND "${Python3_EXECUTABLE}"
				"${CMAKE_CURRENT_SOURCE_DIR}/tests/test_search_history.py"
				--build "$<TARGET_FILE_DIR:nestopt_search_history>")
			set_tests_properties(search_history PROPERTIES TIMEOUT 120)
		endif()
		add_test(NAME cotengra_program COMMAND ${CMAKE_COMMAND}
			-DPROGRAM=$<TARGET_FILE:nestopt_cotengra>
			-DCHECKER=$<TARGET_FILE:test_cotengra_optimizers>
			-DTENSOR=${CMAKE_CURRENT_SOURCE_DIR}/tn/peps12_12.txt
			-DWORK=${CMAKE_CURRENT_BINARY_DIR}/cotengra_program
			-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cotengra.cmake)
		set_tests_properties(cotengra_program PROPERTIES TIMEOUT 120)
		add_test(NAME components_programs COMMAND ${CMAKE_COMMAND}
			-DONE=$<TARGET_FILE:nestopt_one_level>
			-DTWO=$<TARGET_FILE:nestopt_two_level>
			-DSA=$<TARGET_FILE:nestopt_simulated_annealing>
			-DFOREST=$<TARGET_FILE:nestopt_forest>
			-DWORK=${CMAKE_CURRENT_BINARY_DIR}/components_programs
			-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_components.cmake)
		set_tests_properties(components_programs PROPERTIES TIMEOUT 120)
		add_test(NAME greedy_programs COMMAND ${CMAKE_COMMAND}
			-DONE=$<TARGET_FILE:nestopt_one_level>
			-DTWO=$<TARGET_FILE:nestopt_two_level>
			-DSA=$<TARGET_FILE:nestopt_simulated_annealing>
			-DFOREST=$<TARGET_FILE:nestopt_forest>
			-DCOTENGRA=$<TARGET_FILE:nestopt_cotengra>
			-DTENSOR=${CMAKE_CURRENT_SOURCE_DIR}/tn/peps12_12.txt
			-DWORK=${CMAKE_CURRENT_BINARY_DIR}/greedy_programs
			-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_greedy_builder.cmake)
		set_tests_properties(greedy_programs PROPERTIES TIMEOUT 120)
		add_test(NAME restarts_programs COMMAND ${CMAKE_COMMAND}
			-DONE=$<TARGET_FILE:nestopt_one_level>
			-DTWO=$<TARGET_FILE:nestopt_two_level>
			-DSA=$<TARGET_FILE:nestopt_simulated_annealing>
			-DFOREST=$<TARGET_FILE:nestopt_forest>
			-DTENSOR=${CMAKE_CURRENT_SOURCE_DIR}/tn/peps12_12.txt
			-DWORK=${CMAKE_CURRENT_BINARY_DIR}/restarts_programs
			-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_restarts.cmake)
		set_tests_properties(restarts_programs PROPERTIES TIMEOUT 120)
		foreach(dataset IN ITEMS peps12_12 zuchongzhi83_12)
			add_test(NAME one_level_${dataset} COMMAND ${CMAKE_COMMAND}
				-DPROGRAM=$<TARGET_FILE:nestopt_one_level>
				-DCHECKER=$<TARGET_FILE:test_tensor_network>
				-DTENSOR=${CMAKE_CURRENT_SOURCE_DIR}/tn/${dataset}.txt
				-DWORK=${CMAKE_CURRENT_BINARY_DIR}/one_level_${dataset}
				-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_one_level.cmake)
			set_tests_properties(one_level_${dataset} PROPERTIES TIMEOUT 120)
			add_test(NAME simulated_annealing_${dataset} COMMAND ${CMAKE_COMMAND}
				-DPROGRAM=$<TARGET_FILE:nestopt_simulated_annealing>
				-DTENSOR=${CMAKE_CURRENT_SOURCE_DIR}/tn/${dataset}.txt
				-DWORK=${CMAKE_CURRENT_BINARY_DIR}/simulated_annealing_${dataset}
				-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_simulated_annealing.cmake)
			set_tests_properties(simulated_annealing_${dataset} PROPERTIES TIMEOUT 120)
			add_test(NAME forest_${dataset} COMMAND ${CMAKE_COMMAND}
				-DPROGRAM=$<TARGET_FILE:nestopt_forest>
				-DTENSOR=${CMAKE_CURRENT_SOURCE_DIR}/tn/${dataset}.txt
				-DWORK=${CMAKE_CURRENT_BINARY_DIR}/forest_${dataset}
				-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_forest.cmake)
			set_tests_properties(forest_${dataset} PROPERTIES TIMEOUT 120)
		endforeach()
		add_test(NAME two_level_smoke COMMAND ${CMAKE_COMMAND}
			-DPROGRAM=$<TARGET_FILE:nestopt_two_level>
			-DCHECKER=$<TARGET_FILE:test_tensor_network>
			-DTENSOR=${CMAKE_CURRENT_SOURCE_DIR}/tn/peps12_12.txt
			-DWORK=${CMAKE_CURRENT_BINARY_DIR}/two_level_smoke
			-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_two_level.cmake)
		add_test(NAME two_level_zuchongzhi COMMAND ${CMAKE_COMMAND}
			-DPROGRAM=$<TARGET_FILE:nestopt_two_level>
			-DCHECKER=$<TARGET_FILE:test_tensor_network>
			-DTENSOR=${CMAKE_CURRENT_SOURCE_DIR}/tn/zuchongzhi83_12.txt
			-DWORK=${CMAKE_CURRENT_BINARY_DIR}/two_level_zuchongzhi
			-P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_two_level.cmake)
		set_tests_properties(two_level_smoke two_level_zuchongzhi PROPERTIES
			WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
			TIMEOUT 120
		)
	endif()
endif()
