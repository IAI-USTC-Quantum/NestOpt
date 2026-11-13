file(MAKE_DIRECTORY "${WORK}")
include("${CMAKE_CURRENT_LIST_DIR}/decode_history.cmake")
set(parameters "size_0 i 6\nstep_0 i 40\nsize_1 i 12\noptimizer_trial i 5\n")

function(run_example name)
	execute_process(COMMAND "${PROGRAM}" "${WORK}/${name}.option"
		WORKING_DIRECTORY "${WORK}"
		RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 60)
	if(NOT result EQUAL 0)
		message(FATAL_ERROR "${name} failed: ${result}\n${output}\n${error}")
	endif()
	decode_history("${WORK}/${name}")
	foreach(extension IN ITEMS snapshot tree bin option preprocess.tsv)
		if(NOT EXISTS "${WORK}/${name}.${extension}")
			message(FATAL_ERROR "missing ${name}.${extension}")
		endif()
	endforeach()
endfunction()

file(WRITE "${WORK}/fresh.option"
	"mode a new\ntensor_file a ${TENSOR}\noutput_prefix a ${WORK}/fresh\nstep_1 i 2\n${parameters}")
run_example(fresh)
file(STRINGS "${WORK}/fresh.option" defaults REGEX "^preprocess[ \t]+a[ \t]+aggressive$")
if(NOT defaults)
	message(FATAL_ERROR "two-level preprocessing should be enabled by default")
endif()
file(STRINGS "${WORK}/fresh.csv" rows)
list(LENGTH rows row_count)
list(GET rows 0 header)
list(GET rows 2 first_update)
if(NOT row_count EQUAL 4 OR NOT header MATCHES ",window," OR NOT first_update MATCHES "^1,")
	message(FATAL_ERROR "step_1=2 must emit exactly two candidate attempts, not two windows")
endif()
list(GET rows -1 last)
if(NOT last MATCHES "^2,")
	message(FATAL_ERROR "fresh run did not reach step 2")
endif()

# Resume does not need the original TN. Zero steps must preserve topology and slices.
file(WRITE "${WORK}/copy.option"
	"mode a resume\nsnapshot_input a ${WORK}/fresh.snapshot\ntensor_file a missing.txt\noutput_prefix a ${WORK}/copy\nstep_1 i 0\n${parameters}")
run_example(copy)
file(READ "${WORK}/fresh.tree" before)
file(READ "${WORK}/copy.tree" after)
if(NOT before STREQUAL after)
	message(FATAL_ERROR "loading changed the tree tree")
endif()
execute_process(COMMAND "${CHECKER}" --check-resume "${WORK}/fresh.csv" "${WORK}/copy.csv"
	RESULT_VARIABLE result ERROR_VARIABLE error)
if(NOT result EQUAL 0)
	message(FATAL_ERROR "${error}")
endif()

file(WRITE "${WORK}/continued.option"
	"mode a resume\nsnapshot_input a ${WORK}/fresh.snapshot\noutput_prefix a ${WORK}/continued\nseed i 9\nstep_1 i 2\n${parameters}")
run_example(continued)
file(STRINGS "${WORK}/continued.csv" rows)
list(GET rows -1 last)
if(NOT last MATCHES "^2,")
	message(FATAL_ERROR "continued run did not reach step 2")
endif()

file(WRITE "${WORK}/timed.option"
	"mode a resume\nsnapshot_input a ${WORK}/fresh.snapshot\noutput_prefix a ${WORK}/timed\nstep_1 i 100000\ntime_limit_s d 1e-12\n${parameters}")
run_example(timed)
file(STRINGS "${WORK}/timed.csv" rows)
list(LENGTH rows count)
list(GET rows -1 last)
if(NOT count EQUAL 2 OR NOT last MATCHES "^0,")
	message(FATAL_ERROR "expired budget did not stop before the first outer step")
endif()
file(READ "${WORK}/timed.tree" after)
if(NOT before STREQUAL after)
	message(FATAL_ERROR "expired budget changed the tree without an update")
endif()

file(WRITE "${WORK}/from_tree.option"
	"mode a load\ntensor_file a ${TENSOR}\ntree_input a ${WORK}/fresh.tree\noutput_prefix a ${WORK}/from_tree\nstep_1 i 0\n${parameters}")
run_example(from_tree)
file(READ "${WORK}/from_tree.tree" after)
if(NOT before STREQUAL after)
	message(FATAL_ERROR "tree load changed the contraction order")
endif()

# A pair-only file is valid without a trailing slice count.
string(REGEX REPLACE "0\n$" "" pairs_only "${before}")
file(WRITE "${WORK}/pairs_only.tree" "${pairs_only}")
file(WRITE "${WORK}/from_pairs.option"
	"mode a load\ntensor_file a ${TENSOR}\ntree_input a ${WORK}/pairs_only.tree\noutput_prefix a ${WORK}/from_pairs\nstep_1 i 2\n${parameters}")
run_example(from_pairs)
file(STRINGS "${WORK}/from_pairs.csv" rows)
list(GET rows -1 last)
if(NOT last MATCHES "^2,")
	message(FATAL_ERROR "tree continuation did not reach step 2")
endif()

foreach(builder IN ITEMS random rcc)
	file(WRITE "${WORK}/${builder}_trials.option"
		"mode a new\ntensor_file a ${TENSOR}\noutput_prefix a ${WORK}/${builder}_trials\nstep_1 i 2\n${parameters}builder a ${builder}\nbuild_trials i 3\nmax_cluster_size i 4\ncluster_beta d 3\nseed_beta d 0\nsingleton_merge_beta d 100\npreprocess a aggressive\n")
	run_example(${builder}_trials)
	file(STRINGS "${WORK}/${builder}_trials.csv" rows)
	list(GET rows -1 last)
	if(NOT last MATCHES "^2,")
		message(FATAL_ERROR "${builder} build-trial run did not reach step 2")
	endif()
endforeach()

file(WRITE "${WORK}/invalid.option" "mode a invalid\n")
execute_process(COMMAND "${PROGRAM}" "${WORK}/invalid.option"
	WORKING_DIRECTORY "${WORK}" RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE error)
if(NOT result EQUAL 1 OR NOT error MATCHES "mode must be new, load or resume")
	message(FATAL_ERROR "invalid mode was not rejected")
endif()

foreach(bad IN ITEMS "step_0 i nope" "step_0 d 5" "size_0 i -1" "size_0 i 31" "size_1 i 2" "step_1 i -1"
	"optimizer_trial i 0" "accept_randomness d -0.1" "log_interval_s d -0.1"
	"log_interval_steps i 0" "log_interval_steps i -1" "log_interval_steps d 2"
	"save_interval_steps i 0" "save_interval_steps i -1" "save_interval_steps d 2"
	"randomness d -0.1" "time_limit_s d -1" "seed i -1" "unknown i 1" "seed i 4oops" "seed q 4" "seed i" "seed i 4 5"
	"builder a invalid" "build_trials i 0" "build_trials d 2" "max_cluster_size i 0"
	"cluster_beta d -1" "seed_beta d -1" "singleton_merge_beta d -1"
	"preprocess a invalid" "preprocess l 1")
	file(WRITE "${WORK}/invalid.option" "${bad}\n")
	execute_process(COMMAND "${PROGRAM}" "${WORK}/invalid.option"
		WORKING_DIRECTORY "${WORK}" RESULT_VARIABLE result OUTPUT_QUIET ERROR_QUIET)
	if(NOT result EQUAL 1)
		message(FATAL_ERROR "invalid option was not rejected: ${bad}")
	endif()
endforeach()

include("${CMAKE_CURRENT_LIST_DIR}/check_search_recording.cmake")
check_search_recording("size_0 i 6\nstep_0 i 40\nsize_1 i 12\nstep_1 i 7\noptimizer_trial i 3\naccept_randomness d 0.5\n")
