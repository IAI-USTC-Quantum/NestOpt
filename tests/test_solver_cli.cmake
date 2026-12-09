file(MAKE_DIRECTORY "${WORK}")
execute_process(COMMAND "${PROGRAM}" --help RESULT_VARIABLE rc OUTPUT_VARIABLE help)
if(NOT rc EQUAL 0 OR NOT help MATCHES "Usage: nestopt NETWORK SECONDS")
	message(FATAL_ERROR "Cannot get solver usage: ${help}")
endif()

# (2x3)(3x4)(4x5): contracting the first two matrices first costs 24 + 40.
execute_process(COMMAND "${PROGRAM}" "${NETWORK}" 1 RESULT_VARIABLE rc
	OUTPUT_VARIABLE tree ERROR_VARIABLE summary)
if(NOT rc EQUAL 0 OR NOT tree MATCHES "^2\n(0 1\n(0 2|2 0)|1 0\n(1 2|2 1))\n0\n$"
		OR NOT summary MATCHES "final_log10_F=1[.]8061799[78]")
	message(FATAL_ERROR "Unexpected matrix-chain result: ${tree}\n${summary}")
endif()

execute_process(COMMAND "${PROGRAM}" "${NETWORK}" 1 1 "${WORK}/chain.tree"
	RESULT_VARIABLE rc OUTPUT_VARIABLE output ERROR_VARIABLE summary)
if(NOT rc EQUAL 0 OR NOT output STREQUAL "")
	message(FATAL_ERROR "Writing to a tree file failed: ${output}\n${summary}")
endif()
file(READ "${WORK}/chain.tree" saved)
if(NOT saved STREQUAL tree)
	message(FATAL_ERROR "The named tree file differs from the tree on stdout")
endif()

execute_process(COMMAND "${PROGRAM}" "${NETWORK}" 0.5 RESULT_VARIABLE rc
	OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(rc EQUAL 0 OR NOT output STREQUAL "" OR NOT error MATCHES "at least 1 second")
	message(FATAL_ERROR "Expected a budget error, got: ${output}\n${error}")
endif()

execute_process(COMMAND "${PROGRAM}" "${NETWORK}" not-a-number RESULT_VARIABLE rc
	OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(rc EQUAL 0 OR NOT output STREQUAL "" OR NOT error MATCHES "invalid budget in seconds")
	message(FATAL_ERROR "Expected a numeric budget error, got: ${output}\n${error}")
endif()
