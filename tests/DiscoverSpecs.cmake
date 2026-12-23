# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
#
# Run after a spec executable is linked. Asks it for its scenarios (`--list-tests` prints one
# `name<TAB>labels` line each) and writes a CTest include file with one test per scenario, so a
# failure names the scenario and not only the executable.

foreach(required SPEC_EXECUTABLE SPEC_NAME SPEC_OUTPUT)
    if(NOT DEFINED ${required})
        message(FATAL_ERROR "DiscoverSpecs.cmake: ${required} must be set")
    endif()
endforeach()

execute_process(
    COMMAND "${SPEC_EXECUTABLE}" --list-tests
    OUTPUT_VARIABLE listing
    RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "${SPEC_NAME} --list-tests failed with status ${status}")
endif()

string(REPLACE ";" "\\;" listing "${listing}")
string(REPLACE "\n" ";" lines "${listing}")
set(content "")
set(count 0)
foreach(line IN LISTS lines)
    if(line STREQUAL "")
        continue()
    endif()
    string(FIND "${line}" "\t" tab)
    if(tab LESS 0)
        set(scenario "${line}")
        set(labels "")
    else()
        string(SUBSTRING "${line}" 0 ${tab} scenario)
        math(EXPR after "${tab} + 1")
        string(SUBSTRING "${line}" ${after} -1 labels)
    endif()
    string(REPLACE "," ";" labels "${labels}")
    string(APPEND content
        "add_test([==[${SPEC_NAME}.${scenario}]==] [==[${SPEC_EXECUTABLE}]==] [==[--run=${scenario}]==])\n")
    string(APPEND content
        "set_tests_properties([==[${SPEC_NAME}.${scenario}]==] PROPERTIES LABELS [==[${labels}]==])\n")
    math(EXPR count "${count} + 1")
endforeach()

if(count EQUAL 0)
    message(FATAL_ERROR "${SPEC_NAME} registered no scenario: an empty suite would pass silently")
endif()
file(WRITE "${SPEC_OUTPUT}" "${content}")
