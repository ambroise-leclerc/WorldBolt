# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
#
# Script mode. Checks that the software requirements specification and the tests name the same
# scenarios: every identifier of a speclab::Test under tests/ and every `cli.*` CTest test must be
# cited by the SRS, and every identifier the SRS cites must exist. Run as the test
# `docs.traceability`.
#
#   cmake -DSOURCE_DIR=<repository root> -P tests/CheckTraceability.cmake

if(NOT DEFINED SOURCE_DIR)
    message(FATAL_ERROR "CheckTraceability.cmake: SOURCE_DIR must be set")
endif()

set(srs_path "${SOURCE_DIR}/software_development_file/regulatory/IEC_62304/SRS.md")
file(READ "${srs_path}" srs)
string(REGEX MATCHALL "[A-Z]+-[A-Z]+-[0-9][0-9][0-9]" cited_scenarios "${srs}")
string(REGEX MATCHALL "cli\\.[a-z_]+" cited_cli "${srs}")
set(cited ${cited_scenarios} ${cited_cli})
list(REMOVE_DUPLICATES cited)

set(existing "")
file(GLOB_RECURSE spec_files "${SOURCE_DIR}/tests/*.cpp")
foreach(spec_file IN LISTS spec_files)
    file(READ "${spec_file}" content)
    string(REGEX MATCHALL "speclab::Test(<[A-Za-z_:]+>)?\\(\"[A-Z]+-[A-Z]+-[0-9][0-9][0-9]\"" declarations "${content}")
    foreach(declaration IN LISTS declarations)
        string(REGEX MATCH "[A-Z]+-[A-Z]+-[0-9][0-9][0-9]" identifier "${declaration}")
        if(identifier IN_LIST existing)
            message(SEND_ERROR "Scenario identifier ${identifier} is used twice under tests/")
        endif()
        list(APPEND existing "${identifier}")
    endforeach()
endforeach()
file(READ "${SOURCE_DIR}/tests/CMakeLists.txt" tests_cmake)
string(REGEX MATCHALL "add_test\\(NAME cli\\.[a-z_]+" cli_declarations "${tests_cmake}")
foreach(declaration IN LISTS cli_declarations)
    string(REGEX MATCH "cli\\.[a-z_]+" identifier "${declaration}")
    list(APPEND existing "${identifier}")
endforeach()

list(LENGTH existing existing_count)
if(existing_count EQUAL 0)
    message(FATAL_ERROR "No scenario was found under ${SOURCE_DIR}/tests: the check would pass on nothing")
endif()

set(failed FALSE)
foreach(identifier IN LISTS existing)
    if(NOT identifier IN_LIST cited)
        message(SEND_ERROR "${identifier} exists under tests/ and no requirement of the SRS cites it")
        set(failed TRUE)
    endif()
endforeach()
foreach(identifier IN LISTS cited)
    if(NOT identifier IN_LIST existing)
        message(SEND_ERROR "The SRS cites ${identifier}, which does not exist under tests/")
        set(failed TRUE)
    endif()
endforeach()
if(failed)
    message(FATAL_ERROR "The SRS (${srs_path}) and the tests disagree")
endif()
message(STATUS "Traceability: ${existing_count} scenarios, each cited by the SRS")
