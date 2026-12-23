# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
#
# cppmcache (https://github.com/ambroise-leclerc/cppmcache) as the compiler launcher: it is the
# compiler cache that restores named-module interface units with their BMI (ADR-003).
#
#   WORLDBOLT_COMPILER_CACHE=AUTO  use cppmcache when it is found (default)
#   WORLDBOLT_COMPILER_CACHE=ON    require it: fail when it is not found
#   WORLDBOLT_COMPILER_CACHE=OFF   never use it
#
# WORLDBOLT_CPPMCACHE names the binary when it is not on PATH. A launcher given on the command line
# (-DCMAKE_CXX_COMPILER_LAUNCHER=...) is left as it is.

set(WORLDBOLT_COMPILER_CACHE "AUTO" CACHE STRING "Use cppmcache as the compiler launcher: AUTO, ON or OFF")
set_property(CACHE WORLDBOLT_COMPILER_CACHE PROPERTY STRINGS AUTO ON OFF)
set(WORLDBOLT_CPPMCACHE "" CACHE FILEPATH "Path to the cppmcache binary, when it is not on PATH")

if(NOT WORLDBOLT_COMPILER_CACHE MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "WORLDBOLT_COMPILER_CACHE must be AUTO, ON or OFF, not '${WORLDBOLT_COMPILER_CACHE}'.")
endif()

if(WORLDBOLT_COMPILER_CACHE STREQUAL "OFF")
    message(STATUS "Compiler cache: disabled")
    return()
endif()

if(CMAKE_CXX_COMPILER_LAUNCHER)
    message(STATUS "Compiler cache: launcher given by the caller (${CMAKE_CXX_COMPILER_LAUNCHER})")
    return()
endif()

if(WORLDBOLT_CPPMCACHE)
    set(worldbolt_cppmcache "${WORLDBOLT_CPPMCACHE}")
    if(NOT EXISTS "${worldbolt_cppmcache}")
        message(FATAL_ERROR "WORLDBOLT_CPPMCACHE='${WORLDBOLT_CPPMCACHE}' does not exist.")
    endif()
else()
    find_program(worldbolt_cppmcache cppmcache)
endif()

if(NOT worldbolt_cppmcache)
    if(WORLDBOLT_COMPILER_CACHE STREQUAL "ON")
        message(FATAL_ERROR
            "WORLDBOLT_COMPILER_CACHE=ON, but cppmcache was not found. Put it on PATH or set "
            "WORLDBOLT_CPPMCACHE (https://github.com/ambroise-leclerc/cppmcache/releases).")
    endif()
    message(STATUS "Compiler cache: cppmcache not found, building without a cache")
    return()
endif()

execute_process(
    COMMAND "${worldbolt_cppmcache}" --version
    OUTPUT_VARIABLE worldbolt_cppmcache_banner
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE worldbolt_cppmcache_status
    ERROR_QUIET)
if(NOT worldbolt_cppmcache_status EQUAL 0
   OR NOT worldbolt_cppmcache_banner MATCHES "cppmcache version ([0-9]+(\\.[0-9]+)+)")
    message(FATAL_ERROR "'${worldbolt_cppmcache} --version' did not report a cppmcache version.")
endif()
set(worldbolt_cppmcache_version "${CMAKE_MATCH_1}")
if(worldbolt_cppmcache_version VERSION_LESS "0.8.0")
    message(FATAL_ERROR
        "cppmcache ${worldbolt_cppmcache_version} is older than 0.8.0, the version this project "
        "was qualified with (ADR-003).")
endif()

set(CMAKE_CXX_COMPILER_LAUNCHER "${worldbolt_cppmcache}" CACHE FILEPATH "Compiler launcher" FORCE)
message(STATUS "Compiler cache: cppmcache ${worldbolt_cppmcache_version} (${worldbolt_cppmcache})")
