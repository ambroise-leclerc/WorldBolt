# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
cmake_minimum_required(VERSION 4.0.0)

# CMake still gates `import std` behind an experimental UUID that changes between series. Only the
# series a build has passed on are accepted (ADR-002); a newer one fails here with a clear message
# instead of failing later with an unknown gate value.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.4")
    message(FATAL_ERROR
        "CMake ${CMAKE_VERSION} has not been qualified for WorldBolt's `import std` support; "
        "use a 4.0-4.3 release (see docs/adr/ADR-002-cpp23-modules-and-toolchain.md).")
endif()
if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.3")
    set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "451f2fe2-a8a2-47c3-bc32-94786d8fc91b")
else()
    set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "d0edc3af-4c50-42ea-a356-e2862fe7a444")
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_MODULE_STD ON)

project(WorldBolt
    VERSION 0.1.0
    DESCRIPTION "A workshop for experimenting with world models, starting with medical imaging"
    HOMEPAGE_URL "https://github.com/ambroise-leclerc/WorldBolt"
    LANGUAGES CXX)

get_filename_component(worldbolt_source_dir "${CMAKE_SOURCE_DIR}" REALPATH)
get_filename_component(worldbolt_binary_dir "${CMAKE_BINARY_DIR}" REALPATH)
if(worldbolt_source_dir STREQUAL worldbolt_binary_dir)
    message(FATAL_ERROR "In-source builds are not supported: configure with -B <build directory>.")
endif()

if(NOT CMAKE_GENERATOR MATCHES "Ninja")
    message(FATAL_ERROR "WorldBolt uses C++ modules and needs a Ninja generator (-G Ninja).")
endif()

# Toolchains a build has passed on (ADR-002). Others are refused: an untested compiler is a build
# whose result nobody has looked at.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "16.0")
        message(FATAL_ERROR "GCC 16 or later is required. Found ${CMAKE_CXX_COMPILER_VERSION}.")
    endif()
else()
    message(FATAL_ERROR
        "Unsupported compiler ${CMAKE_CXX_COMPILER_ID}: WorldBolt is built with GCC 16 for now "
        "(docs/adr/ADR-002-cpp23-modules-and-toolchain.md).")
endif()

option(WORLDBOLT_BUILD_TESTS "Build the test suites" ${PROJECT_IS_TOP_LEVEL})
option(WORLDBOLT_BUILD_APP "Build the workshop application" ON)
option(WORLDBOLT_BUILD_UI "Build the WebFront interface of the workshop application" ON)
option(WORLDBOLT_ARM_MOVES "Build worldbolt-arm, the program that MOVES a real arm (ADR-025, ADR-026)" OFF)
option(WORLDBOLT_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(cmake/CompilerCache.cmake)
include(cmake/CompilerWarnings.cmake)
include(cmake/CPM.cmake)

add_subdirectory(src)

if(WORLDBOLT_BUILD_APP)
    add_subdirectory(app)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND (WORLDBOLT_ARM_MOVES OR WORLDBOLT_BUILD_TESTS))
    add_subdirectory(mover)
endif()

# The screen of the real arm among the applications of whoever asks for it, by building this target; nothing else installs it.
# Here and not in app/: it names what app/ and mover/ make.
if(TARGET worldbolt_native_window AND TARGET worldbolt_arm)
    add_custom_target(worldbolt_menu
        COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:worldbolt_app> -DMOVER=$<TARGET_FILE:worldbolt_arm> -DFROM=${PROJECT_SOURCE_DIR}/packaging -P ${PROJECT_SOURCE_DIR}/cmake/InstallMenu.cmake
        DEPENDS worldbolt_app worldbolt_arm
        COMMENT "Adding the screen of the real arm to your applications"
        VERBATIM)
endif()

if(WORLDBOLT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
