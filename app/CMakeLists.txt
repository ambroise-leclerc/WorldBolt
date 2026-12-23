# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc

# What the application does without its interface is a library of its own, so that the tests can
# parse a command line and drive a workbench without starting the application.
add_library(worldbolt_app_support STATIC)
target_sources(worldbolt_app_support
    PUBLIC
        FILE_SET CXX_MODULES
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES
            Options.cppm
            Engine.cppm
            Probe.cppm
            Workbench.cppm)
target_link_libraries(worldbolt_app_support PUBLIC WorldBolt::WorldBolt)
worldbolt_set_warnings(worldbolt_app_support)

add_executable(worldbolt_app Main.cpp)
set_target_properties(worldbolt_app PROPERTIES OUTPUT_NAME worldbolt)
target_link_libraries(worldbolt_app PRIVATE WorldBolt::WorldBolt worldbolt_app_support)
worldbolt_set_warnings(worldbolt_app)

if(WORLDBOLT_BUILD_UI)
    # WebFront (ADR-004), pinned to the commit of v1.6.0 for the reason given in tests/CMakeLists.txt.
    CPMAddPackage(
        NAME WebFront
        GIT_REPOSITORY https://github.com/BareNative/WebFront.git
        GIT_TAG 72307edb105d738b7b140540cc377a91ad8122a4 # v1.6.0
        OPTIONS "WEBFRONT_BUILD_EXAMPLES OFF" "WEBFRONT_AUTODETECT_NATIVE OFF" "WEBFRONT_INSTALL OFF"
        EXCLUDE_FROM_ALL YES
        SYSTEM YES)

    set(worldbolt_page_header "${CMAKE_CURRENT_BINARY_DIR}/generated/WorkshopPage.hpp")
    add_custom_command(
        OUTPUT ${worldbolt_page_header}
        COMMAND ${CMAKE_COMMAND}
            -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/ui/workshop.js
            -DOUTPUT=${worldbolt_page_header}
            -DNAMESPACE=worldbolt::app
            -DNAME=workshopPage
            -P ${PROJECT_SOURCE_DIR}/cmake/EmbedText.cmake
        DEPENDS ui/workshop.js ${PROJECT_SOURCE_DIR}/cmake/EmbedText.cmake
        COMMENT "Embedding the page of the workshop"
        VERBATIM)

    # The file that includes WebFront is a target of its own, compiled without C++ modules: with
    # module support on, GCC 16.1 fails with an internal compiler error on stdexec, which WebFront
    # depends on. The rest of the application reaches it through the plain types of
    # InterfaceBridge.hpp. It is not built with this project's warnings as errors either: what it
    # compiles is mostly WebFront's templates.
    add_library(worldbolt_interface_server STATIC InterfaceServer.cpp ${worldbolt_page_header})
    set_target_properties(worldbolt_interface_server PROPERTIES
        CXX_SCAN_FOR_MODULES OFF
        CXX_MODULE_STD OFF)
    target_include_directories(worldbolt_interface_server PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_link_libraries(worldbolt_interface_server PRIVATE WebFront::WebFront)
    # -Wno-stringop-overflow: GCC 16 reports one inside stdexec at -O2 and above, which WebFront
    # itself keeps from being an error (its cmake/CompilerWarnings.cmake).
    target_compile_options(worldbolt_interface_server PRIVATE -Wall -Wextra -Wno-stringop-overflow)

    target_sources(worldbolt_app PRIVATE Interface.cpp)
    target_compile_definitions(worldbolt_app PRIVATE WORLDBOLT_HAS_UI=1)
    target_link_libraries(worldbolt_app PRIVATE worldbolt_interface_server)
endif()
