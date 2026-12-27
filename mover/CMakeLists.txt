# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc

# What moves a real arm (ADR-026): apart from the library, of which it uses nothing, and in a class of
# its own. Its code is built for its scenarios, which only meet an imitated arm; the program that can
# reach a real one is built only when it is asked for.
add_library(worldbolt_mover STATIC)
target_sources(worldbolt_mover
    PUBLIC
        FILE_SET CXX_MODULES
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES Mover.cppm
    PRIVATE MoverLinux.cpp)
target_compile_features(worldbolt_mover PUBLIC cxx_std_23)
worldbolt_set_warnings(worldbolt_mover)

if(WORLDBOLT_ARM_MOVES)
    add_executable(worldbolt_arm MoverMain.cpp)
    set_target_properties(worldbolt_arm PROPERTIES OUTPUT_NAME worldbolt-arm)
    target_link_libraries(worldbolt_arm PRIVATE worldbolt_mover)
    worldbolt_set_warnings(worldbolt_arm)
endif()
