# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
#
# The workshop library: one target of named modules. The order below is the dependency order
# (ADR-005): a module imports only modules listed above it. The compute engine's modules
# (ADR-006, ADR-012) import worldbolt.core only and are imported by nothing in the library yet.

add_library(worldbolt STATIC)
add_library(WorldBolt::WorldBolt ALIAS worldbolt)

target_sources(worldbolt
    PUBLIC
        FILE_SET CXX_MODULES
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES
            core/Core.cppm
            compute/Inventory.cppm
            compute/Links.cppm
            compute/Host.cppm
            compute/Tensor.cppm
            recording/Recording.cppm
            sources/Sources.cppm
            models/Models.cppm
            sinks/Sinks.cppm
            session/Session.cppm)

target_compile_features(worldbolt PUBLIC cxx_std_23)
worldbolt_set_warnings(worldbolt)
