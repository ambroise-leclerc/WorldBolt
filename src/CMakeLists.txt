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
            compute/Vulkan.cppm
            compute/Sha256.cppm
            compute/Safetensors.cppm
            compute/Backend.cppm
            compute/Bricks.cppm
            compute/Avx2.cppm
            recording/Recording.cppm
            sources/Sources.cppm
            sources/Nifti.cppm
            models/Models.cppm
            models/Learned.cppm
            sinks/Sinks.cppm
            session/Session.cppm)

target_compile_features(worldbolt PUBLIC cxx_std_23)
worldbolt_set_warnings(worldbolt)

# Vulkan (ADR-012): only its headers are needed to build, and the loader is opened at run time, so
# a build with Vulkan support still starts on a machine without Vulkan. Without the headers the
# same functions exist and say that the build has no Vulkan support.
#
#   WORLDBOLT_VULKAN=AUTO  use the headers when they are found (default)
#   WORLDBOLT_VULKAN=ON    require them
#   WORLDBOLT_VULKAN=OFF   build without Vulkan support
set(WORLDBOLT_VULKAN "AUTO" CACHE STRING "Vulkan support of the compute engine: AUTO, ON or OFF")
set_property(CACHE WORLDBOLT_VULKAN PROPERTY STRINGS AUTO ON OFF)
if(NOT WORLDBOLT_VULKAN MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "WORLDBOLT_VULKAN must be AUTO, ON or OFF, not '${WORLDBOLT_VULKAN}'.")
endif()
set(worldbolt_has_vulkan OFF)
if(NOT WORLDBOLT_VULKAN STREQUAL "OFF")
    find_path(WORLDBOLT_VULKAN_INCLUDE_DIR vulkan/vulkan_core.h)
    if(WORLDBOLT_VULKAN_INCLUDE_DIR)
        set(worldbolt_has_vulkan ON)
    elseif(WORLDBOLT_VULKAN STREQUAL "ON")
        message(FATAL_ERROR "WORLDBOLT_VULKAN=ON, but vulkan/vulkan_core.h was not found.")
    endif()
endif()
if(worldbolt_has_vulkan)
    message(STATUS "Vulkan: headers in ${WORLDBOLT_VULKAN_INCLUDE_DIR}, loader opened at run time")
    target_sources(worldbolt PRIVATE compute/VulkanLoader.cpp)
    target_include_directories(worldbolt SYSTEM PRIVATE ${WORLDBOLT_VULKAN_INCLUDE_DIR})
    target_link_libraries(worldbolt PRIVATE ${CMAKE_DL_LIBS})
else()
    message(STATUS "Vulkan: no support in this build")
    target_sources(worldbolt PRIVATE compute/VulkanAbsent.cpp)
endif()

# The AVX2 kernels (ADR-006) are a translation unit of their own, compiled for AVX2 with fused
# multiply-add: GCC 16.1 does not accept the `target` attribute in a module. The rest of the
# library is compiled for the baseline processor, and Avx2Backend::create checks at run time that
# the machine can run them.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_sources(worldbolt PRIVATE compute/Avx2Kernels.cpp)
    set_source_files_properties(compute/Avx2Kernels.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()
