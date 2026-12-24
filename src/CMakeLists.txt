# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
#
# The workshop library: one target of named modules. The order below is the dependency order
# (ADR-005): a module imports only modules listed above it. The compute engine's modules
# (ADR-006, ADR-012) are below worldbolt.models.learned, the first model assembled from them.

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
            compute/Machine.cppm
            compute/Sha256.cppm
            compute/Lanes.cppm
            compute/Safetensors.cppm
            compute/Backend.cppm
            compute/Bricks.cppm
            compute/Plan.cppm
            compute/Avx2.cppm
            compute/VulkanBackend.cppm
            recording/Recording.cppm
            sources/Sources.cppm
            sources/Nifti.cppm
            sources/Dicom.cppm
            sources/Simulated.cppm
            models/Models.cppm
            models/Learned.cppm
            sinks/Sinks.cppm
            session/Session.cppm)

target_compile_features(worldbolt PUBLIC cxx_std_23)
worldbolt_set_warnings(worldbolt)

# Vulkan (ADR-006, ADR-012): only its headers are needed to build, and the loader is opened at run
# time, so a build with Vulkan support still starts on a machine without Vulkan. Without the
# headers the same functions exist and say that the build has no Vulkan support.
#
# The Vulkan backend also needs its kernels, the shaders under compute/shaders, compiled to SPIR-V
# when the project is built: that takes glslc. With the headers and without glslc, the inventory
# and the probes are built and the backend says why it is absent.
#
#   WORLDBOLT_VULKAN=AUTO  use the headers and glslc when they are found (default)
#   WORLDBOLT_VULKAN=ON    require both
#   WORLDBOLT_VULKAN=OFF   build without Vulkan support
set(WORLDBOLT_VULKAN "AUTO" CACHE STRING "Vulkan support of the compute engine: AUTO, ON or OFF")
set_property(CACHE WORLDBOLT_VULKAN PROPERTY STRINGS AUTO ON OFF)
if(NOT WORLDBOLT_VULKAN MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "WORLDBOLT_VULKAN must be AUTO, ON or OFF, not '${WORLDBOLT_VULKAN}'.")
endif()
set(worldbolt_has_vulkan OFF)
set(worldbolt_has_vulkan_backend OFF)
set(worldbolt_vulkan_backend_absent "this build was made with Vulkan support switched off")
if(NOT WORLDBOLT_VULKAN STREQUAL "OFF")
    find_path(WORLDBOLT_VULKAN_INCLUDE_DIR vulkan/vulkan_core.h)
    find_program(WORLDBOLT_GLSLC glslc DOC "The GLSL to SPIR-V compiler that builds the kernels of the Vulkan backend")
    if(WORLDBOLT_VULKAN_INCLUDE_DIR)
        set(worldbolt_has_vulkan ON)
        if(WORLDBOLT_GLSLC)
            set(worldbolt_has_vulkan_backend ON)
        elseif(WORLDBOLT_VULKAN STREQUAL "ON")
            message(FATAL_ERROR "WORLDBOLT_VULKAN=ON, but glslc was not found.")
        else()
            set(worldbolt_vulkan_backend_absent "this build was made without a shader compiler (glslc)")
        endif()
    elseif(WORLDBOLT_VULKAN STREQUAL "ON")
        message(FATAL_ERROR "WORLDBOLT_VULKAN=ON, but vulkan/vulkan_core.h was not found.")
    else()
        set(worldbolt_vulkan_backend_absent "this build was made without the Vulkan headers")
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
    set_source_files_properties(compute/VulkanAbsent.cpp PROPERTIES
        COMPILE_DEFINITIONS "WORLDBOLT_VULKAN_ABSENT=\"${worldbolt_vulkan_backend_absent}\"")
endif()
if(worldbolt_has_vulkan_backend)
    execute_process(COMMAND ${WORLDBOLT_GLSLC} --version OUTPUT_VARIABLE worldbolt_glslc_version ERROR_QUIET)
    string(REGEX MATCH "^[^\n]*" worldbolt_glslc_version "${worldbolt_glslc_version}")
    message(STATUS "Vulkan backend: kernels compiled by ${WORLDBOLT_GLSLC} (${worldbolt_glslc_version})")
    # Each kernel becomes a list of 32-bit words that VulkanBackendDriver.cpp includes.
    set(worldbolt_kernel_dir "${CMAKE_CURRENT_BINARY_DIR}/kernels")
    file(MAKE_DIRECTORY ${worldbolt_kernel_dir})
    set(worldbolt_kernels)
    foreach(kernel linear gelu add copy_columns mean_of_rows repeat_row clamp)
        set(kernel_source "${CMAKE_CURRENT_SOURCE_DIR}/compute/shaders/${kernel}.comp")
        set(kernel_words "${worldbolt_kernel_dir}/${kernel}.spv.inc")
        add_custom_command(
            OUTPUT ${kernel_words}
            COMMAND ${WORLDBOLT_GLSLC} -fshader-stage=compute --target-env=vulkan1.1 -Werror -mfmt=num
                    -o ${kernel_words} ${kernel_source}
            DEPENDS ${kernel_source}
            COMMENT "Compiling the kernel ${kernel}"
            VERBATIM)
        list(APPEND worldbolt_kernels ${kernel_words})
    endforeach()
    add_custom_target(worldbolt_kernels DEPENDS ${worldbolt_kernels})
    add_dependencies(worldbolt worldbolt_kernels)
    target_sources(worldbolt PRIVATE compute/VulkanBackendDriver.cpp)
    set_source_files_properties(compute/VulkanBackendDriver.cpp PROPERTIES OBJECT_DEPENDS "${worldbolt_kernels}")
    target_include_directories(worldbolt PRIVATE ${worldbolt_kernel_dir})
else()
    message(STATUS "Vulkan backend: absent (${worldbolt_vulkan_backend_absent})")
    target_sources(worldbolt PRIVATE compute/VulkanBackendAbsent.cpp)
    set_source_files_properties(compute/VulkanBackendAbsent.cpp PROPERTIES
        COMPILE_DEFINITIONS "WORLDBOLT_VULKAN_BACKEND_ABSENT=\"${worldbolt_vulkan_backend_absent}\"")
endif()

# The AVX2 kernels (ADR-006) are a translation unit of their own, compiled for AVX2 with fused
# multiply-add: GCC 16.1 does not accept the `target` attribute in a module. The rest of the
# library is compiled for the baseline processor, and Avx2Backend::create checks at run time that
# the machine can run them.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_sources(worldbolt PRIVATE compute/Avx2Kernels.cpp)
    set_source_files_properties(compute/Avx2Kernels.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()
