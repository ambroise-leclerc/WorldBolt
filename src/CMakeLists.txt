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
            core/Events.cppm
            core/EventsFile.cppm
            core/Terms.cppm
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
            compute/Watched.cppm
            compute/Measures.cppm
            compute/Bricks.cppm
            compute/Plan.cppm
            compute/SplitPlan.cppm
            compute/Half.cppm
            compute/Avx2.cppm
            compute/VulkanBackend.cppm
            recording/Recording.cppm
            sources/Sources.cppm
            sources/Nifti.cppm
            sources/Inflate.cppm
            sources/MetaImage.cppm
            sources/Dicom.cppm
            sources/Png.cppm
            sources/Simulated.cppm
            sources/Camera.cppm
            card/Card.cppm
            models/Models.cppm
            models/Filter.cppm
            models/Learned.cppm
            models/Transformer.cppm
            models/Vision.cppm
            models/Video.cppm
            training/Training.cppm
            sinks/Sinks.cppm
            robot/Robot.cppm
            arm/Arm.cppm
            session/Session.cppm)

target_compile_features(worldbolt PUBLIC cxx_std_23)
worldbolt_set_warnings(worldbolt)

# A camera is read through the video interface of the Linux kernel, with no library (ADR-024). Elsewhere
# the same function exists and says that the build cannot read one.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(worldbolt PRIVATE sources/CameraLinux.cpp)
else()
    target_sources(worldbolt PRIVATE sources/CameraAbsent.cpp)
endif()

# A real arm is read through a serial port, with no library (ADR-025). What is built here can ask it
# questions and holds no command that moves it.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(worldbolt PRIVATE arm/ArmLinux.cpp)
else()
    target_sources(worldbolt PRIVATE arm/ArmAbsent.cpp)
endif()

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
    set(kernel_precision "${CMAKE_CURRENT_SOURCE_DIR}/compute/shaders/precision.glsl")
    foreach(kernel linear gelu add copy_columns mean_of_rows repeat_row clamp tile fill shape normalise_rows attention_scores softmax_rows
                   attention_sum turn_pairs bias_scores)
        set(kernel_source "${CMAKE_CURRENT_SOURCE_DIR}/compute/shaders/${kernel}.comp")
        set(kernel_words "${worldbolt_kernel_dir}/${kernel}.spv.inc")
        add_custom_command(
            OUTPUT ${kernel_words}
            COMMAND ${WORLDBOLT_GLSLC} -fshader-stage=compute --target-env=vulkan1.1 -Werror -mfmt=num
                    -o ${kernel_words} ${kernel_source}
            DEPENDS ${kernel_source} ${kernel_precision}
            COMMENT "Compiling the kernel ${kernel}"
            VERBATIM)
        list(APPEND worldbolt_kernels ${kernel_words})
        # A kernel that reads or writes tensors is compiled a second time, for tensors of 16-bit floats.
        if(NOT kernel MATCHES "^(fill|shape)$")
            set(half_words "${worldbolt_kernel_dir}/${kernel}_half.spv.inc")
            add_custom_command(
                OUTPUT ${half_words}
                COMMAND ${WORLDBOLT_GLSLC} -fshader-stage=compute --target-env=vulkan1.1 -Werror -mfmt=num -DWORLDBOLT_HALF
                        -o ${half_words} ${kernel_source}
                DEPENDS ${kernel_source} ${kernel_precision}
                COMMENT "Compiling the kernel ${kernel} for 16-bit floats"
                VERBATIM)
            list(APPEND worldbolt_kernels ${half_words})
        endif()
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

# MuJoCo (ADR-007) simulates the arm that holds the probe. It is a released binary, pinned by its
# version and by the SHA-256 digest of its archive, fetched once into the project's cache like the
# other pinned dependencies. Without it the same functions exist and say that the build has no
# MuJoCo.
#
#   WORLDBOLT_MUJOCO=AUTO  use the pinned release, fetched if it is not there yet (default)
#   WORLDBOLT_MUJOCO=ON    require it
#   WORLDBOLT_MUJOCO=OFF   build without the simulated robot
#   WORLDBOLT_MUJOCO_DIR   an unpacked MuJoCo release to use instead of the pinned one
set(WORLDBOLT_MUJOCO "AUTO" CACHE STRING "MuJoCo for the simulated robot: AUTO, ON or OFF")
set_property(CACHE WORLDBOLT_MUJOCO PROPERTY STRINGS AUTO ON OFF)
set(WORLDBOLT_MUJOCO_DIR "" CACHE PATH "An unpacked MuJoCo release: include/mujoco/mujoco.h and lib/libmujoco.so")
if(NOT WORLDBOLT_MUJOCO MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "WORLDBOLT_MUJOCO must be AUTO, ON or OFF, not '${WORLDBOLT_MUJOCO}'.")
endif()
set(worldbolt_mujoco_version "4.2.0")
set(worldbolt_mujoco_sha256 "dcee29be206ff8a6505e976c92276943eefc5b7dc74a5ff3cd2522ef03df3152")
set(worldbolt_mujoco_root "")
set(worldbolt_mujoco_absent "this build was made with MuJoCo switched off")
if(NOT WORLDBOLT_MUJOCO STREQUAL "OFF")
    if(WORLDBOLT_MUJOCO_DIR)
        set(worldbolt_mujoco_root "${WORLDBOLT_MUJOCO_DIR}")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        set(worldbolt_mujoco_cache "${PROJECT_SOURCE_DIR}/.cache/mujoco")
        set(worldbolt_mujoco_archive "${worldbolt_mujoco_cache}/mujoco-${worldbolt_mujoco_version}-linux-x86_64.tar.gz")
        set(worldbolt_mujoco_root "${worldbolt_mujoco_cache}/mujoco-${worldbolt_mujoco_version}")
        if(NOT EXISTS "${worldbolt_mujoco_root}/include/mujoco/mujoco.h")
            message(STATUS "MuJoCo: fetching the pinned release ${worldbolt_mujoco_version}")
            file(DOWNLOAD
                "https://github.com/google-deepmind/mujoco/releases/download/${worldbolt_mujoco_version}/mujoco-${worldbolt_mujoco_version}-linux-x86_64.tar.gz"
                "${worldbolt_mujoco_archive}"
                EXPECTED_HASH SHA256=${worldbolt_mujoco_sha256}
                STATUS worldbolt_mujoco_status)
            list(GET worldbolt_mujoco_status 0 worldbolt_mujoco_code)
            if(worldbolt_mujoco_code EQUAL 0)
                file(ARCHIVE_EXTRACT INPUT "${worldbolt_mujoco_archive}" DESTINATION "${worldbolt_mujoco_cache}")
            else()
                list(GET worldbolt_mujoco_status 1 worldbolt_mujoco_reason)
                file(REMOVE "${worldbolt_mujoco_archive}")
                set(worldbolt_mujoco_root "")
                set(worldbolt_mujoco_absent "this build was made without MuJoCo: its pinned release could not be fetched")
                if(WORLDBOLT_MUJOCO STREQUAL "ON")
                    message(FATAL_ERROR "WORLDBOLT_MUJOCO=ON, but MuJoCo ${worldbolt_mujoco_version} could not be fetched: ${worldbolt_mujoco_reason}")
                endif()
                message(STATUS "MuJoCo: the pinned release could not be fetched (${worldbolt_mujoco_reason})")
            endif()
        endif()
    else()
        set(worldbolt_mujoco_absent "this build was made without MuJoCo: no release is pinned for this platform")
    endif()
    if(worldbolt_mujoco_root)
        find_library(WORLDBOLT_MUJOCO_LIBRARY mujoco PATHS "${worldbolt_mujoco_root}/lib" NO_DEFAULT_PATH)
        if(NOT WORLDBOLT_MUJOCO_LIBRARY OR NOT EXISTS "${worldbolt_mujoco_root}/include/mujoco/mujoco.h")
            set(worldbolt_mujoco_absent "this build was made without MuJoCo: '${worldbolt_mujoco_root}' does not hold a release")
            set(worldbolt_mujoco_root "")
        endif()
    endif()
    if(NOT worldbolt_mujoco_root AND WORLDBOLT_MUJOCO STREQUAL "ON")
        message(FATAL_ERROR "WORLDBOLT_MUJOCO=ON, but ${worldbolt_mujoco_absent}.")
    endif()
endif()
if(worldbolt_mujoco_root)
    message(STATUS "MuJoCo: ${WORLDBOLT_MUJOCO_LIBRARY}")
    add_library(worldbolt_mujoco SHARED IMPORTED GLOBAL)
    set_target_properties(worldbolt_mujoco PROPERTIES IMPORTED_LOCATION "${WORLDBOLT_MUJOCO_LIBRARY}")
    target_include_directories(worldbolt_mujoco SYSTEM INTERFACE "${worldbolt_mujoco_root}/include")
    target_sources(worldbolt PRIVATE robot/RobotMujoco.cpp)
    target_link_libraries(worldbolt PRIVATE worldbolt_mujoco)
else()
    message(STATUS "MuJoCo: absent (${worldbolt_mujoco_absent})")
    target_sources(worldbolt PRIVATE robot/RobotAbsent.cpp)
    set_source_files_properties(robot/RobotAbsent.cpp PROPERTIES
        COMPILE_DEFINITIONS "WORLDBOLT_MUJOCO_ABSENT=\"${worldbolt_mujoco_absent}\"")
endif()
