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
            Experiment.cppm
            Engine.cppm
            Probe.cppm
            Arm.cppm
            Card.cppm
            Encoder.cppm
            VideoAhead.cppm
            EventsRead.cppm
            Compared.cppm
            Run.cppm
            Shown.cppm
            Devices.cppm
            Armed.cppm
            CardWatch.cppm
            ArmDevices.cppm
            RealArm.cppm
            LatentView.cppm
            ModelView.cppm
            Conductor.cppm
            Explained.cppm
            GuidedPath.cppm
            EventsView.cppm
            ExperimentView.cppm
            GraphView.cppm
            GraphText.cppm
            Places.cppm
            MachineView.cppm
            LinksView.cppm
            Workbench.cppm
            Loop.cppm
            Latents.cppm
            VideoPhase.cppm
            EncoderPhase.cppm
            VideoView.cppm
            ErrorPlaces.cppm
            Train.cppm
            TrainingWatch.cppm
            Dataset.cppm)
# The window starts the program that moves a real arm, and only when it is named: it is a program of its own (ADR-026).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(worldbolt_app_support PRIVATE ArmedLinux.cpp)
else()
    target_sources(worldbolt_app_support PRIVATE ArmedAbsent.cpp)
endif()
target_link_libraries(worldbolt_app_support PUBLIC WorldBolt::WorldBolt)
worldbolt_set_warnings(worldbolt_app_support)

add_executable(worldbolt_app Main.cpp)
set_target_properties(worldbolt_app PROPERTIES OUTPUT_NAME worldbolt)
target_link_libraries(worldbolt_app PRIVATE WorldBolt::WorldBolt worldbolt_app_support)
worldbolt_set_warnings(worldbolt_app)

# The import of a published set (ADR-020): it needs neither the interface nor a card, and fetches nothing.
add_executable(worldbolt_data DataMain.cpp)
set_target_properties(worldbolt_data PROPERTIES OUTPUT_NAME worldbolt-data)
target_link_libraries(worldbolt_data PRIVATE WorldBolt::WorldBolt worldbolt_app_support)
worldbolt_set_warnings(worldbolt_data)

# The workshop's own trainer (ADR-018): it needs neither the interface nor a card.
add_executable(worldbolt_train TrainMain.cpp)
set_target_properties(worldbolt_train PROPERTIES OUTPUT_NAME worldbolt-train)
target_link_libraries(worldbolt_train PRIVATE WorldBolt::WorldBolt worldbolt_app_support)
worldbolt_set_warnings(worldbolt_train)

if(WORLDBOLT_BUILD_UI)
    # WebFront (ADR-004), pinned to the commit of v1.7.0 for the reason given in tests/CMakeLists.txt.
    CPMAddPackage(
        NAME WebFront
        GIT_REPOSITORY https://github.com/BareNative/WebFront.git
        GIT_TAG 2c277b99124fae93f6c849b3d1ad6c471fbd8bb2 # v1.7.0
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

    # The native window (ADR-017). On Linux only: WebFront's window there is GTK 4 with a WebKitGTK
    # view, both opened when the program runs, so that building it needs neither. The file that
    # includes WebFront is apart from the modules for the reason given above, and is reached
    # through NativeWindow.hpp. Two programs show a scene in it: the workshop, for a session
    # (`worldbolt --view`), and the trial that measured this route (`worldbolt-native-trial`).
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(worldbolt_window_page_header "${CMAKE_CURRENT_BINARY_DIR}/generated/WindowPage.hpp")
        add_custom_command(
            OUTPUT ${worldbolt_window_page_header}
            COMMAND ${CMAKE_COMMAND}
                -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/ui/window.js
                -DOUTPUT=${worldbolt_window_page_header}
                -DNAMESPACE=worldbolt::app::window
                -DNAME=windowPage
                -P ${PROJECT_SOURCE_DIR}/cmake/EmbedText.cmake
            DEPENDS ui/window.js ${PROJECT_SOURCE_DIR}/cmake/EmbedText.cmake
            COMMENT "Embedding the page of the native window"
            VERBATIM)

        add_library(worldbolt_native_window STATIC NativeWindow.cpp ${worldbolt_window_page_header})
        set_target_properties(worldbolt_native_window PROPERTIES
            CXX_SCAN_FOR_MODULES OFF
            CXX_MODULE_STD OFF)
        target_include_directories(worldbolt_native_window PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
        # What WebFront's own build sets for a program that hosts a surface in its GTK window.
        target_compile_definitions(worldbolt_native_window PRIVATE WEBFRONT_EMBED_WEBKITGTK WEBFRONT_NATIVE_RENDERING)
        target_link_libraries(worldbolt_native_window PRIVATE WebFront::WebFront ${CMAKE_DL_LIBS})
        target_compile_options(worldbolt_native_window PRIVATE -Wall -Wextra -Wno-stringop-overflow)

        target_sources(worldbolt_app PRIVATE SessionWindow.cpp)
        target_compile_definitions(worldbolt_app PRIVATE WORLDBOLT_HAS_WINDOW=1)
        target_link_libraries(worldbolt_app PRIVATE worldbolt_native_window)

        add_executable(worldbolt_native_trial NativeTrial.cpp)
        set_target_properties(worldbolt_native_trial PROPERTIES OUTPUT_NAME worldbolt-native-trial)
        target_link_libraries(worldbolt_native_trial PRIVATE WorldBolt::WorldBolt worldbolt_app_support worldbolt_native_window)
        worldbolt_set_warnings(worldbolt_native_trial)
    endif()
endif()

# The screen of the real arm among the applications of whoever asks for it, by building this target; nothing else installs it.
if(TARGET worldbolt_native_window AND TARGET worldbolt_arm)
    add_custom_target(worldbolt_menu
        COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:worldbolt_app> -DMOVER=$<TARGET_FILE:worldbolt_arm> -DFROM=${PROJECT_SOURCE_DIR}/packaging -P ${PROJECT_SOURCE_DIR}/cmake/InstallMenu.cmake
        DEPENDS worldbolt_app worldbolt_arm
        COMMENT "Adding the screen of the real arm to your applications"
        VERBATIM)
endif()
