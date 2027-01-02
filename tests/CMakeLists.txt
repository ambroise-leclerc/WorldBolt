# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
#
# The specifications of the workshop, written with SpecLab (ADR-008).
#
# SpecLab is pinned to a commit, not to a tag: a tag can be moved, and the test framework must not
# change between two builds of the same WorldBolt commit. The commit below is SpecLab v0.5.0.
# It is a test-only dependency: nothing under src/ or app/ links it.

CPMAddPackage(
    NAME speclab
    GIT_REPOSITORY https://github.com/Compliatory/SpecLab.git
    GIT_TAG 94db7dc3d94691f1c1052beac80093b6178b0ae3 # v0.5.0
    OPTIONS "SPECLAB_BUILD_EXAMPLES OFF" "SPECLAB_BUILD_TESTS OFF"
    EXCLUDE_FROM_ALL YES)

# One executable per module under test. Each registers its scenarios with speclab::Register and is
# listed by `--list-tests`; DiscoverSpecs.cmake turns that list into one CTest test per scenario
# once the executable is built.
function(worldbolt_add_spec name)
    add_executable(${name} SpecMain.cpp ${ARGN})
    target_link_libraries(${name} PRIVATE WorldBolt::WorldBolt speclab::speclab)
    target_compile_definitions(${name} PRIVATE WORLDBOLT_SPEC_NAME="${name}")
    worldbolt_set_warnings(${name})
    set(discovered "${CMAKE_CURRENT_BINARY_DIR}/${name}_tests.cmake")
    add_custom_command(TARGET ${name} POST_BUILD
        COMMAND ${CMAKE_COMMAND}
            -DSPEC_EXECUTABLE=$<TARGET_FILE:${name}>
            -DSPEC_NAME=${name}
            -DSPEC_OUTPUT=${discovered}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/DiscoverSpecs.cmake
        BYPRODUCTS ${discovered}
        VERBATIM)
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES ${discovered})
endfunction()

worldbolt_add_spec(core_spec core/CoreSpec.cpp core/EventsSpec.cpp)
worldbolt_add_spec(compute_spec
    compute/InventorySpec.cpp
    compute/LinksSpec.cpp
    compute/MeasuresSpec.cpp
    compute/HostSpec.cpp
    compute/TensorSpec.cpp
    compute/VulkanSpec.cpp
    compute/VulkanBackendSpec.cpp compute/EngineEventsSpec.cpp
    compute/PlanSpec.cpp
    compute/SplitPlanSpec.cpp
    compute/LanesSpec.cpp
    compute/EngineSpec.cpp)
worldbolt_add_spec(recording_spec recording/RecordingSpec.cpp)
worldbolt_add_spec(sources_spec sources/SourcesSpec.cpp sources/NiftiSpec.cpp sources/MetaImageSpec.cpp sources/InflateSpec.cpp sources/DicomSpec.cpp sources/PngSpec.cpp
    sources/SimulatedSpec.cpp sources/CameraSpec.cpp)
worldbolt_add_spec(card_spec card/CardSpec.cpp)
target_compile_definitions(card_spec PRIVATE WORLDBOLT_CARDS_SHEET="${PROJECT_SOURCE_DIR}/docs/bench/measuring-cards.svg")
worldbolt_add_spec(models_spec models/ModelsSpec.cpp models/FilterSpec.cpp models/LearnedSpec.cpp models/VisionSpec.cpp models/VideoSpec.cpp models/TermsSpec.cpp)
target_compile_definitions(models_spec PRIVATE WORLDBOLT_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
                                             WORLDBOLT_FETCHED_WEIGHTS_DIR="${PROJECT_SOURCE_DIR}/.cache/weights")
worldbolt_add_spec(session_spec session/SessionSpec.cpp)
worldbolt_add_spec(training_spec training/TrainingSpec.cpp)
worldbolt_add_spec(robot_spec robot/RobotSpec.cpp)
# The imitated arm is at the other end of a pseudo-terminal, and only the build for Linux opens a port.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    worldbolt_add_spec(arm_spec arm/ArmSpec.cpp)
    worldbolt_add_spec(mover_spec mover/MoverSpec.cpp)
    target_link_libraries(mover_spec PRIVATE worldbolt_mover)
    # The gate that moves an arm, on an imitated one: what the window starts in its scenarios. It opens no port.
    add_executable(imitated_arm mover/ImitatedArmMain.cpp)
    target_link_libraries(imitated_arm PRIVATE worldbolt_mover)
    worldbolt_set_warnings(imitated_arm)
endif()

if(WORLDBOLT_BUILD_APP)
    worldbolt_add_spec(app_spec app/OptionsSpec.cpp app/ProbeSpec.cpp app/ArmSpec.cpp app/ArmedSpec.cpp app/CardSpec.cpp app/CardWatchSpec.cpp app/CardGuideSpec.cpp app/ArmGuideSpec.cpp app/ArmDevicesSpec.cpp app/WorkbenchSpec.cpp app/ShownSpec.cpp app/ConductorSpec.cpp app/PlacesSpec.cpp app/MachineViewSpec.cpp app/DevicesSpec.cpp app/RunSpec.cpp app/TrainSpec.cpp app/LoopSpec.cpp app/LatentsSpec.cpp app/LatentViewSpec.cpp app/TrainingWatchSpec.cpp app/ExplainedSpec.cpp app/ModelViewSpec.cpp app/EncoderSpec.cpp app/VideoAheadSpec.cpp app/VideoViewSpec.cpp app/ExperimentSpec.cpp app/GuidedPathSpec.cpp app/SessionSceneSpec.cpp app/SessionGraphSpec.cpp app/PageSpec.cpp app/DatasetSpec.cpp app/ExperimentViewSpec.cpp app/ComparedSpec.cpp app/TermsSpec.cpp app/EventsReadSpec.cpp app/EventsViewSpec.cpp app/LinksViewSpec.cpp app/GraphViewSpec.cpp app/ErrorPlacesSpec.cpp)
    target_link_libraries(app_spec PRIVATE worldbolt_app_support)
    target_compile_definitions(app_spec PRIVATE WORLDBOLT_MODELS_DIR="${PROJECT_SOURCE_DIR}/models" WORLDBOLT_APP_DIR="${PROJECT_SOURCE_DIR}/app")
    # The window with its arm and its camera both imitated: to look at it by hand. It opens neither a port nor a camera.
    if(TARGET worldbolt_native_window)
        add_executable(imitated_bench app/ImitatedBenchMain.cpp ${PROJECT_SOURCE_DIR}/app/SessionWindow.cpp)
        target_link_libraries(imitated_bench PRIVATE WorldBolt::WorldBolt worldbolt_app_support worldbolt_native_window)
        worldbolt_set_warnings(imitated_bench)
    endif()
    if(TARGET imitated_arm)
        add_dependencies(app_spec imitated_arm)
        target_compile_definitions(app_spec PRIVATE WORLDBOLT_IMITATED_ARM="$<TARGET_FILE:imitated_arm>")
    endif()

    # The application from its command line: a recording made by one run is replayed by the next.
    set(worldbolt_cli_recording "${CMAKE_CURRENT_BINARY_DIR}/cli.wbrec")
    add_test(NAME cli.record
        COMMAND worldbolt_app --frames 20 --size 32x32 --record ${worldbolt_cli_recording})
    set_tests_properties(cli.record PROPERTIES
        FIXTURES_SETUP cli_recording
        PASS_REGULAR_EXPRESSION "recording   20 frames")
    add_test(NAME cli.replay
        COMMAND worldbolt_app --source replay --input ${worldbolt_cli_recording} --frames 0)
    set_tests_properties(cli.replay PROPERTIES
        FIXTURES_REQUIRED cli_recording
        PASS_REGULAR_EXPRESSION "data        synthetic, replayed.*frames      20 observed, 19 scored")
    # The simulated source from its command line: its data is said to be simulated.
    add_test(NAME cli.simulated
        COMMAND worldbolt_app --source simulated --size 64x64 --frames 12 --probe-sweep 5:4)
    set_tests_properties(cli.simulated PROPERTIES
        PASS_REGULAR_EXPRESSION "source      simulated ultrasound, linear pulse-echo model of a pulsating cavity .64x64, ultrasound.*data        simulated.*frames      12 observed, 11 scored")
    # A model told how the probe moved, over a swept probe.
    add_test(NAME cli.shift
        COMMAND worldbolt_app --source simulated --size 64x64 --frames 12 --probe-sweep 5:4 --model shift)
    set_tests_properties(cli.shift PROPERTIES
        PASS_REGULAR_EXPRESSION "model       shifted persistence.*frames      12 observed, 11 scored")
    # The simulated arm: what holds the probe and how well it followed the cavity. A build without
    # MuJoCo must say so; both answers are accepted, and nothing else.
    add_test(NAME cli.robot
        COMMAND worldbolt_app --source simulated --size 64x64 --frames 30 --robot)
    set_tests_properties(cli.robot PROPERTIES
        PASS_REGULAR_EXPRESSION "robot       MuJoCo [0-9.]+, an arm[^\n]*simulated: nothing real is moved.*tissue      drifts 4.0 mm to each side in 4.0 s.*guidance    by the frame the model predicts.*tracking    cavity off centre by [0-9.]+ mm on average;worldbolt: unsupported: this build was made with")
    # The probe on the machine that runs the tests, then on a file: the recording made above. Where
    # that file is decides whether its storage can be measured; both answers are accepted.
    add_test(NAME cli.probe COMMAND worldbolt_app --probe)
    set_tests_properties(cli.probe PROPERTIES
        PASS_REGULAR_EXPRESSION "processor.*vector units.*memory domains.*  host: .*links.*  host -> host, one transfer at a time")
    add_test(NAME cli.probe_read COMMAND worldbolt_app --probe-read ${worldbolt_cli_recording})
    set_tests_properties(cli.probe_read PROPERTIES
        FIXTURES_REQUIRED cli_recording
        PASS_REGULAR_EXPRESSION "storage of .*cli.wbrec.*  storage -> host(, one transfer at a time|: unknown).*lanes, each reading the whole of the file once.*  mapping lane .*direct lane, 4 reads of 8 MiB at a time")
    # The learned model from the command line: its summary names the weights and the engine.
    add_test(NAME cli.learned
        COMMAND worldbolt_app --model learned --weights ${PROJECT_SOURCE_DIR}/models/patch-predictor-v1.safetensors
                --frames 12 --seed 100)
    set_tests_properties(cli.learned PROPERTIES
        PASS_REGULAR_EXPRESSION "model       patch predictor.*weights sha256 [0-9a-f]+.*read        565 KiB through the mapping lane in [0-9.]+ ms.*engine      (reference|AVX2|Vulkan) backend[^\n]*, float32, (host|card) memory.*plan        [0-9a-f]+: one segment of 19 operations on .*chosen      by measuring a step: [^\n]* ms.*frames      12 observed, 10 scored.*predict     mean [0-9.]+ ms")
    add_test(NAME cli.learned_reference
        COMMAND worldbolt_app --model learned --weights ${PROJECT_SOURCE_DIR}/models/patch-predictor-v1.safetensors
                --backend reference --frames 6 --seed 100)
    set_tests_properties(cli.learned_reference PROPERTIES
        PASS_REGULAR_EXPRESSION "engine      reference backend, float32, host memory.*plan        [0-9a-f]+: one segment of 19 operations on the processor, no transfer.*chosen      by the command line")
    # The weights by direct reads: the same model, or the file system's refusal and nothing else.
    add_test(NAME cli.learned_direct
        COMMAND worldbolt_app --model learned --weights ${PROJECT_SOURCE_DIR}/models/patch-predictor-v1.safetensors
                --backend reference --lane direct --frames 6 --seed 100)
    set_tests_properties(cli.learned_direct PROPERTIES
        PASS_REGULAR_EXPRESSION "read        565 KiB through the direct lane in [0-9.]+ ms.*frames      6 observed, 4 scored;worldbolt: unsupported: the file system of .* refuses direct reads")
    # The whole plan: what each memory keeps, and that nothing moves on the processor.
    add_test(NAME cli.plan
        COMMAND worldbolt_app --model learned --weights ${PROJECT_SOURCE_DIR}/models/patch-predictor-v1.safetensors
                --backend reference --plan --frames 6 --seed 100)
    set_tests_properties(cli.plan PROPERTIES
        PASS_REGULAR_EXPRESSION "one segment of 19 operations on the reference backend, float32, on the processor.*program [0-9a-f]+.*host: [0-9.]+ MiB.*KiB of weights.*no transfer: the executor computes on what the program reads")
    # On an adapter: the summary names the adapter and its driver. A machine or a build that cannot
    # compute with Vulkan must say so; both answers are accepted, and nothing else.
    add_test(NAME cli.learned_vulkan
        COMMAND worldbolt_app --model learned --weights ${PROJECT_SOURCE_DIR}/models/patch-predictor-v1.safetensors
                --backend vulkan --frames 12 --seed 100)
    set_tests_properties(cli.learned_vulkan PROPERTIES
        PASS_REGULAR_EXPRESSION "engine      Vulkan backend on [^\n]+, float32, (card|host) memory.*plan        [0-9a-f]+: one segment of 19 operations on accelerator [0-9]+, 128 KiB to it per step, 64 KiB back per step.*frames      12 observed, 10 scored.*mean MSE    0\\.00[0-9]+;worldbolt: unsupported: ")
    # What the engine published of a run: on the reference backend, 19 operations for each of the
    # ten frames predicted.
    add_test(NAME cli.events
        COMMAND worldbolt_app --model learned --weights ${PROJECT_SOURCE_DIR}/models/patch-predictor-v1.safetensors
                --backend reference --frames 12 --events)
    set_tests_properties(cli.events PROPERTIES
        PASS_REGULAR_EXPRESSION "events      [0-9]+ published by the engine during the run.*processor \\(reference backend\\).*computed  190 kernels in [0-9.]+ ms.*source +[0-9.]+ ms over 12 times.*predict +[0-9.]+ ms over 10 times")
    # The graph of a session, as text.
    add_test(NAME cli.graph
        COMMAND worldbolt_app --graph --source simulated --model learned --weights ${PROJECT_SOURCE_DIR}/models/patch-predictor-v7.safetensors --backend reference)
    set_tests_properties(cli.graph PROPERTIES
        PASS_REGULAR_EXPRESSION "flowchart LR.*processor reference.*patch-predictor-v7.*source -->.*encoder")
    # What a weights file holds, from its header alone.
    add_test(NAME cli.weights_info
        COMMAND worldbolt_app --weights-info ${PROJECT_SOURCE_DIR}/models/patch-predictor-v3.safetensors)
    set_tests_properties(cli.weights_info PROPERTIES
        PASS_REGULAR_EXPRESSION "tensors     15, holding 144000 numbers.*engine      reads 15 of 15 tensors.*training_streams: simulated ultrasound")
    add_test(NAME cli.unknown_option COMMAND worldbolt_app --bogus)
    set_tests_properties(cli.unknown_option PROPERTIES WILL_FAIL TRUE)
endif()

# The tool that finds and fetches weights published by others, in what it does without a network:
# it inspects a file and lists its catalogue. It is run only where Python 3 is installed.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME cli.weights_tool_inspect
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/weights/worldbolt_weights.py inspect
                ${PROJECT_SOURCE_DIR}/models/patch-predictor-v1.safetensors)
    set_tests_properties(cli.weights_tool_inspect PROPERTIES
        PASS_REGULAR_EXPRESSION "sha256      ad4fa03af5fa698c581aa43cc17d1e1e1384b127dcb7bbbfc9004b47247e9697.*tensors     15.*F32 +15 tensors +144,000 elements")
    add_test(NAME cli.weights_tool_catalogue
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/weights/worldbolt_weights.py catalogue list)
    set_tests_properties(cli.weights_tool_catalogue PROPERTIES
        PASS_REGULAR_EXPRESSION "Checked on 2026-12-24.*vjepa2-vitl-fpc64-256 +Assran 2025 +mit +no +yes +huggingface:facebook/vjepa2-vitl-fpc64-256.*No public weights were found for")
    # Every model for ultrasound in the catalogue has a decision: the command refuses otherwise.
    add_test(NAME cli.weights_tool_decisions
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/weights/worldbolt_weights.py catalogue decisions)
    set_tests_properties(cli.weights_tool_decisions PROPERTIES
        PASS_REGULAR_EXPRESSION "echojepa .ultrasound.: waits for a statement of its authors.*usfm-safetensors-unofficial .ultrasound.: first candidate.*11 models, each with its decision")
    add_test(NAME cli.weights_tool_refusal
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/weights/worldbolt_weights.py inspect ${PROJECT_SOURCE_DIR}/README.md)
    set_tests_properties(cli.weights_tool_refusal PROPERTIES WILL_FAIL TRUE)
endif()

if(WORLDBOLT_BUILD_APP)
    # A scene of the simulated source by its number: the run says which, and what it is.
    add_test(NAME cli.scene COMMAND worldbolt_app --source simulated --scene 3 --frames 4 --size 64x64)
    set_tests_properties(cli.scene PROPERTIES PASS_REGULAR_EXPRESSION "pulsating cavity, scene 3 [^\n]*\n.*scene       3: a cavity of ")

    # The events of a run written to a file: the summary says how many, and the file is one.
    set(worldbolt_cli_events "${CMAKE_CURRENT_BINARY_DIR}/cli.wbevents")
    add_test(NAME cli.events_file COMMAND worldbolt_app --frames 6 --size 32x32 --events-file ${worldbolt_cli_events})
    set_tests_properties(cli.events_file PROPERTIES PASS_REGULAR_EXPRESSION "events      [0-9]+ written to [^\n]* by the end of the session")
    # And that file told again, by a command that runs nothing.
    add_test(NAME cli.events_read COMMAND worldbolt_app --events-read ${worldbolt_cli_events})
    set_tests_properties(cli.events_read PROPERTIES
        PASS_REGULAR_EXPRESSION "events      [0-9]+ read from [^\n]*.*steps       6 whole: .*longest     step [1-6], [0-9.]+ ms: source ")
    set_tests_properties(cli.events_file PROPERTIES FIXTURES_SETUP worldbolt_cli_events)
    set_tests_properties(cli.events_read PROPERTIES FIXTURES_REQUIRED worldbolt_cli_events)

    # The trainer from its command line: what it is asked without recordings is refused with its usage.
    add_test(NAME cli.train_help COMMAND worldbolt_train --help)
    set_tests_properties(cli.train_help PROPERTIES PASS_REGULAR_EXPRESSION "Usage: worldbolt-train RECORDING")
    add_test(NAME cli.train_refusal COMMAND worldbolt_train --steps 10)
    set_tests_properties(cli.train_refusal PROPERTIES WILL_FAIL TRUE)
endif()

# The requirements and the scenarios must name each other (software_development_file/README.md).
add_test(NAME docs.traceability
    COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/CheckTraceability.cmake)
set_tests_properties(docs.traceability PROPERTIES LABELS "docs")
