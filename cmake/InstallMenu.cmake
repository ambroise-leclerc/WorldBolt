# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
#
# Adds the screen of the real arm to the applications of the user who runs it, and of nobody else: an entry and an icon.
# The entry names the programs of this build and where the runs are kept, and no device: the arm is chosen in the window.
# Usage: cmake -DPROGRAM=... -DMOVER=... -DFROM=packaging -DDATA=... -P InstallMenu.cmake

if(NOT DATA)
    if(NOT "$ENV{XDG_DATA_HOME}" STREQUAL "")
        set(DATA "$ENV{XDG_DATA_HOME}")
    elseif(NOT "$ENV{HOME}" STREQUAL "")
        set(DATA "$ENV{HOME}/.local/share")
    else()
        message(FATAL_ERROR "Neither XDG_DATA_HOME nor HOME is set: whose menu it is, is not known")
    endif()
endif()
set(RECORD "${DATA}/worldbolt/arm-run.txt")
foreach(path IN ITEMS "${PROGRAM}" "${MOVER}")
    if(NOT EXISTS "${path}")
        message(FATAL_ERROR "'${path}' is not built")
    endif()
endforeach()
foreach(name IN ITEMS PROGRAM MOVER RECORD)
    # The command of an entry has rules of its own for these characters.
    if("${${name}}" MATCHES "[\"\\\\$`\n]")
        message(FATAL_ERROR "The path '${${name}}' has a character that an entry of the menu cannot hold")
    endif()
    string(REPLACE "%" "%%" ${name} "${${name}}")
endforeach()
file(MAKE_DIRECTORY "${DATA}/worldbolt")
configure_file("${FROM}/worldbolt.desktop.in" "${DATA}/applications/worldbolt.desktop" @ONLY)
configure_file("${FROM}/worldbolt.svg" "${DATA}/icons/hicolor/scalable/apps/worldbolt.svg" COPYONLY)
message(STATUS "Added to the menu: ${DATA}/applications/worldbolt.desktop and ${DATA}/icons/hicolor/scalable/apps/worldbolt.svg. Delete both to take it out")
