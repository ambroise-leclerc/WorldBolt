# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
#
# Script mode: writes OUTPUT, a header that defines the std::string_view NAME (in NAMESPACE) with
# the content of the text file INPUT. The including file must have <string_view> or `import std;`.
#
#   cmake -DINPUT=page.js -DOUTPUT=Page.hpp -DNAMESPACE=worldbolt::app -DNAME=page -P EmbedText.cmake

foreach(required INPUT OUTPUT NAMESPACE NAME)
    if(NOT DEFINED ${required})
        message(FATAL_ERROR "EmbedText.cmake: ${required} must be set")
    endif()
endforeach()

file(READ "${INPUT}" content)
set(delimiter "wbembed")
string(FIND "${content}" ")${delimiter}\"" clash)
if(NOT clash EQUAL -1)
    message(FATAL_ERROR "EmbedText.cmake: ${INPUT} contains the raw string terminator )${delimiter}\"")
endif()
file(WRITE "${OUTPUT}"
    "// Generated from ${INPUT} by cmake/EmbedText.cmake. Do not edit.\n"
    "#pragma once\n\n"
    "namespace ${NAMESPACE} {\n"
    "inline constexpr std::string_view ${NAME} = R\"${delimiter}(${content})${delimiter}\";\n"
    "} // namespace ${NAMESPACE}\n")
