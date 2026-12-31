cmake_minimum_required(VERSION 3.25)
project(atl_i140 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(I140_EH "sc" CACHE STRING "MSVC exception mode: sc (repo default) or s")
set_property(CACHE I140_EH PROPERTY STRINGS sc s)
if(NOT I140_EH MATCHES "^(sc|s)$")
    message(FATAL_ERROR "I140_EH must be sc or s")
endif()

if(MSVC)
    # CMake normally supplies /EHsc. Remove it before choosing one mode so the
    # /EHs experiment really omits /EHc, without conflicting command-line flags.
    string(REGEX REPLACE "[/-]EH[a-z-]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

function(i140_program name source)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
    target_compile_definitions(${name} PRIVATE ATL_ASSERT ${ARGN})
    if(MSVC)
        # Root CMakeLists.txt + the msvc-* presets. Release keeps CMake's /O2,
        # /Ob2, /DNDEBUG and dynamic CRT; no IPO or compiler launcher is enabled.
        target_compile_options(${name} PRIVATE /W4 /WX /permissive-
            /Zc:__cplusplus /Zc:preprocessor /utf-8 /EH${I140_EH} /std:c++latest)
        target_compile_definitions(${name} PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${name} PRIVATE -Wall -Wextra -Werror)
    endif()
    set_property(GLOBAL APPEND PROPERTY I140_PROGRAMS ${name})
endfunction()

i140_program(v1_free v1_no_atl.cpp I140_V1=0)
i140_program(v1_member v1_no_atl.cpp I140_V1=1)
i140_program(v1_std_map v1_no_atl.cpp I140_V1=2)
i140_program(v2_btree_shape v2_templates.cpp I140_SPLAY=0)
i140_program(v2_splay_shape v2_templates.cpp I140_SPLAY=1)
foreach(kind btree splay)
    if(kind STREQUAL "splay")
        set(splay 1)
    else()
        set(splay 0)
    endif()
    i140_program(v3_${kind} v3_atl.cpp I140_SPLAY=${splay})
    i140_program(v3_${kind}_payload v3_atl.cpp I140_SPLAY=${splay} I140_PAYLOAD=1)
    i140_program(v3_${kind}_audit v3_atl.cpp I140_SPLAY=${splay} I140_USE_AUDIT=1)
    i140_program(v4_${kind}_local v4_split.cpp I140_SPLAY=${splay} I140_SPLIT=0)
    i140_program(v4_${kind}_temporary v4_split.cpp I140_SPLAY=${splay} I140_SPLIT=1)
    i140_program(v4_${kind}_reference v4_split.cpp I140_SPLAY=${splay} I140_SPLIT=2)
endforeach()

# The manifest is the runner's complete list, so a missing executable is
# reported, and a crash cannot prevent later variants or failure indices.
get_property(programs GLOBAL PROPERTY I140_PROGRAMS)
set(manifest "")
foreach(name IN LISTS programs)
    string(APPEND manifest "${name}\t$<TARGET_FILE:${name}>\n")
endforeach()
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/programs-$<CONFIG>.tsv" CONTENT "${manifest}")
