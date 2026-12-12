# External graph dependencies are private to benchmarks and never reach atl consumers.
set(ATL_BENCH_EXTERNAL_PREFIX "" CACHE PATH "Prefix for optional graph libraries")
set(ATL_BENCH_ORTOOLS_PREFIX "/opt/or-tools" CACHE PATH "OR-Tools prebuilt prefix")
find_path(ATL_BENCH_LEMON_INCLUDE lemon/dijkstra.h
    HINTS "${ATL_BENCH_EXTERNAL_PREFIX}/include")
# Prefer the graph-only static archive, avoiding optional LP solver dependencies.
find_library(ATL_BENCH_LEMON_LIBRARY NAMES liblemon.a lemon
    HINTS "${ATL_BENCH_EXTERNAL_PREFIX}/lib" "${ATL_BENCH_EXTERNAL_PREFIX}/lib64"
          "${ATL_BENCH_EXTERNAL_PREFIX}/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
find_path(ATL_BENCH_BGL_INCLUDE boost/graph/dijkstra_shortest_paths_no_color_map.hpp
    HINTS "${ATL_BENCH_EXTERNAL_PREFIX}/include")
find_path(ATL_BENCH_ORTOOLS_INCLUDE ortools/graph/bounded_dijkstra.h
    HINTS "${ATL_BENCH_ORTOOLS_PREFIX}/include" "${ATL_BENCH_EXTERNAL_PREFIX}/include")
find_library(ATL_BENCH_ORTOOLS_LIBRARY NAMES ortools
    HINTS "${ATL_BENCH_ORTOOLS_PREFIX}/lib" "${ATL_BENCH_ORTOOLS_PREFIX}/lib64"
          "${ATL_BENCH_EXTERNAL_PREFIX}/lib" "${ATL_BENCH_EXTERNAL_PREFIX}/lib64")
set(_atl_external_default OFF)
if((ATL_BENCH_LEMON_INCLUDE AND ATL_BENCH_LEMON_LIBRARY) OR ATL_BENCH_BGL_INCLUDE
   OR (ATL_BENCH_ORTOOLS_INCLUDE AND ATL_BENCH_ORTOOLS_LIBRARY))
    set(_atl_external_default ON)
endif()
option(ATL_BENCH_EXTERNAL "Add available external graph comparison rows" ${_atl_external_default})

function(atl_graph_external target benchmark)
    if(NOT ATL_BENCH_EXTERNAL)
        message(STATUS "graph external rows disabled (ATL_BENCH_EXTERNAL=OFF)")
        return()
    endif()
    foreach(lib LEMON BGL ORTOOLS)
        if((benchmark STREQUAL "bfs" OR benchmark STREQUAL "dfs" OR benchmark STREQUAL "topological_order" OR benchmark STREQUAL "two_edge_connected_components" OR benchmark STREQUAL "biconnected_components") AND lib STREQUAL "ORTOOLS")
            continue()
        endif()
        string(TOLOWER "${lib}" lower)
        if(NOT ATL_BENCH_${lib}_INCLUDE OR
           (NOT lib STREQUAL "BGL" AND NOT ATL_BENCH_${lib}_LIBRARY))
            message(STATUS "graph ${lib}: not found; rows omitted")
            continue()
        endif()
        set(adapter "${ATL_TARGET_PREFIX}${benchmark}_${lower}")
        if(benchmark STREQUAL "dijkstra")
            set(source "graph/external/${lower}.cpp")
        elseif(benchmark STREQUAL "bfs" OR benchmark STREQUAL "dfs")
            set(source "graph/external/traversal_${lower}.cpp")
        else()
            set(source "graph/external/${benchmark}_${lower}.cpp")
        endif()
        add_library(${adapter} STATIC "${source}")
        target_link_libraries(${adapter} PRIVATE atl_project_options)
        # In particular, do not link atl here: it would force LEMON to C++23.
        if(lib STREQUAL "LEMON" OR benchmark STREQUAL "max_flow" OR benchmark STREQUAL "min_cost_flow" OR benchmark STREQUAL "bfs" OR benchmark STREQUAL "dfs" OR benchmark STREQUAL "topological_order" OR benchmark STREQUAL "scc" OR benchmark STREQUAL "two_edge_connected_components" OR benchmark STREQUAL "biconnected_components")
            set_target_properties(${adapter} PROPERTIES CXX_STANDARD 17)
            if(benchmark STREQUAL "csr" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
                # LEMON 1.3.1 SmartDigraph pushes NodeT() before setting its fields;
                # GCC 15 diagnoses that in the inlined system allocator at -O3.
                target_compile_options(${adapter} PRIVATE -Wno-maybe-uninitialized)
            endif()
        else()
            set_target_properties(${adapter} PROPERTIES CXX_STANDARD 23)
        endif()
        if(lib STREQUAL "BGL" AND benchmark STREQUAL "min_cost_flow" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            # GCC 15 falsely diagnoses Boost 1.83's adjacency-list edge iterator
            # after inlining the native flow algorithms at -O3.
            target_compile_options(${adapter} PRIVATE -Wno-maybe-uninitialized)
        endif()
        target_include_directories(${adapter} SYSTEM PRIVATE "${ATL_BENCH_${lib}_INCLUDE}")
        target_compile_definitions(${adapter} PRIVATE "ATL_BENCH_HAS_${lib}")
        target_compile_definitions(${target} PRIVATE "ATL_BENCH_HAS_${lib}")
        target_link_libraries(${target} PRIVATE ${adapter})
        if(lib STREQUAL "LEMON")
            target_link_libraries(${adapter} PRIVATE "${ATL_BENCH_LEMON_LIBRARY}")
        elseif(lib STREQUAL "ORTOOLS")
            if((benchmark STREQUAL "csr" OR benchmark STREQUAL "max_flow") AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
                # OR-Tools SVector's empty reserve/clear and Abseil IgnoreLeak
                # trigger GCC 15 diagnostics after inlining their system headers.
                target_compile_options(${adapter} PRIVATE -Wno-array-bounds -Wno-maybe-uninitialized)
            endif()
            get_filename_component(_ortools_libdir "${ATL_BENCH_ORTOOLS_LIBRARY}" DIRECTORY)
            get_filename_component(_ortools_prefix "${ATL_BENCH_ORTOOLS_INCLUDE}" DIRECTORY)
            set(_ortools_hints "${_ortools_prefix}" "${_ortools_prefix}/lib64/cmake")
            # Some prebuilt configs have REQUIRED dependencies absent from the
            # bundle. Probe in a child configure so they cannot break this build.
            set(_probe "${CMAKE_CURRENT_BINARY_DIR}/ortools-probe")
            file(MAKE_DIRECTORY "${_probe}")
            file(WRITE "${_probe}/CMakeLists.txt"
                "cmake_minimum_required(VERSION 3.25)\nproject(probe LANGUAGES CXX)\nfind_package(ortools CONFIG REQUIRED)\n")
            execute_process(COMMAND "${CMAKE_COMMAND}" -S "${_probe}" -B "${_probe}/build"
                "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}" "-DCMAKE_PREFIX_PATH=${_ortools_hints}"
                RESULT_VARIABLE _config_result OUTPUT_QUIET ERROR_QUIET)
            if(_config_result EQUAL 0)
                list(PREPEND CMAKE_PREFIX_PATH ${_ortools_hints})
                find_package(ortools CONFIG QUIET)
                target_link_libraries(${adapter} PRIVATE ortools::ortools)
                message(STATUS "graph OR-Tools: using CMake package")
            else()
                # The graph API instantiates Abseil logging in this TU. Shared
                # bundles expose the required Abseil libraries alongside ortools.
                # Flow headers include generated protobuf declarations with this
                # export marker; ortools::ortools supplies it in package mode.
                target_compile_definitions(${adapter} PRIVATE OR_PROTO_DLL=)
                file(GLOB _absl_libraries "${_ortools_libdir}/libabsl_*.so" "${_ortools_libdir}/libabsl_*.dylib")
                target_link_libraries(${adapter} PRIVATE "${ATL_BENCH_ORTOOLS_LIBRARY}" ${_absl_libraries})
                message(STATUS "graph OR-Tools: using shared-library fallback")
            endif()
            set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH "${_ortools_libdir}")
        endif()
        message(STATUS "graph ${lib}: rows enabled (${ATL_BENCH_${lib}_INCLUDE})")
    endforeach()
endfunction()
