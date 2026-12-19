# Standalone diagnostic driver: no Catch timing or input generation in cache regions.
add_executable(${ATL_TARGET_PREFIX}max-flow-probe EXCLUDE_FROM_ALL
               "${PROJECT_SOURCE_DIR}/experimental/max_flow_probe.cpp")
target_link_libraries(${ATL_TARGET_PREFIX}max-flow-probe PRIVATE
                      atl_experimental atl_project_options)

add_custom_target(${ATL_TARGET_PREFIX}benchmarks COMMENT "Build all benchmarks.")

include(ExternalGraph.cmake)
include(ExternalDS.cmake)
if(ATL_BENCH_GNU_DS OR ATL_BENCH_INTRUSIVE_INCLUDE OR ATL_BENCH_ABSL_LINKS OR ATL_BENCH_IMMER_INCLUDE)
    set(_atl_external_default ON)
endif()
option(ATL_BENCH_EXTERNAL "Add available external benchmark comparison rows" ${_atl_external_default})

file(GLOB_RECURSE atl_benchmarks CONFIGURE_DEPENDS "*.cpp")
# Adapter translation units are libraries, never standalone Catch executables.
list(FILTER atl_benchmarks EXCLUDE REGEX "/(graph/external|ds/external|support)/")
foreach(_file IN LISTS atl_benchmarks)
    target_name_for(_target _output "${_file}")
    add_executable(${_target} "${_file}")
    add_dependencies(${ATL_TARGET_PREFIX}benchmarks ${_target})
    set_target_properties(${_target} PROPERTIES OUTPUT_NAME ${_output})
    target_link_libraries(${_target} PUBLIC atl atl_experimental atl_catch2 atl_project_options)
    if(_output STREQUAL "graph-minimum_spanning_forest" OR _output STREQUAL "graph-max_flow" OR _output STREQUAL "graph-min_cost_flow" OR _output STREQUAL "graph-dijkstra" OR _output STREQUAL "graph-csr" OR _output STREQUAL "graph-bfs" OR _output STREQUAL "graph-dfs" OR _output STREQUAL "graph-topological_order" OR _output STREQUAL "graph-scc" OR _output STREQUAL "graph-two_edge_connected_components" OR _output STREQUAL "graph-biconnected_components")
        target_sources(${_target} PRIVATE support/memory.cpp)
        string(REPLACE "graph-" "" _benchmark "${_output}")
        atl_graph_external(${_target} ${_benchmark})
    endif()
    if(_output MATCHES "^ds-(btree_map|treap_map|splay_map|treap_sequence|splay_sequence|lazy_segment_tree|persistent_vector|persistent_array|persistent_treap_sequence)$")
        string(REPLACE "ds-" "" _benchmark "${_output}")
        atl_ds_external(${_target} ${_benchmark})
    endif()
    if(ATL_BENCHMARK_ASSERTS)
        target_compile_definitions(${_target} PRIVATE ATL_ASSERT)
    endif()
endforeach()

# Create a custom target that will run all benchmarks
add_custom_target(${ATL_TARGET_PREFIX}run_benchmarks
    COMMAND ${CMAKE_COMMAND} -E echo "Running all benchmarks..."
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${ATL_TARGET_PREFIX}benchmarks
    COMMENT "Running all benchmarks"
)

# Add commands to run each benchmark
foreach(_file IN LISTS atl_benchmarks)
    target_name_for(_target _output "${_file}")
    add_custom_target(${ATL_TARGET_PREFIX}run_${_target}
        COMMAND ${CMAKE_COMMAND} -E echo "Running ${_output}..."
        COMMAND ./${_output}
        DEPENDS ${_target}
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    add_dependencies(${ATL_TARGET_PREFIX}run_benchmarks ${ATL_TARGET_PREFIX}run_${_target})
endforeach()
