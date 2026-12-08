# Compatibility entry point for existing benchmark build integrations.
include("${CMAKE_CURRENT_LIST_DIR}/ExternalGraph.cmake")
function(atl_dijkstra_external target)
    atl_graph_external(${target} dijkstra)
endfunction()
