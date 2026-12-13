# Optional header-only data-structure libraries, private to benchmark adapters.
include(CheckCXXSourceCompiles)
if(NOT MSVC)
    check_cxx_source_compiles("#include <ext/pb_ds/assoc_container.hpp>
#include <ext/pb_ds/tree_policy.hpp>
#include <ext/rope>
#ifndef __GLIBCXX__
#error libstdc++ required
#endif
int main() { __gnu_cxx::rope<long long> r; return int(r.size()); }"
        ATL_BENCH_GNU_DS)
endif()
find_path(ATL_BENCH_INTRUSIVE_INCLUDE boost/intrusive/treap_set.hpp
    HINTS "${ATL_BENCH_BGL_INCLUDE}" "${ATL_BENCH_EXTERNAL_PREFIX}/include")

function(atl_ds_external target benchmark)
    target_sources(${target} PRIVATE support/memory.cpp)
    if(NOT ATL_BENCH_EXTERNAL)
        message(STATUS "ds external rows disabled (ATL_BENCH_EXTERNAL=OFF)")
        return()
    endif()
    if(benchmark MATCHES "_map$")
        set(libs PBDS INTRUSIVE)
    elseif(benchmark MATCHES "_sequence$")
        set(libs ROPE)
    else()
        return()
    endif()
    foreach(lib IN LISTS libs)
        if(lib STREQUAL "PBDS" OR lib STREQUAL "ROPE")
            set(available "${ATL_BENCH_GNU_DS}")
        else()
            set(available "${ATL_BENCH_${lib}_INCLUDE}")
        endif()
        if(NOT available)
            message(STATUS "ds ${lib}: not found; rows omitted")
            continue()
        endif()
        string(TOLOWER "${lib}" lower)
        set(adapter "${ATL_TARGET_PREFIX}ds_external_${lower}")
        if(NOT TARGET ${adapter})
            add_library(${adapter} STATIC "ds/external/${lower}.cpp")
            target_link_libraries(${adapter} PRIVATE atl_project_options)
            set_target_properties(${adapter} PROPERTIES CXX_STANDARD 23)
            if(NOT lib STREQUAL "PBDS" AND NOT lib STREQUAL "ROPE")
                target_include_directories(${adapter} SYSTEM PRIVATE "${ATL_BENCH_${lib}_INCLUDE}")
            endif()
            if(lib STREQUAL "INTRUSIVE" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
                # GCC 15 falsely diagnoses Boost.Intrusive's treap insert_commit_data
                # after inlining at -O3.
                target_compile_options(${adapter} PRIVATE -Wno-maybe-uninitialized)
            endif()
        endif()
        target_compile_definitions(${target} PRIVATE "ATL_BENCH_HAS_${lib}")
        target_link_libraries(${target} PRIVATE ${adapter})
        message(STATUS "ds ${lib}: rows enabled")
    endforeach()
endfunction()
