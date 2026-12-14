# Optional data-structure libraries, private to benchmark adapters.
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

find_path(ATL_BENCH_ABSL_INCLUDE absl/container/btree_map.h
    HINTS "${ATL_BENCH_ORTOOLS_PREFIX}/include" "${ATL_BENCH_EXTERNAL_PREFIX}/include")
find_path(ATL_BENCH_IMMER_INCLUDE immer/flex_vector.hpp
    HINTS "${ATL_BENCH_EXTERNAL_PREFIX}/include")
if(ATL_BENCH_ABSL_INCLUDE)
    get_filename_component(_absl_prefix "${ATL_BENCH_ABSL_INCLUDE}" DIRECTORY)
    foreach(lib raw_logging_internal throw_delegate)
        find_library(ATL_BENCH_ABSL_${lib}_LIBRARY NAMES absl_${lib}
            HINTS "${_absl_prefix}/lib" "${_absl_prefix}/lib64"
                  "${_absl_prefix}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
            NO_DEFAULT_PATH)
    endforeach()
    # options.h pins std::strong_ordering vs absl::strong_ordering in the ABI.
    # A C++17 Abseil must not instantiate btree's compiled comparison helpers
    # in C++20/23 mode. Allow an explicit override for unusual installations.
    file(STRINGS "${ATL_BENCH_ABSL_INCLUDE}/absl/base/options.h" _absl_ordering
        REGEX "^#define ABSL_OPTION_USE_STD_ORDERING 1$")
    set(_absl_standard 17)
    if(_absl_ordering)
        set(_absl_standard 20)
    endif()
    set(ATL_BENCH_ABSL_CXX_STANDARD "${_absl_standard}" CACHE STRING
        "C++ standard matching the installed Abseil ABI")
    if(ATL_BENCH_ABSL_raw_logging_internal_LIBRARY AND ATL_BENCH_ABSL_throw_delegate_LIBRARY)
        set(ATL_BENCH_ABSL_LIBRARIES "${ATL_BENCH_ABSL_raw_logging_internal_LIBRARY}" "${ATL_BENCH_ABSL_throw_delegate_LIBRARY}")
        # Verify the minimal link set with real btree operations, without pulling
        # in OR-Tools or every library in the Abseil installation.
        set(CMAKE_REQUIRED_INCLUDES "${ATL_BENCH_ABSL_INCLUDE}")
        set(CMAKE_REQUIRED_LIBRARIES ${ATL_BENCH_ABSL_LIBRARIES})
        set(_saved_standard "${CMAKE_CXX_STANDARD}")
        set(CMAKE_CXX_STANDARD "${ATL_BENCH_ABSL_CXX_STANDARD}")
        check_cxx_source_compiles("#include <absl/container/btree_map.h>
int main() { absl::btree_map<int, long long> m; for (int i=0; i<1024; ++i) m[i]=i; m.erase(7); return m.find(8)==m.end(); }"
            ATL_BENCH_ABSL_LINKS)
        set(CMAKE_CXX_STANDARD "${_saved_standard}")
        unset(CMAKE_REQUIRED_INCLUDES)
        unset(CMAKE_REQUIRED_LIBRARIES)
    endif()
endif()

function(atl_ds_external target benchmark)
    target_sources(${target} PRIVATE support/memory.cpp)
    if(NOT ATL_BENCH_EXTERNAL)
        message(STATUS "ds external rows disabled (ATL_BENCH_EXTERNAL=OFF)")
        return()
    endif()
    if(benchmark MATCHES "_map$")
        set(libs PBDS INTRUSIVE ABSL)
    elseif(benchmark MATCHES "^persistent_(vector|array|treap_sequence)$")
        set(libs IMMER)
    elseif(benchmark MATCHES "_sequence$")
        set(libs ROPE)
    else()
        return()
    endif()
    foreach(lib IN LISTS libs)
        if(lib STREQUAL "PBDS" OR lib STREQUAL "ROPE")
            set(available "${ATL_BENCH_GNU_DS}")
        elseif(lib STREQUAL "ABSL")
            set(available "${ATL_BENCH_ABSL_LINKS}")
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
            if(lib STREQUAL "IMMER")
                # immer 0.8.1 uses std::aligned_storage, deprecated in C++23;
                # Clang 22 diagnoses its instantiation even from system headers.
                # Keep this header-only adapter in C++17, without hiding warnings.
                set_target_properties(${adapter} PROPERTIES CXX_STANDARD 17)
            endif()
            if(lib STREQUAL "ABSL")
                set_target_properties(${adapter} PROPERTIES CXX_STANDARD "${ATL_BENCH_ABSL_CXX_STANDARD}")
                target_link_libraries(${adapter} PRIVATE ${ATL_BENCH_ABSL_LIBRARIES})
                get_filename_component(_absl_libdir "${ATL_BENCH_ABSL_raw_logging_internal_LIBRARY}" DIRECTORY)
                set_property(TARGET ${adapter} APPEND PROPERTY BUILD_RPATH "${_absl_libdir}")
                message(STATUS "ds Abseil: C++${ATL_BENCH_ABSL_CXX_STANDARD}, minimal logging/throw libraries")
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
