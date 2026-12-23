#pragma once

/**
 * @file
 * @brief Configuration macros. Pulls in `<version>` for the `__cpp_lib_*`
 *        feature-test macros that guard optional C++ features behind portable
 *        fallbacks.
 */
#include <version>

/**
 * @brief 1 when a native 128-bit integer (`__int128`) is available, else 0.
 *
 * `__int128` is a GCC/Clang extension present on 64-bit targets but absent on
 * MSVC and many 32-bit/embedded toolchains. When 0, the `int128`/`uint128`
 * aliases select portable software classes; their traits and all 128-bit
 * operations remain available. Define `ATL_NO_INT128`
 * to force that path on a 128-bit-capable compiler. `ATL_FORCE_FALLBACKS`
 * selects every portable fallback, including the software aliases and word
 * primitives. These switches must match across translation units: the aliases
 * affect template instantiations and ABI.
 */
#if defined(__SIZEOF_INT128__) && !defined(ATL_NO_INT128) && !defined(ATL_FORCE_FALLBACKS)
#define ATL_HAS_INT128 1
#else
#define ATL_HAS_INT128 0
#endif

/**
 * @brief Force inlining of a hot step function on GCC and Clang; empty elsewhere.
 *
 * For resumable views whose per-element step must compile to the same loop as a
 * hand-written one. Use only where a measurement shows the call boundary costs time.
 */
#if defined(__GNUC__)
#define ATL_ALWAYS_INLINE [[gnu::always_inline]]
#else
#define ATL_ALWAYS_INLINE
#endif

/**
 * @brief Keep a rare path (self-move reset, first allocation) out of line and out of the hot layout.
 *
 * GCC otherwise inlines the release of a shared pool on the self-move branch of a move
 * assignment into every `v = v.push_back(x)` loop. Empty on compilers without the attribute.
 */
#if defined(__GNUC__)
#define ATL_COLD_NOINLINE [[gnu::noinline, gnu::cold]]
#elif defined(_MSC_VER)
#define ATL_COLD_NOINLINE __declspec(noinline)
#else
#define ATL_COLD_NOINLINE
#endif
