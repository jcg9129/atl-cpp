#!/usr/bin/env python3
"""Check that narrow example surfaces do not pull optional implementations back in.

Distillation follows names even in discarded template arms, so checking only
whether a particular instantiation compiles cannot enforce these boundaries.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDES = re.compile(r'^\s*#\s*include\s*([<"])([^>"\n]+)[>"]', re.MULTILINE)
COMMENTS = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)


class SplitError(ValueError):
    """A narrow include or name boundary was violated."""


def sources(path, seen):
    path = path.resolve()
    if path in seen:
        return
    content = COMMENTS.sub("", path.read_text(encoding="utf-8"))
    seen[path] = content
    for delimiter, header in INCLUDES.findall(content):
        candidate = path.parent / header if delimiter == '"' else ROOT / "include" / header
        if not candidate.is_file():
            candidate = ROOT / "include" / header
        if candidate.is_file() and candidate.resolve().is_relative_to(ROOT):
            sources(candidate, seen)
        elif header.startswith("atl/"):
            raise SplitError(f"{path.relative_to(ROOT)}: missing library include {header}")


def uses_name(content, name):
    # This is deliberately a lexical check, not a C++ parser. Require an
    # expression context: a bare forward declaration/definition is insufficient.
    # Qualified calls, return expressions, initializers and argument uses cover
    # the implementation routes guarded below.
    return bool(re.search(r"(?:\breturn\s+|[=({,.;]\s*|::\s*)"
                          + r"\b" + re.escape(name) + r"\b", content))


def check(root, forbidden_headers=(), forbidden_names=(), required_names=()):
    seen = {}
    sources(ROOT / root, seen)
    included = {path.relative_to(ROOT / "include").as_posix() for path in seen
                if path.is_relative_to(ROOT / "include")}
    for header in forbidden_headers:
        if header in included:
            raise SplitError(f"{root} includes {header}")
    for name in required_names:
        if not any(uses_name(content, name) for content in seen.values()):
            raise SplitError(f"{root} lost use of {name}")
    for path, content in seen.items():
        for name in forbidden_names:
            if re.search(r"\b" + re.escape(name) + r"\b", content):
                raise SplitError(f"{root}: {path.relative_to(ROOT)} spells {name}")


def main():
    forest_headers = tuple(f"atl/graph/{name}.hpp" for name in
                           ("kruskal", "dense_prim", "boruvka", "kruskal_reconstruction_forest"))
    for header in forest_headers:
        forbidden = tuple(other for other in forest_headers if other != header)
        if header.endswith(("dense_prim.hpp", "boruvka.hpp")):
            forbidden += ("atl/graph/detail/kruskal.hpp",)
        check("include/" + header, forbidden)
    scaling_headers = ("atl/graph/min_cost_flow_cost_scaling.hpp",
                       "atl/graph/min_cost_flow_capacity_scaling.hpp")
    check("include/atl/graph/min_cost_flow.hpp", scaling_headers)
    check("include/atl/graph/min_cost_flow_cost_scaling.hpp",
          ("atl/graph/min_cost_flow.hpp", scaling_headers[1]), ("network_simplex",))
    check("include/atl/graph/min_cost_flow_capacity_scaling.hpp",
          ("atl/graph/min_cost_flow.hpp", scaling_headers[0]), ("network_simplex",))
    arithmetic_headers = (
        "atl/nt/mod_int_io.hpp", "atl/nt/detail/uint128_stream.hpp",
        "atl/nt/sieve.hpp", "atl/ds/static_vector.hpp",
        "atl/nt/power_series_wide.hpp", "atl/nt/convolution_uint64.hpp",
        "atl/nt/detail/series_composition_brent_kung.hpp",
        "atl/nt/ntt_engine.hpp", "atl/nt/prime_mod_int.hpp",
    )
    arithmetic_names = (
        "write_uint128", "read_stream_magnitude", "convolution_uint64",
        "composition_brent_kung", "composition_block_size",
    )
    ntt_examples = {
        "online-convolution": ("quick", "partitions"),
        "polynomial-points": ("quick", "sampling"),
        "polynomial-gcd": ("quick", "pade"),
        "power-series": ("quick", "powers-and-roots"),
        "series-composition": ("composition", "compositional-inverse", "power-projection"),
    }
    ntt_headers = (
        "atl/nt/convolution_mod.hpp", "atl/nt/fft.hpp", "atl/nt/montgomery.hpp",
        "atl/nt/detail/montgomery_runtime.hpp", "atl/nt/primality.hpp",
        "atl/nt/mod_int_core.hpp", "atl/nt/square_root_mod_core.hpp",
    )
    ntt_names = (
        "convolution", "fft_split_convolution", "garner_fits", "crt_primes",
        "cplx", "fft_roots", "fft", "montgomery64", "miller_rabin",
    )
    for folder, files in {
        "linear-recurrence": ("quick",),
        "polynomial-points": ("quick", "sampling"),
        "polynomial-gcd": ("quick", "pade"),
        "power-series": ("quick", "powers-and-roots"),
        "online-convolution": ("quick", "partitions"),
        "series-composition": ("composition", "compositional-inverse", "power-projection"),
    }.items():
        for file in files:
            root = f"docs/examples/{folder}/{file}.cpp"
            narrow = file in ntt_examples.get(folder, ())
            check(root, arithmetic_headers, arithmetic_names,
                  ("convolution_ntt",) if narrow else ("fft_split_convolution",))
            if narrow:
                check(root, ntt_headers, ntt_names)
    # It also shows the integer square_root_mod overload, which needs the runtime
    # Montgomery reducer: only the convolution code is kept out of it.
    check("docs/examples/power-series/prime-field-helpers.cpp",
          ("atl/nt/convolution_mod.hpp", "atl/nt/fft.hpp", "atl/nt/convolution_ntt.hpp"),
          ("convolution", "fft_split_convolution", "garner_fits", "crt_primes", "cplx", "fft_roots", "fft"),
          ("batch_inverse", "square_root_mod", "factorial_table", "series_derivative", "series_integral"))
    check("docs/examples/modular-arithmetic/residues.cpp", ntt_headers, ntt_names)
    # Orders are not series-capped: retain the full driver, without the unused
    # direct-only entry that lexical distillation would otherwise keep too.
    for folder in ("linear-recurrence", "convolution"):
        check(f"docs/examples/{folder}/quick.cpp",
              ("atl/nt/convolution_ntt.hpp",), ("convolution_ntt",),
              ("convolution", "fft_split_convolution"))
    for file in ntt_examples["series-composition"]:
        check(f"docs/examples/series-composition/{file}.cpp",
              ("atl/nt/polynomial_points_ntt.hpp",
               "atl/nt/detail/series_composition_extensions_native_base.hpp",
               "atl/nt/detail/series_composition_inverse_newton.hpp"),
              ("composition_inverse_newton",), ("composition_kinoshita_li",))
    check("include/atl/nt/series_composition_ntt_core.hpp",
          ("atl/nt/polynomial_points_ntt.hpp",
           "atl/nt/detail/series_composition_extensions_native_base.hpp",
           "atl/nt/detail/series_composition_inverse_newton.hpp"),
          ("composition_inverse_newton",), ("composition_inverse_lagrange",))
    check("docs/examples/linear-recurrence/quick.cpp",
          ("atl/nt/matrix.hpp", "atl/nt/gaussian_elimination.hpp"))
    hash_headers = (
        "atl/ds/flat_hash_map.hpp", "atl/ds/flat_hash_map_core.hpp",
        "atl/ds/detail/hash_table.hpp", "atl/ds/detail/hash_table_core.hpp",
        "atl/utils/hash_core.hpp", "atl/utils/hash_extensions.hpp",
        "atl/ds/detail/heterogeneous_key.hpp",
    )
    hash_names = (
        "flat_hash_map", "hash_table", "identity_hash", "hashable_integer",
        "hash_float_value", "hash_bytes", "hash_combine", "byte_hashable",
        "nothrow_hashable", "packable_hash_pair", "tuple_hash_argument_t", "tuple_hash_key_t",
        "hashed_heterogeneous_key_for", "hash_word", "hash_packed_elements",
        "forest_edge_hash",
    )
    for folder, file in (("top-tree", "basic"), ("subtree-link-cut-tree", "basic"),
                         ("link-cut-tree", "basic"), ("point-location", "quick"),
                         ("polygon-overlay", "quick"), ("euler-tour-tree", "basic"),
                         ("triangulation", "quick")):
        check(f"docs/examples/{folder}/{file}.cpp", hash_headers, hash_names)
    # Orders and primitive roots without the discrete-log tables, Pohlig-Hellman and CRT.
    order_headers = hash_headers + ("atl/nt/crt.hpp", "atl/nt/discrete_log.hpp")
    order_names = hash_names + ("bsgs_table", "pohlig_hellman", "discrete_log_reduced", "chinese_remainder")
    check("include/atl/nt/multiplicative_order.hpp", order_headers, order_names)
    check("docs/examples/discrete-log/order.cpp", order_headers, order_names,
          ("multiplicative_order", "primitive_root"))
    cluster_names = {
        "sum": ("sum", "sum_aggregate", "sum_path", "sum_tag", "sum_top_tree"),
        "extremes": ("extremes", "extremes_aggregate", "extremes_path", "extremes_tag", "extremes_top_tree"),
        "diameter": ("diameter", "diameter_value", "diameter_path", "diameter_point",
                     "diameter_span", "farthest_vertex", "diameter_top_tree"),
        "marked_distance": ("marked_distance", "marked_value", "marked_path", "marked_point",
                            "marked_distance_top_tree"),
    }
    for file, used in {"basic": ("extremes", "diameter"), "path": ("sum",),
                       "subtree": ("sum",), "diameter": ("diameter",)}.items():
        excluded = tuple(cluster for cluster in cluster_names if cluster not in used)
        # `sum` is also a field of the extremes algebra and of unrelated generic
        # aggregates. Qualify the set name and guard concrete types and aliases.
        names = tuple("top_clusters::sum" if name == "sum" else name
                      for cluster in excluded for name in cluster_names[cluster])
        check(f"docs/examples/top-tree/{file}.cpp",
              ("atl/ds/top_clusters.hpp",) + tuple(f"atl/ds/top_clusters/{cluster}.hpp" for cluster in excluded),
              names)
        check(f"docs/examples/top-tree/{file}.cpp", hash_headers, hash_names)
    check("include/atl/ds/top_tree_engine.hpp",
          ("atl/ds/top_clusters.hpp",) + tuple(f"atl/ds/top_clusters/{cluster}.hpp" for cluster in cluster_names),
          tuple("top_clusters::sum" if name == "sum" else name
                for names in cluster_names.values() for name in names))
    for folder in ("point-location", "polygon-overlay"):
        check(f"docs/examples/{folder}/quick.cpp",
              ("atl/utils/hash_extensions.hpp", "atl/geometry/predicates_floating.hpp"),
              ("hash_float_value", "hash_bytes", "hash_combine", "byte_hashable",
               "nothrow_hashable", "packable_hash_pair", "tuple_hash_argument_t", "tuple_hash_key_t",
               "adaptive_orientation", "adaptive_cross_sign"))
    # Audit every geometry example. The mixed-coordinate predicate demo is the
    # only one that needs adaptive floating kernels; calipers has its own demo.
    # Delaunay keeps its full header: its adaptive incircle filter is the fast
    # path for small integer coordinates.
    floating_headers = tuple(f"atl/geometry/{name}.hpp" for name in (
        "predicates_floating", "halfplane_floating",
        "halfplane_intersection_floating", "segment_intersections_floating",
        "convex_polygon_operations_floating"))
    floating_names = (
        "adaptive_orientation", "adaptive_cross_sign", "adaptive_cross_tail",
        "adaptive_incircle", "scale_expansion", "rounded_binary64",
        "expansion_sum", "expansion_product", "expansion_sign", "two_sum",
        "two_diff", "two_diff_tail", "two_product", "two_one_diff",
        "two_two_diff", "fast_two_sum",
        "floating_sweep_point", "sweep_filter", "sweep_expansion", "sweep_sign",
        "floating_sweep_line", "sweep_coordinate_in_bounds", "floating_point_location_kernel",
        "closest_expansion", "closest_floating", "closest_dyadic",
    )
    for name in ("circle", "convex_polygon_contains", "convex_polygon_tangents", "monotone_hull", "convex_polygon_operations"):
        check(f"include/atl/geometry/{name}_core.hpp", floating_headers, floating_names)
    for name in ("segment_intersections_core", "arrangement_core", "polygon_overlay_integral",
                 "point_location_integral", "angular_sort_core"):
        check(f"include/atl/geometry/{name}.hpp", floating_headers, floating_names)
    caliper_names = ("dual_support_view", "antipodal_view", "support_event", "antipodal_event")
    # Programs whose task is a calipers query; every other geometry example stays off these headers.
    caliper_examples = {"docs/examples/calipers/quick.cpp", "docs/examples/problems/convex-polygon-distance.cpp"}
    for example in sorted((ROOT / "docs/examples").rglob("*.cpp")):
        text = example.read_text(encoding="utf-8")
        if "atl/geometry/" not in text:
            continue
        relative = example.relative_to(ROOT).as_posix()
        if relative.startswith("docs/examples/delaunay/") or "atl/geometry/delaunay.hpp" in text:
            continue
        if relative != "docs/examples/geometry-primitives/quick.cpp":
            check(relative, floating_headers, floating_names)
        if relative not in caliper_examples:
            check(relative, ("atl/geometry/calipers.hpp", "atl/geometry/calipers_core.hpp"), caliper_names)
    check("docs/examples/link-cut-tree/basic.cpp",
          ("atl/ds/detail/forest_edge_registry.hpp", "atl/ds/detail/hash_table.hpp",
           "atl/ds/detail/hash_table_core.hpp",
           "atl/utils/hash_extensions.hpp"),
          ("forest_edge_hash", "hash_float_value", "hash_bytes"),
          ("initial_hash_seed", "hash_seed_value"))
    print("Narrow header include and name boundaries verified.")


if __name__ == "__main__":
    import sys
    try:
        main()
    except (SplitError, OSError) as error:
        print(f"Header split check failed: {error}", file=sys.stderr)
        sys.exit(1)
