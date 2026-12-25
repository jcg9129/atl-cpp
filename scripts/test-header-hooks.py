#!/usr/bin/env python3
"""Verify optional implementations fail during compilation, and work when included."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', required=True)
    parser.add_argument('--compiler-id', required=True)
    parser.add_argument('--build-dir', type=Path, required=True)
    args = parser.parse_args()
    args.build_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for key in ('double', 'std::string', 'std::string_view', 'int*',
                'std::pair<int,int>', 'std::tuple<int,double>',
                'std::vector<int>', 'std::array<int,2>'):
        cases.append(('atl/utils/hash_core.hpp', 'atl/utils/hash_extensions.hpp',
                      f'using key = {key}; int main() {{ (void)atl::hash<key>{{}}(key{{}}); }}'))
    for operation in ('os << m', 'is >> m'):
        cases.append(('atl/nt/mod_int_core.hpp', 'atl/nt/mod_int_io.hpp',
                      'int main() { atl::mod_int32<17> m; std::ostream os(nullptr); '
                      f'std::istream is(nullptr); {operation}; }}'))
    cases.append(('atl/nt/power_series_ntt.hpp', 'atl/nt/power_series_native.hpp',
                  '#include <atl/nt/mod_int_static.hpp>\n'
                  'int main() { using C = atl::mod_int32<1000000007>; '
                  '(void)atl::series_inverse(std::vector<C>{1, -1}, 129); }'))
    cases.append(('atl/nt/online_convolution_ntt.hpp', 'atl/nt/online_convolution_native.hpp',
                  '#include <atl/nt/mod_int_static.hpp>\n'
                  'int main() { using C = atl::mod_int32<1000000007>; '
                  'atl::online_convolution<C> product; (void)product.push(C(1), C(1)); }',
                  'atl/nt/power_series_native.hpp'))
    geometry_cases = (
        ('predicates_core', 'predicates', 'return atl::geometry::orientation(p,p,p);'),
        ('segment_core', 'segment', 'return atl::geometry::contains(atl::geometry::segment<double>{p,p},p);'),
        ('line_core', 'line', 'return int(atl::geometry::side_of(atl::geometry::line<double>{p,{1.,0.}},p));'),
        ('polygon_core', 'polygon', 'return int(atl::geometry::contains(points,p));'),
        ('convex_hull_core', 'convex_hull', '(void)atl::geometry::convex_hull(points);'),
        ('convex_layers_core', 'convex_layers', '(void)atl::geometry::convex_layers(points);'),
        ('calipers_core', 'calipers', '(void)atl::geometry::farthest_pair(points);'),
        ('circle_core', 'circle', 'return atl::geometry::exact{}.orientation(points[0],points[1],points[2]);'),
        ('ray_core', 'ray', '(void)atl::geometry::contains(atl::geometry::ray<double>{p,{1.,0.}},p);'),
        ('triangulation_core', 'triangulation', '(void)atl::geometry::triangulation_of(points);'),
        ('triangulation_integral', 'triangulation', '(void)atl::geometry::triangulation_of(points);'),
        ('convex_polygon_operations_core', 'convex_polygon_operations', '(void)atl::geometry::intersection_of_convex_polygons(points,points);'),
        ('convex_polygon_operations_core', 'convex_polygon_operations', '(void)atl::geometry::closest_points_between_convex_hulls(points,points);'),
        ('convex_polygon_contact_core', 'convex_polygon_contact',
         'auto d=atl::geometry::detail::difference_of(points,points,atl::geometry::exact{}); (void)atl::geometry::detail::overlap_of(d,atl::geometry::exact{});'),
        ('halfplane_core', 'halfplane', '(void)atl::geometry::halfplane<double>::left_of(p,points[1]);'),
        ('halfplane_intersection_core', 'halfplane_intersection',
         'std::array h{atl::geometry::halfplane<double>::at_most(1,0,1)}; (void)atl::geometry::halfplane_intersection(h);'),
    )
    for core, full, operation in geometry_cases:
        # Most policy layers fail in the shared exact-predicate hook, whose
        # diagnostic names predicates.hpp. The specialized kernels name their
        # owning umbrella. Accept only that documented diagnostic.
        diagnostic = ('halfplane_intersection' if core == 'halfplane_intersection_core' else
                      'halfplane' if core == 'halfplane_core' else
                      'convex_polygon_operations' if 'closest_points_between_convex_hulls' in operation else
                      'predicates')
        cases.append((f'atl/geometry/{core}.hpp', f'atl/geometry/{full}.hpp',
                      '#include <array>\nint main() { '
                      'atl::geometry::point<double> p{0.,0.}; '
                      'std::array points{p,atl::geometry::point{1.,0.},atl::geometry::point{0.,1.}}; '
                      + operation + ' }', f'atl/geometry/{diagnostic}.hpp'))
    for operation in (
            'atl::geometry::point_location index(arr, segments); (void)index.location_of(p);',
            '(void)atl::geometry::locations_of(arr, segments, std::array{p});'):
        cases.append(('atl/geometry/point_location_integral.hpp', 'atl/geometry/point_location.hpp',
                      '#include <array>\nint main() { '
                      'atl::geometry::arrangement arr; atl::geometry::point<double> p{0.,0.}; '
                      'std::array segments{atl::geometry::segment<double>{p,p}}; '
                      + operation + ' }'))
    kernel_cases = (
        ('segment_intersections_core', 'segment_intersections',
         'atl::geometry::detail::segment_sweep<T> sweep(segments); (void)sweep.advance();'),
        ('arrangement_core', 'arrangement', '(void)atl::geometry::arrangement_of(segments);'),
        ('polygon_overlay_integral', 'polygon_overlay', '(void)atl::geometry::overlay_of(points,points);'),
        ('point_location_integral', 'point_location',
         'atl::geometry::arrangement arr; atl::geometry::point_location index(arr,segments); (void)index.location_of(points[0]);'),
        ('point_location_integral', 'point_location',
         'atl::geometry::arrangement arr; (void)atl::geometry::locations_of(arr,segments,points);'),
        ('convex_polygon_operations_core', 'convex_polygon_operations',
         '(void)atl::geometry::closest_points_between_convex_hulls(points,points);'),
    )
    cases.append(('atl/geometry/circle_core.hpp', 'atl/geometry/circle.hpp',
                  'int main() { '
                  '(void)atl::geometry::circumcircle(atl::geometry::point{0.,0.}, '
                  'atl::geometry::point{6.,0.}, atl::geometry::point{0.,8.}); }'))
    cases.append(('atl/geometry/circle_core.hpp', 'atl/geometry/circle.hpp',
                  '#include <array>\nint main() { '
                  'std::array points{atl::geometry::point{0.,0.}, '
                  'atl::geometry::point{6.,0.}, atl::geometry::point{0.,8.}}; '
                  '(void)atl::geometry::intersection_area(atl::geometry::circle<double>{{0.,0.},2.}, points); }'))
    with tempfile.TemporaryDirectory(dir=args.build_dir) as directory:
        scratch = Path(directory)
        env = dict(os.environ, TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
        for index, case in enumerate(cases):
            core, extension, body = case[:3]
            diagnostic = case[3] if len(case) == 4 else extension
            for full in (False, True):
                source = scratch / f'case-{index}.cpp'
                source.write_text(f'#include <{core}>\n' +
                                  (f'#include <{extension}>\n' if full else '') + body)
                if args.compiler_id == 'MSVC':
                    options = ['/nologo', '/std:c++latest', '/Zs', '/I' + str(ROOT / 'include')]
                else:
                    options = ['-std=c++23', '-fsyntax-only', '-I' + str(ROOT / 'include')]
                result = subprocess.run([args.compiler, *options, str(source)], env=env,
                                        capture_output=True, text=True, timeout=60)
                output = result.stdout + result.stderr
                if full and result.returncode != 0:
                    parser.exit(1, f'Extension case {index} failed:\n{output}')
                if not full and (result.returncode == 0 or f'Include <{diagnostic}>' not in output):
                    parser.exit(1, f'Core case {index} did not give its compile-time include diagnostic:\n{output}')
        for core, full, operation in kernel_cases:
            diagnostic = full if core == 'convex_polygon_operations_core' else 'segment_intersections'
            core_include = f'#include <atl/geometry/{core}.hpp>\n'
            full_include = f'#include <atl/geometry/{full}.hpp>\n'
            def sweep_body(scalar, name):
                return (f'int {name}() {{ using T = {scalar}; '
                        'using P = atl::geometry::point<T>; using S = atl::geometry::segment<T>; '
                        'std::array points{P{0,0},P{2,0},P{0,2}}; '
                        'std::array segments{S{points[0],points[1]},S{points[1],points[2]}}; '
                        + operation + ' return 0; }\n')
            integral = sweep_body('atl::int64', 'integral_check')
            floating = sweep_body('double', 'floating_check')
            sources = (
                (core_include + integral, True),
                (core_include + floating, False),
                (core_include + '#include <atl/geometry/predicates_floating.hpp>\n' + floating, False),
                (core_include + integral + full_include + floating, True),
                (full_include + core_include + integral + floating, True),
                (full_include + floating, True),
            )
            if core == 'point_location_integral':
                sources += ((core_include + '#include <atl/geometry/segment_intersections_floating.hpp>\n' + floating, False),)
            diagnostic = ('point_location' if core == 'point_location_integral' else
                          full if core == 'convex_polygon_operations_core' else 'segment_intersections')
            for index, (body, succeeds) in enumerate(sources):
                source = scratch / f'{core}-{index}.cpp'
                source.write_text('#include <array>\n' + body)
                if args.compiler_id == 'MSVC':
                    options = ['/nologo', '/std:c++latest', '/Zs', '/DATL_ASSERT', '/I' + str(ROOT / 'include')]
                else:
                    options = ['-std=c++23', '-fsyntax-only', '-DATL_ASSERT', '-I' + str(ROOT / 'include')]
                result = subprocess.run([args.compiler, *options, str(source)], env=env,
                                        capture_output=True, text=True, timeout=60)
                output = result.stdout + result.stderr
                if succeeds and result.returncode != 0:
                    parser.exit(1, f'Kernel case {core}/{index} failed:\n{output}')
                if not succeeds and (result.returncode == 0 or
                                     f'Include <atl/geometry/{diagnostic}.hpp>' not in output):
                    parser.exit(1, f'Kernel case {core}/{index} did not give its include diagnostic:\n{output}')
        core = 'atl/geometry/circle_core.hpp'
        extension = 'atl/geometry/circle.hpp'
        # The integral API works through core alone and every include order.
        for headers in ((core,), (core, extension), (extension, core), (extension,)):
            source = scratch / 'integral-circumcircle.cpp'
            source.write_text(''.join(f'#include <{header}>\n' for header in headers) +
                              'int main() { '
                              'auto check = []<typename T>() { '
                              'auto c = atl::geometry::circumcircle(atl::geometry::point<T>{0,0}, '
                              'atl::geometry::point<T>{6,0}, atl::geometry::point<T>{0,8}); '
                              'return c.center == atl::geometry::point<double>{3,4} '
                              '&& c.radius >= 5 && c.radius - 5 <= 0x1p-47; }; '
                              'return check.operator()<atl::int32>() && check.operator()<atl::int64>() ? 0 : 1; }')
            executable = scratch / 'integral-circumcircle.exe'
            if args.compiler_id == 'MSVC':
                options = ['/nologo', '/std:c++latest', '/I' + str(ROOT / 'include'),
                           f'/Fe:{executable}', f'/Fo:{scratch}/']
            else:
                options = ['-std=c++23', '-I' + str(ROOT / 'include'), '-o', str(executable)]
            result = subprocess.run([args.compiler, *options, str(source)], cwd=scratch, env=env,
                                    capture_output=True, text=True, timeout=60)
            if result.returncode != 0:
                parser.exit(1, f'Integral circumcircle includes {headers} failed:\n{result.stdout}{result.stderr}')
            subprocess.run([str(executable)], check=True, timeout=60, cwd=scratch, env=env)
        # Disk area also keeps its floating expansion hook out of the core,
        # even if a different umbrella has already installed exact predicates.
        area_body = ('#include <array>\nint main() { '
                     'auto check = []<typename T>() { '
                     'using P=atl::geometry::point<T>; '
                     'std::array points{P{-1073741824,-1}, P{1073741824,-1}, '
                     'P{1073741824,1}, P{-1073741824,1}}; '
                     'double area=atl::geometry::intersection_area(atl::geometry::circle<T>{{0,0},2},points); '
                     'return std::abs(area-(2*std::sqrt(3.)+8*std::asin(.5))) < 1e-12; }; '
                     'return check.operator()<SCALAR>() ? 0 : 1; }')
        for scalar in ('atl::int32', 'atl::int64', 'double'):
            orders = ((core,), (core, extension), (extension, core), (extension,))
            if scalar == 'double':
                orders += ((core, 'atl/geometry/predicates_floating.hpp'),)
            for index, headers in enumerate(orders):
                succeeds = scalar != 'double' or extension in headers
                source = scratch / f'disk-area-{index}.cpp'
                source.write_text(''.join(f'#include <{header}>\n' for header in headers) +
                                  area_body.replace('SCALAR', scalar))
                executable = scratch / 'disk-area.exe'
                if args.compiler_id == 'MSVC':
                    options = ['/nologo', '/std:c++latest', '/I' + str(ROOT / 'include')]
                    options += [f'/Fe:{executable}', f'/Fo:{scratch}/'] if succeeds else ['/Zs']
                else:
                    options = ['-std=c++23', '-I' + str(ROOT / 'include')]
                    options += ['-o', str(executable)] if succeeds else ['-fsyntax-only']
                result = subprocess.run([args.compiler, *options, str(source)], cwd=scratch, env=env,
                                        capture_output=True, text=True, timeout=60)
                output = result.stdout + result.stderr
                if succeeds:
                    if result.returncode != 0:
                        parser.exit(1, f'Disk area {scalar} includes {headers} failed:\n{output}')
                    subprocess.run([str(executable)], check=True, timeout=60, cwd=scratch, env=env)
                elif result.returncode == 0 or f'Include <{extension}>' not in output:
                    parser.exit(1, f'Disk area core did not give its include diagnostic:\n{output}')
        core = 'atl/nt/series_composition_ntt_core.hpp'
        extension = 'atl/nt/series_composition_ntt.hpp'
        for modulus in (7, 65537):
            body = ('#include <atl/nt/mod_int_static.hpp>\n'
                    'int main() { '
                    f'using C = atl::mod_int32<{modulus}>; '
                    'static_assert(C::mod() < atl::maximum_series_length); '
                    'for (std::size_t n : {0u, 1u, 5u, 7u, 8u, 19u}) { '
                    'auto g = atl::series_compositional_inverse(std::vector<C>{0, 1, 1}, n); '
                    'if (g.size() != n) return 1; '
                    'auto composed = g; '
                    'for (std::size_t i = 0; i < n; ++i) '
                    'for (std::size_t j = 0; j < n - i; ++j) composed[i+j] += g[i]*g[j]; '
                    'for (std::size_t i = 0; i < n; ++i) '
                    'if (composed[i] != C(i == 1 ? 1 : 0)) return 2; '
                    '} }')
            for headers in ((core,), (core, extension), (extension, core), (extension,)):
                source = scratch / 'composition-inverse.cpp'
                source.write_text(''.join(f'#include <{header}>\n' for header in headers) + body)
                executable = scratch / 'composition-inverse.exe'
                full = extension in headers
                if args.compiler_id == 'MSVC':
                    options = ['/nologo', '/std:c++latest', '/I' + str(ROOT / 'include')]
                    options += [f'/Fe:{executable}', f'/Fo:{scratch}/'] if full else ['/Zs']
                else:
                    options = ['-std=c++23', '-I' + str(ROOT / 'include')]
                    options += ['-o', str(executable)] if full else ['-fsyntax-only']
                result = subprocess.run([args.compiler, *options, str(source)], cwd=scratch, env=env,
                                        capture_output=True, text=True, timeout=60)
                output = result.stdout + result.stderr
                if full:
                    if result.returncode != 0:
                        parser.exit(1, f'Composition inverse includes {headers} failed:\n{output}')
                    subprocess.run([str(executable)], check=True, timeout=60, cwd=scratch, env=env)
                elif result.returncode == 0 or f'Include <{extension}>' not in output:
                    parser.exit(1, f'Composition inverse core did not give its include diagnostic:\n{output}')
    print(f'Header hooks: {len(cases) + 4} core failures, {len(cases)} extension successes, '
          f'{2 * len(kernel_cases) + 2} kernel/location core failures, {4 * len(kernel_cases)} kernel/location successes '
          '(integral-only, both include orders and full-only), '
          '4 integral circumcircle, 11 disk area and 6 composition inverse executions '
          '(both include orders and full-only) verified.')


if __name__ == '__main__':
    main()
