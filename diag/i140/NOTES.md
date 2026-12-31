# Issue 140: one-shot MSVC x64 reduction

This directory is an experiment, not a library fix. Dispatch **Diagnose issue
140** (`.github/workflows/diag-i140.yml`) on the branch containing these files.
It builds 17 small executables, then launches each separately with allocation
1 failing, allocation 2 failing, and no injected failure. The x64 and x86 matrix
entries use MSVC toolset 14.44 on `windows-2025`. Nothing runs on push or PR.

## Findings from the current source

Line references below refer to the unchanged repository files in this checkout.

* `tests/ordered_map_fuzz_support.hpp:30` constructs each allocating string as
  `to_string(number) + string(48, 'x')`. `allocations()` starts at line 527;
  its model stores keys `value(0..3)` and payloads `value(100..103)` for the
  four-entry case. The insertion key is `value(9000)` and the operation-0
  payload is `value(777)` (lines 543–544). Operation 4 at line 558 copies
  `values.at(old.begin()->first)` into the second by-value parameter. The x64
  skip is at line 546. After an exception, the callback checks ordering and
  contents, retries on the same map, and clears/reuses it (lines 574–587).
* Both public overloads are **constrained member templates**, despite both
  parameters being by value:
  `template<typename V = Value> requires(has_value && same_as<V, Value>)`
  `bool insert(Key key, type_identity_t<V> value)`.
  There is no `emplace` or forwarding `insert` wrapper in either selected path.
* `include/atl/ds/btree_map.hpp:928` calls
  `insert_prepared(descend(key), key, value, false)`. `insert_prepared` takes
  the two already-constructed parameters by reference (line 425). Pool growth
  precedes moves at lines 441–445, then entries are moved into node storage
  (lines 449–455). `at` at line 910 is const, calls `find` (line 902), and
  returns a const reference to the stored payload. `locate` at line 328 only
  searches. These lookups neither copy strings nor allocate for this tier.
* `include/atl/ds/splay_map.hpp:898` searches with `splay_exact(key)`, then
  calls `pool_->make(move(key), move(value))`. `make` takes another pair of
  values (line 371); `slot<Value>` is `Value` for this map tier (line 62).
  It appends/reuses a node and moves the strings into its payload. `at` at
  line 956 calls `splay_exact(as_lookup(k))`, then returns a const reference
  to the existing pool value. The search at line 557 forwards a probe through
  `descend` at line 544. For the plain string tier it changes tree links and
  counts, without relocating payloads or growing the pool. Both maps pass a
  string lookup key through `as_lookup` by reference; the constraints are in
  `include/atl/ds/detail/heterogeneous_key.hpp:36`.
* `tests/fuzz_support.hpp:140` recreates the map before arming injection.
  At line 144, `allocation_sweep` calls
  `audit_allocations::fails_after(permitted, [&] { invoke(operation, state); })`.
  `permitted` is **zero based**: 0 fails allocation 1, 1 fails allocation 2.
  Its check callback at line 145 runs only after the exception is caught and
  injection disabled. Catch2's `INFO` and the model checks are outside the
  injected operation.
* `tests/audit_allocation_failure.hpp:13` forwards the operation inside a
  try/catch and resets a thread-local counter on every exit. Its out-of-line
  scalar `operator new` at line 36 decrements that counter, disables injection
  before throwing `bad_alloc`, and otherwise uses `malloc`. Deletes use
  `free`; array, sized and nothrow forms are paired at lines 47–73. The strings
  here do not require over-aligned allocation; the minimal replacement mirrors
  these forms. Neither replacement is a general allocator audit for arbitrary
  over-aligned types, concurrent operations, or new-handler behavior.

I found no source-level atl cause that explains a fault during the two argument
copies. In particular, `insert` cannot begin until its parameters are
constructed; subsequent pool growth cannot invalidate a source reference while
those copies are being made. Splay's lookup does mutate the tree before the
call, so unchanged **contents** rather than unchanged tree shape is the relevant
guarantee. This reading is evidence for reducing argument cleanup, not proof of
a compiler defect. An atl-only failure could still be earlier corruption,
optimizer sensitivity to the surrounding body, or an allocator/runtime issue.

## Variants

Each row is a separate executable; the three allocation settings are also
separate processes. All programs print their variant, compiler/pointer details,
injection point, catch/check progress, and finally `OK` after container teardown.
No Catch2 or existing fuzz header is included. `ATL_ASSERT` matches the tests.

| Executable(s) | What it isolates |
| --- | --- |
| `v1_free` | Non-inline free function taking two strings, source returned by a non-inline reference accessor on a holder. |
| `v1_member` | Same reference source and non-inline by-value call, now a member of a class template. |
| `v1_std_map` | Same free function; a non-inline accessor returns a reference to a `std::map` element. |
| `v2_btree_shape` | No atl: exact `V = Value`, `type_identity_t<V>`, and `requires` shape; templated const `at`/`find`, then reference parameters in `insert_prepared`. |
| `v2_splay_shape` | No atl: same public insert signature, non-const templated `at`, forwarded lookup probe and moved by-value parameters into a pool-shaped `make`. |
| `v3_{btree,splay}` | Four entries populated by `insert` from an independently built model, then the exact operation-4 call with `old.begin()->first`, inside the sweep-shaped `std::invoke`/forwarding wrapper. |
| `v3_{btree,splay}_payload` | Operation 0: `insert(key, payload)`, two external lvalue copies, no stored-element lookup in the call. |
| `v3_{btree,splay}_audit` | Operation 4 using the unchanged test allocator **and** its actual `fails_after` helper, without allocation tracing. Tests whether minimal-hook logging or replacement differences matter. |
| `v4_{btree,splay}_local` | `auto v = current.at(k); current.insert(key, move(v));` inside the armed operation. Separates the allocating copy into its own full expression. |
| `v4_{btree,splay}_temporary` | `current.insert(key, string(current.at(k)))`. Explicit prvalue, still in the same full expression; C++17 guaranteed elision can construct the parameter directly. |
| `v4_{btree,splay}_reference` | Prebind `auto const &v = current.at(k); current.insert(key, v);`. Removes lookup execution from the argument expression while retaining a stored-element copy and two by-value copies. |

The V2 skeletons retain signatures and relevant reference/move/forwarding layers,
not tree algorithms or storage layout. Their lookup constraint is reduced to
same-type/convertible keys, sufficient for the exact `std::string` instantiation.
Their insert bodies validate arguments without changing storage. Forwarding
around insertion comes from the operation wrapper, as in the real sweep, not
from an invented public forwarding overload. V1 marks callee entry explicitly;
V2 does too and retains normal inline eligibility. A failing argument copy must
not enter either callee. V3/V4 check full map contents, retry, and clear/reuse
with injection disabled, matching the sweep's recovery sequence.

The minimal hook prints allocation size, successful pointers and deleted
pointers while armed. It uses C stdio only, with stdout unbuffered before any
operation. It resets the failure counter before throwing, as the original hook
does. The two copies should be two 64-byte allocations on the reported MSVC
configuration; sizes and evaluation order are observations, not portable test
assertions. On MSVC's reported right-to-left order, failure 1 is the value copy;
failure 2 is the key copy, with the value parameter already constructed.
Other compilers may choose another order. The local-copy form fixes the first
copy to be the value irrespective of argument evaluation order.

## Build modes and running

The workflow uses the checkout SHA and `ci-msvc-env.ps1` invocation from the
existing `msvc` job. No caches, downloads, artifacts or other workflows are
involved. It uses standalone Ninja builds and `--parallel 1`. Each architecture
builds these three modes sequentially:

| Build directory suffix | Flags of interest |
| --- | --- |
| `release` | Normal CMake Release `/O2 /Ob2 /DNDEBUG`, `/EHsc`. |
| `release-od` | Release CRT and defines retained, `/Od /Ob0 /DNDEBUG`, `/EHsc`. Avoids conflating optimization with Debug iterator/CRT allocations. |
| `release-ehs` | Normal Release optimization, `/EHs`; CMake's default `/EHsc` is removed first, so `/EHc` is absent. |

All inherit the repository's `/W4 /WX /permissive- /Zc:__cplusplus
/Zc:preprocessor /utf-8`, `_CRT_SECURE_NO_WARNINGS` and `/std:c++latest` (the
MSVC preset's C++23 spelling). CMake selects the normal dynamic CRT. There is
no compiler launcher or IPO. Build failures mark the CI step failed, while the
loop still attempts the runner and later configurations. Program failures are
results and do not mark the job failed. There are 153 process launches per
architecture (17 programs x 3 failure settings x 3 build modes); normally they
finish in seconds, leaving builds as the main cost. Each launch is limited to
60 seconds and the job to 30 minutes; many timeouts could exhaust that budget.

From the repository root, a local equivalent is:

```bash
cmake -S diag/i140 -B diag/i140/build/local -G Ninja \
  -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE='-O2 -DNDEBUG'
cmake --build diag/i140/build/local --parallel 1
bash diag/i140/run.sh diag/i140/build/local
# One source can also be compiled directly (defaults: B-tree, operation 4):
g++ -std=c++23 -O2 -I include diag/i140/v3_atl.cpp \
  -o diag/i140/build/v3-direct
timeout 60 diag/i140/build/v3-direct 2
```

Every executable accepts `0`, `1`, or `2`; with no argument it defaults to `2`.
Here `0` means **no failure injection**, not the sweep's zero-based index. Run
`run.sh BUILD_DIR Debug` for a separately configured Debug build, or supply a
different configuration for a multi-config generator. CMake writes an explicit
`programs-CONFIG.tsv` manifest including paths with the correct `.exe` suffix.

`run.sh` uses Python's native `subprocess` timeout rather than an MSYS shell's
wait status, so the Windows exception code survives. The summary gives raw
exit code, signed 32-bit Windows exit code, and hex: `0xC0000005` is
`-1073741819`. POSIX negative exits are reported as signals. Missing binaries
and timeouts get their own rows and later rows still run. Windows error dialogs
are disabled for child processes. The runner always exits 0; inspect the
summary and per-program `OK` markers. `I140_TIMEOUT_SECONDS` can shorten the
timeout for testing the runner itself (CI leaves it at 60).

## Interpreting the CI results

* A V1 or V2 crash on x64, with matching x86 successes, reproduces the problem
  without atl tree storage. Reduce the earliest failing executable as a compiler
  or standard-library/runtime report. The custom global allocator is still in
  these reductions, so this alone does not distinguish code generation from
  the MSVC STL/runtime or allocator interaction.
* A trace that shows the second allocation throwing, then crashes before the
  catch/check marker and without callee entry in V1/V2, localizes the fault to
  argument construction or unwinding. Match the previously allocated pointer
  against the delete trace. A malformed/duplicate delete is valuable evidence,
  though tracing can itself perturb generated code.
* If only V3/V4 fail, compare B-tree to splay, operation 0, and the prebound
  reference form. Failure after a successful call or during content verification
  or teardown suggests a different phase from the reported pre-callback fault.
  A library-specific failure needs further investigation before blaming MSVC.
* Original fails but local succeeds: points toward cleanup ownership of
  argument temporaries. Explicit temporary success narrows the syntactic trigger,
  but does not change the full-expression boundary. Reference success implicates
  lookup-in-argument code generation or lookup side effects. These are clues,
  not fixes or proof of a particular destructor being wrong.
* `/Od` or `/EHs` changing the outcome is evidence of optimization/EH sensitivity,
  not proof that atl is correct. `/EHs` changes assumptions about C-linkage calls
  throwing and must remain an experiment, not a proposed project flag change.
* If only `_audit` fails, compare the original counter/helper and generated code
  with the traced hook; if only the traced hook fails, investigate instrumentation.
  If both hooks reproduce the same fault, a logging-only explanation is weaker.
* If every row passes, the reduction did not preserve the trigger. Revisit the
  original runtime switch, Catch2 context, and surrounding instantiated code;
  this experiment does not remove the existing skip or establish resolution.

## Verification and next action

Verified locally on 2026-12-31 with GCC 15.2.0 and Clang 22.1.8, C++23, `-O2`,
`-Wall -Wextra -Werror`, and single-threaded builds: all 17 programs compiled
and all 51 invocations per compiler exited 0 with final `OK`. Each binary was
run under `timeout 60`. The GCC run through `run.sh` also reported 51/51 passes.
Logs are under `diag/i140/build/{gcc-release,clang-release}` (ignored build
output). These results do not establish the outcome on MSVC.

Runner checks covered a nonzero exit, signal, missing executable, timeout, and
successful execution after all four; the runner continued and exited 0. A
simulated native Windows return-code check preserved both unsigned 3221225477
and signed -1073741819 as `0xC0000005`. Logs for those checks are under
`diag/i140/build/runner-check`. Shell syntax/ShellCheck and the workflow's YAML
structure, trigger, permissions, architectures and checkout pin were checked.

MSVC is unavailable in this environment, so the Windows behavior remains
unverified. The next action is for a maintainer to dispatch the new workflow
on this branch and compare the x64/x86 summary tables and the last
allocation/catch markers for each failure. All work is uncommitted; no library
header or existing test has been changed. No jobs are left running at handoff.
