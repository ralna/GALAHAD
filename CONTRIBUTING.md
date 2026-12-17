# Contributing to GALAHAD

Thank you for your interest in GALAHAD. This page explains how to build
and test the library, how to run the consistency checks that CI applies
to every pull request, and which files must change together when you add
a package or a control parameter.

Bug reports and suggestions are welcome as
[issues](https://github.com/ralna/GALAHAD/issues). For code changes,
please open a pull request against `master`, one topic per pull request.

## Building and testing

GALAHAD is built with [Meson](https://mesonbuild.com). From the top of
the source tree:

```bash
meson setup builddir -Dtests=true
meson compile -C builddir
meson test -C builddir
```

`doc/README.meson` lists all the options. Those most useful during
development are:

| option | effect |
|---|---|
| `-Dsingle=true -Ddouble=true -Dquadruple=true` | precisions to build (each source is compiled in all of them) |
| `-Dint64=true` | 64-bit integers |
| `-Dciface=true`, `-Dpythoniface=true` | C and Python interfaces |
| `-Db_sanitize=address` | AddressSanitizer |
| `-Dbuildtype=debug` | no optimization, with debugging symbols |
| `-Dlibcutest_path=... -Dlibcutest_modules=...` | link with [CUTEst](https://github.com/ralna/CUTEst) to run the SIF tests |

On macOS the default C compiler, Apple clang, does not support OpenMP;
use the Homebrew compilers, for example
`CC=gcc-15 FC=gfortran-15 meson setup builddir ...`, or configure with
`-Dopenmp=false`.

### Selecting tests

Every test belongs to suites named after its package, its precision and
its language, so for example

```bash
meson test -C builddir --suite cqp
meson test -C builddir --suite double --suite fortran
meson test -C builddir --suite C
meson test -C builddir --suite sif     # needs CUTEst
```

### Test environment

The tests need three environment variables, which `meson test` sets
through a default test setup:

- `GALAHAD`, the root of the source tree (some tests read files from
  `examples/`);
- `OMP_CANCELLATION=TRUE` and `OMP_PROC_BIND=TRUE`, required by the
  SSIDS linear solver, which is selected by default.

If you run a test executable directly, rather than through
`meson test`, export them yourself.

For runs with AddressSanitizer, suppress the known leaks in external
libraries with

```bash
export LSAN_OPTIONS=suppressions=$PWD/.github/lsan_suppressions.txt
```

### What CI runs

CI builds and tests GALAHAD in several configurations; before opening a
pull request it is worth reproducing those that your change could
affect:

- the default build, and the build with `-Dint64=true`;
- all three precisions (quadruple precision often exposes tolerances
  that are too tight);
- AddressSanitizer, for anything that allocates or frees memory;
- the different linear solvers (`.github/workflows/meson.yml` shows
  the matrix in its sanitizers job), since not every solver offers every feature: for
  example, PaStiX and MUMPS cannot return the pivots or the block
  diagonal of their factors;
- the C interface under gfortran 14 as well as 15.

## Consistency checks

GALAHAD has Fortran, C, Python, Julia and Matlab layers that must agree.
CI checks this with Julia scripts in `.github/julia/`; each runs from
the top of the source tree with a plain Julia installation:

```bash
julia .github/julia/check_files.jl       # sources, headers and tests registered in meson
julia .github/julia/check_headers.jl     # C headers included where they should be
julia .github/julia/check_structures.jl  # C structs match the Fortran C-interface types
julia .github/julia/check_symbols.jl     # symbols exported by the libraries
julia .github/julia/check_modules.jl     # no Fortran module built into two libraries
julia .github/julia/check_copies.jl      # C <--> Fortran copy routines cover every component
julia .github/julia/check_demuxers.jl    # the SIF and QPLIB demuxers
julia .github/julia/check_macros.jl      # the macro headers used for the precisions
```

The C headers `include/galahad_c_{common,single,double,quadruple}.h`
and the Julia wrappers in `GALAHAD.jl/src/wrappers/` are generated from
the package headers `include/galahad_<pkg>.h` by
`GALAHAD.jl/gen/wrapper.jl`; see `GALAHAD.jl/gen/README.md`. Regenerate
them rather than editing them by hand.

## Code conventions

- The first line of each source file is
  `! THIS VERSION: GALAHAD x.y - YYYY-MM-DD AT HH:MM GMT.`
  Update the date and time when you change a file, and set the version
  to that of the next release.
- Fortran sources are written once and compiled in every precision
  through `#include "galahad_modules.h"`. Use the kinds `rp_` and `ip_`
  (`rpc_` and `ipc_` in the C interfaces), literals such as `1.0_rp_`
  and `1_ip_`, and the macros `REAL_32`, `REAL_128` and `INTEGER_64`
  for precision-dependent code. Never hard-code kinds.
- Keywords and intrinsics are in upper case, variables in lower case;
  lines are at most 80 columns, with continuation `&` in column 80.
  Match the style of the surrounding code.
- Tolerances should be relative to `EPSILON( 1.0_rp_ )` and to the size
  of the data, not absolute.
- Errors are reported through `inform%status`, using the values in
  `GALAHAD_SYMBOLS`. Check the status of every call before using its
  results.
- Deallocate everything that was allocated, in the package's
  `*_terminate` routine, including the components of sub-solver data
  structures.
- Tests for a package `pack` go in `src/pack/packt.F90` (and
  `packti.F90` for the simplified interface), not in new test programs.
  For nonlinear problems, test that the optimality conditions hold to
  the requested accuracy rather than comparing with a particular
  solution: different options may legitimately find different local
  minimizers.

## Adding a package

Copy a similar existing package and follow `doc/README.new_package`
(see also `doc/README.contrib`). In outline, a package `pack` needs:

- `src/pack/pack.F90`, the module `GALAHAD_PACK_precision`, with
  control, inform and data types, `PACK_initialize`, `PACK_solve` (or
  similar), `PACK_terminate`, `PACK_read_specfile` and, for the C and
  other interfaces, the full-data routines;
- tests `src/pack/packt.F90` (and `packti.F90`), an example `packs.f90`
  for the documentation, and `src/pack/PACK.template`, the commented
  specfile listing every control with its default;
- `src/pack/meson.build`, registering the sources and tests, and a line
  in `src/README.packages`;
- the C interface `src/pack/C/pack_ciface.F90`,
  `include/galahad_pack.h` and the C tests `src/pack/C/packt.c` and
  `packtf.c`;
- the Python interface `src/pack/Python/pack_pyiface.c` with its tests;
- the Julia wrapper (generated) and its test;
- documentation: `doc/src/pack.tex` (Fortran) and the C, Python and
  Julia pages under `doc/C/`, `doc/Python/` and `doc/Julia/`.

## Adding or changing a control parameter

A control parameter appears in many places, which must stay consistent.
In the C interface type and the C struct, the order of the fields must be
identical. Update:

- the Fortran type (default value and comment), `PACK_read_specfile`
  (keyword and the default listing in its comment), and
  `doc/src/pack.tex`;
- `src/pack/PACK.template`, which mirrors the specification comment
  block in `pack.F90`;
- C: `src/pack/C/pack_ciface.F90`, `include/galahad_pack.h`, the
  generated `include/galahad_c_{single,double,quadruple}.h`, and
  `doc/C/rst-dir/struct_pack_control_type.rst`;
- Python: `src/pack/Python/pack_pyiface.c` and `doc/Python/pack.rst`;
- Julia: the generated `GALAHAD.jl/src/wrappers/pack.jl` and
  `doc/Julia/rst-dir/struct_pack_control_type.rst`;
- Matlab: `src/matlab/galahad_pack_matlab_types.F90`.

The consistency checks above catch many, but not all, omissions.
