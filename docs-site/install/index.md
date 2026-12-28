# Getting GALAHAD

## Precompiled libraries and executables

Precompiled GALAHAD libraries and executables are attached to every
[release](https://github.com/ralna/GALAHAD/releases/latest/) for Linux
(x64 and aarch64), macOS (x64 and aarch64) and Windows (x64).

On some platforms the dynamic linker needs to know where to find the
libraries at run time. Add the directory you extracted them to to:

- `LD_LIBRARY_PATH` on Linux;
- `DYLD_LIBRARY_PATH` or `DYLD_FALLBACK_LIBRARY_PATH` on macOS;
- `PATH` on Windows.

On every platform, `PATH` must include the directory of the executables.

!!! tip "HSL linear solvers"

    The precompiled libraries include MUMPS. To use the HSL solvers, replace
    the dummy shared libraries `libhsl_subset` and `libhsl_subset_64` shipped
    with GALAHAD with those from the precompiled
    [libHSL](https://licences.stfc.ac.uk/products/Software/HSL/LibHSL). This
    needs GALAHAD 5.6.0 or later and libHSL 2026.8.4 or later.

## Python

Precompiled wheels for Linux, macOS (Intel and Apple silicon) and Windows
are on [PyPI](https://pypi.org/project/galahad-optrove/):

```bash
pip install galahad-optrove
```

See the [Python interface](../interfaces/python.md) for more.

## Julia

`GALAHAD.jl` ships precompiled binaries for most platforms:

```julia
julia> ]
pkg> add GALAHAD
pkg> test GALAHAD
```

See the [Julia interface](../interfaces/julia.md) for more.

## From source

GALAHAD is built with the [Meson build system](https://mesonbuild.com). Run
these commands from the top of the source tree:

```bash
meson setup builddir -Dtests=true
meson compile -C builddir
meson install -C builddir
meson test -C builddir
```

The interfaces are switched on with Meson options:

| Interface | Option | Test suite |
|---|---|---|
| C | `-Dciface=true` (the default) | `meson test -C builddir --suite=C` |
| Python | `-Dpythoniface=true -Dpython.install_env=auto` | `meson test -C builddir --suite=Python` |

[Building with Meson](meson.md) covers every option: precisions, 64-bit
integers, compilers, sanitizers and the paths to optional libraries. The
full list is in
[`meson_options.txt`](https://github.com/ralna/GALAHAD/blob/master/meson_options.txt).

!!! warning "OpenMP settings"

    GALAHAD's default sparse linear solver, SLBLT, uses OpenMP tasks. Set
    these variables before running programs that use it:

    ```bash
    export OMP_CANCELLATION=TRUE
    export OMP_PROC_BIND=TRUE
    ```

### BLAS and LAPACK

By default GALAHAD builds with [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS)
if Meson can find it. Otherwise, pass its location with the `libblas_path`
and `liblapack_path` options. Vendor libraries such as
[Intel MKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html)
and [AMD AOCL](https://www.amd.com/en/developer/aocl/dense.html) can be used
instead.

### Sparse linear solvers

GALAHAD uses its own SLBLT package by default. It can also use:

- [HSL](https://licences.stfc.ac.uk/products/Software/HSL/LibHSL)
- [MUMPS](https://mumps-solver.org/index.php)
- [UMFPACK](https://people.engr.tamu.edu/davis/suitesparse.html)
- [PARDISO](https://panua.ch/pardiso/)
- [PaStiX](https://solverstack.gitlabpages.inria.fr/pastix/)

[Building with Meson](meson.md) explains how to tell Meson where to find
them.

### CUTEst test problems

GALAHAD can solve problems from the
[CUTEst test collection](https://github.com/ralna/CUTEst). For example, to
link with double-precision CUTEst:

```bash
meson setup builddir -Dlibcutest_path=/path/to/CUTEst/lib \
                     -Dlibcutest_modules=/path/to/CUTEst/modules \
                     -Dsingle=false
meson compile -C builddir
meson install -C builddir
```

Single- and quadruple-precision CUTEst can be linked in the same way. Only
the shared libraries of CUTEst are supported; see the
[CUTEst instructions](https://github.com/ralna/CUTEst?tab=readme-ov-file#new-approach-with-shared-libraries-and-trampolines)
for how to build them.

## With make, as part of Optrove

GALAHAD can also be installed with `make`, together with
[CUTEst](https://github.com/ralna/CUTEst),
[SIFDecode](https://github.com/ralna/SIFDecode) and
[ARCHDefs](https://github.com/ralna/ARCHDefs). This route provides scripts
to run CUTEst examples directly from GALAHAD and to call it from MATLAB, but
it takes much longer to build. Follow the instructions in the
[GALAHAD wiki](https://github.com/ralna/GALAHAD/wiki).
