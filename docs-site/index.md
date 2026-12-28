---
hide:
  - navigation
  - toc
---

# GALAHAD

**GALAHAD is an open-source, thread-safe library of modern Fortran packages
for nonlinear optimization, with C, Python, Julia and MATLAB interfaces.**

It covers unconstrained and bound-constrained optimization, linear and
quadratic programming, nonlinear programming, systems of nonlinear equations
and inequalities, nonlinear least squares and global optimization. It also
contains a large number of packages for the subproblems that arise inside
optimization methods: trust-region and regularization subproblems, sparse
symmetric and unsymmetric linear systems, and more.

[Install GALAHAD](install/index.md){ .md-button .md-button--primary }
[Browse the packages](packages.md){ .md-button }

## Choose your language

<div class="grid cards" markdown>

-   :material-language-fortran:{ .lg .middle } **Fortran**

    ---

    The native library. Every package has a PDF user guide.

    [:octicons-arrow-right-24: Fortran](interfaces/fortran.md)

-   :material-language-c:{ .lg .middle } **C**

    ---

    A C interface to all the major packages, in single, double and quadruple
    precision, with 32- or 64-bit integers.

    [:octicons-arrow-right-24: C](interfaces/c.md)

-   :material-language-python:{ .lg .middle } **Python**

    ---

    Precompiled wheels on PyPI for Linux, macOS and Windows:
    `pip install galahad-optrove`.

    [:octicons-arrow-right-24: Python](interfaces/python.md)

-   :simple-julia:{ .lg .middle } **Julia**

    ---

    `GALAHAD.jl`, with precompiled binaries for most platforms:
    `pkg> add GALAHAD`.

    [:octicons-arrow-right-24: Julia](interfaces/julia.md)

-   :material-math-integral-box:{ .lg .middle } **MATLAB**

    ---

    MEX interfaces to the main packages, in double precision.

    [:octicons-arrow-right-24: MATLAB](interfaces/matlab.md)

-   :material-book-open-variant:{ .lg .middle } **Reference**

    ---

    The full reference for every package, in each language.

    [:octicons-arrow-right-24: Packages](packages.md)

</div>

## Quick start

=== "Python"

    ```bash
    pip install galahad-optrove
    ```

=== "Julia"

    ```julia
    julia> ]
    pkg> add GALAHAD
    ```

=== "From source"

    ```bash
    meson setup builddir -Dtests=true
    meson compile -C builddir
    meson install -C builddir
    meson test -C builddir
    ```

=== "Binaries"

    Precompiled Fortran and C libraries and executables for Linux, macOS
    and Windows are attached to every
    [release](https://github.com/ralna/GALAHAD/releases/latest/).

## About

GALAHAD is developed at the STFC Rutherford Appleton Laboratory and
Polytechnique Montréal, and is distributed under the BSD-3-Clause licence.
More information is available on the
[GALAHAD home page](https://www.galahad.rl.ac.uk). If you use GALAHAD in
your work, please [cite it](citing.md).
