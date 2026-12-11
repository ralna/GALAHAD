# Wrapping headers

This directory contains a script `wrapper.jl` that can be used to
automatically generate Julia wrappers from the C headers of GALAHAD.
This is done using [Clang.jl](https://github.com/JuliaInterop/Clang.jl).

In addition, the script is used to generate the following C headers in the main `include` folder of `GALAHAD`:
- `galahad_c_common.h`;
- `galahad_c_single.h`;
- `galahad_c_double.h`;
- `galahad_c_quadruple.h`.

# Usage

Activate and instantiate the project environment in this folder
to install the dependencies `Clang.jl` and `JuliaFormatter.jl`:
```julia
shell> cd GALAHAD.jl/gen
shell> julia --project
julia> ]
(gen) pkg> instantiate
```

Then, regenerate the Julia wrappers with the following commands:
```julia
julia> include("wrapper.jl")
julia> main()
```

If you have already instantiated the environment, you can also run:
```bash
julia --project wrapper.jl
```

The `main` function supports the boolean keyword argument `optimized` to
clear the generated wrappers.  The default value of the argument
`optimized` is `true`.
You can also call `main(library)` if you want to
generate the wrapper for a specific GALAHAD `library`.

The possible values for `library` are:
- `"all"` (default);
- `"arc"`;
- `"bgo"`;
- `"blls"`;
- `"bllsb"`;
- `"bnls"`;
- `"bqp"`;
- `"bqpb"`;
- `"bsc"`;
- `"cdqp"`;
- `"clls"`;
- `"convert"`;
- `"cqp"`;
- `"cro"`;
- `"demo"`;
- `"dgo"`;
- `"dlp"`;
- `"dps"`;
- `"dqp"`;
- `"eqp"`;
- `"expo"`;
- `"fdc"`;
- `"fdh"`;
- `"filtrane"`;
- `"fit"`;
- `"glrt"`;
- `"gls"`;
- `"gltr"`;
- `"hash"`;
- `"hsl"`;
- `"ir"`;
- `"l1qp"`;
- `"l2rt"`;
- `"lancelot"`;
- `"lhs"`;
- `"lls"`;
- `"llsr"`;
- `"llst"`;
- `"lms"`;
- `"lpa"`;
- `"lpb"`;
- `"lpqp"`;
- `"lqr"`;
- `"lpt"`;
- `"lsqp"`;
- `"lsrt"`;
- `"miqr"`;
- `"lstr"`;
- `"nls"`;
- `"nodend"`;
- `"nrek"`;
- `"presolve"`;
- `"psls"`;
- `"qp"`;
- `"qpa"`;
- `"qpb"`;
- `"qpc"`;
- `"roots"`;
- `"rpd"`;
- `"rqs"`;
- `"sbls"`;
- `"scu"`;
- `"sec"`;
- `"sha"`;
- `"sils"`;
- `"slblt"`;
- `"slls"`;
- `"sllsb"`;
- `"sls"`;
- `"snls"`;
- `"ssls"`;
- `"trb"`;
- `"trek"`;
- `"trs"`;
- `"tru"`;
- `"ugo"`;
- `"uls"`;
- `"version"`;
- `"warm"`;
- `"wcp"`.

The Julia wrappers are generated in the directory `GALAHAD.jl/src/wrappers`.
If the value of `library` is not `hsl`, we additionally create
a `Julia` folder within the package's directory (`GALAHAD/src/$library`) and
a symbolic link named `$library.jl`.
This link points to `GALAHAD/GALAHAD.jl/src/wrappers/$library.jl`.

Note that the C headers are only generated when `library="all"`, which corresponds to calling `main()` or `main("all")`.

# Maintenance

If a new package with a C interface is added, include an entry for it in
the `main` function of `wrapper.jl`, in the variable `packages` of
`rewriter.jl`, in the variable `ordered_packages` of `galahad_c.jl`,
and in this `README.md`.
For instance, if the new package is named `abcd`, insert the
following line in `wrapper.jl`:

```julia
(name == "all" || name == "abcd") && wrapper("abcd", ["$galahad/galahad_abcd.h"], optimized)
```

If the new package has a SIF or QPLIB interface, it is available through the generic executables `run_sif_<precision>` and `run_qplib_<precision>` (see `README.meson`): no Julia wrapper needs to be generated, but please add the symbol `:abcd` to the list of supported solvers in the docstrings of `run_sif` and `run_qplib` in `GALAHAD/GALAHAD.jl/src/utils.jl`.

Please also check the variables `nonparametric_structures_float` and
`nonparametric_structures_int` in `rewriter.jl` to specify whether a structure should be
parameterized to support various precisions (`Float32` / `Float64` / `Float128`)
or integer types (`Int32`, `Int64`).

The final step involves updating `GALAHAD.jl/src/GALAHAD.jl` by
appending the following two lines at the end of the file:

```julia
# abcd requires ...
include("wrappers/abcd.jl")
```

Now, the Julia wrappers for the `abcd` package are accessible upon
loading the Julia interface with `using GALAHAD`.

# Tests

The file `examples.jl` aids in generating Julia tests based on the
C tests within a GALAHAD package. To facilitate the translation of a C
test `GALAHAD/src/abcd/C/abcdtf.c` into a Julia test, follow these steps:

Add the following entry to `examples.jl`:

```julia
(name == "abcd") && examples("abcd", "tf")
```

Replace `"tf"` with `"t"` if translating a test from `abcdt.c`, or use `""` if no corresponding C test exists.

After including `examples.jl`, invoking `main("abcd")` will generate the file `test_abcd.jl` in the
directory `GALAHAD.jl/test`, along with a symbolic link pointing to this file in `GALAHAD/src/abcd/Julia`.

After manual modifications to ensure the Julia test works correctly, you can utilize `clean_example("abcd")`
to format the file.

To test the new package named `abcd` alongside other packages, insert the following line in `GALAHAD.jl/test/runtests.jl`:

```julia
include("test_abcd.jl")
```
