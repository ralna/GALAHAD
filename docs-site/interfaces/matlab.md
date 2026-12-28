# MATLAB

MEX interfaces are available for a growing number of GALAHAD packages, in
double precision. Once they are built, add `src/matlab` to your MATLAB path
and run

```matlab
help galahad
```

for the list of available interfaces. Each package has a help file, for
example `help galahad_arc`, and the tests in `src/matlab` (such as
`test_galahad_arc.m`) are worked examples.

The MEX files are built with the `make`-based installation (see
[Getting GALAHAD](../install/index.md#with-make-as-part-of-optrove)). Which
`gfortran` you need depends on your MATLAB release; the details for Linux and
macOS are in
[`doc/README.matlab`](https://github.com/ralna/GALAHAD/blob/master/doc/README.matlab).
