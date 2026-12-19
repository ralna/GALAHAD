# C

The C interface covers all the major packages. Each package has a header,
`include/galahad_<package>.h`; `galahad_precision.h` selects the real and
integer types. The interface is built by default (`-Dciface=true`), in every
precision you enable, with 32- or 64-bit integers.

```c
#include "galahad_arc.h"
```

Link with the library for your precision, for example `-lgalahad_double`.

Examples for each package are in `src/<package>/C/`: `<package>s.c` and its
variants are short worked examples, and `<package>t.c` and `<package>tf.c` are
the tests, with 0-based (C) and 1-based (Fortran) indexing respectively.

- <a href="../../reference/C/">C reference</a>: every function, type and
  control parameter, generated from the headers.
- [Packages](../packages.md): the packages that have a C interface.
