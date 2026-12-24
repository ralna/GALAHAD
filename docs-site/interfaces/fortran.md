# Fortran

GALAHAD is written in modern Fortran, and the Fortran packages are the
library itself: every other interface calls them. Each package is a module,
available in single, double and (with `-Dquadruple=true`) quadruple
precision, with 32-bit or (with `-Dint64=true`) 64-bit integers.

Every package has a user guide in PDF, listed on the
[Fortran reference](../reference/Fortran/index.md) page, and the
[packages](../packages.md) page groups them by problem class.

Example programs for each package are in `src/<package>/`, named
`<package>s.f90` (a simple example) and `<package>s2.f90`, `<package>s3.f90`,
… for variants. The PDF guides walk through them.
