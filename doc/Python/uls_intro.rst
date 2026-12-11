purpose
-------

The ``uls`` package 
**solves dense or sparse unsymmetric systems of linear equations**
using variants of Gaussian elimination.
Given a sparse matrix $A = \{ a_{ij} \}_{m \times n}$, and an
$n$-vector $b$, this function solves the systems $A x = b$ or $A^T x = b$.
Both square ($m=n$) and rectangular ($m\neq n$)  matrices are handled; 
one of an infinite class of  solutions for consistent systems will be returned
whenever $A$ is not of full rank.

The method provides a common interface to a variety of well-known
solvers from HSL and elsewhere. Currently supported solvers include
``MA28/GLS`` and ``HSL_MA48`` from {HSL},
``LUSOL`` from the Stanford Systems Optimization Laboratory,
as well as ``GETR`` and ``GEQP`` from LAPACK.
Note that, with the exception of ``LUSOL`` and the Netlib reference
LAPACK code,
**the solvers themselves do not form part of this package and
must be obtained/linked to separately.**
Dummy instances are provided for solvers that are unavailable.
Also note that additional flexibility may be obtained by calling the
solvers directly rather that via this package.

terminology
-----------

The solvers used each produce an $L U$ factorization of
$A$, where $L$ and U are permuted
lower and upper triangular matrices (respectively).
It is convenient to write this factorization in the form
$$A = P_R L U P_C,$$
where $P_R$ and $P_C$ are row and column permutation matrices, respectively.

.. _details-uls__solvers:

supported solvers
-----------------

.. _details-uls_supported__unsym:

The key features of the external solvers supported by ``uls`` are
given in the following table:

.. list-table:: External solver characteristics
   :widths: 50 50 40 80
   :header-rows: 1

   * - solver 
     - factorization 
     - out-of-core 
     - parallelised
   * - ``GLS/MA28`` 
     - sparse
     - no 
     - no
   * - ``HSL_MA48`` 
     - sparse
     - no 
     - no
   * - ``LUSOL`` 
     - sparse
     - no 
     - no
   * - ``GETR`` 
     - dense
     - no 
     - with parallel LAPACK
   * - ``GEQP`` 
     - dense
     - no 
     - with parallel LAPACK

method
------

Variants of sparse Gaussian elimination are used.
See Section 4 of $GALAHAD/doc/uls.pdf for a brief description of the
method employed and other details.

The solver ``GLS`` is available as part of GALAHAD and relies on
the HSL Archive package ``MA33``. To obtain HSL Archive packages, see

- http://hsl.rl.ac.uk/archive/ .

The solver ``HSL_MA48`` is part of HSL 2011.
To obtain HSL 2011 packages, see

- http://hsl.rl.ac.uk .

The solver ``LUSOL``, distributed under the BSD or MIT licence, is
included in GALAHAD. The original is available from

- https://github.com/nwh/lusol .

Its threshold rook and complete pivoting
options (``pivot_control`` = 2 or 3) are rank revealing. For ``LUSOL``,
the default values of ``relative_pivot_tolerance``,
``absolute_pivot_tolerance`` and ``zero_tolerance`` are 0.25,
$\epsilon^{0.67}$ and $\epsilon^{0.8}$, where $\epsilon$ is the
machine precision; threshold diagonal pivoting and the Fredholm
alternative are not available. If $A$ is singular, the components of
the solution that correspond to pivots flagged as singular are set to
zero, and the remaining equations for these pivots are ignored.

The solver ``GETR`` is available as ``S/DGETRF/S``
as part of LAPACK. Reference versions
are provided by GALAHAD, but for good performance
machined-tuned versions should be used.

The solver ``GEQP`` uses the LAPACK QR factorization with column
pivoting ``S/DGEQP3``, which is rank revealing, and is suitable for
small rectangular or rank-deficient matrices. A diagonal of the
triangular factor is treated as zero if it is at most $\epsilon^{0.75}$
times the largest; the solution components that correspond to such
columns are set to zero, and a system is judged to be incompatible if
what is left of the right-hand side exceeds $\epsilon^{0.5}$ times
$\|b\|_1 + \max_{ij} |a_{ij}| \|x\|_1$. The Fredholm alternative
is not available.

The methods used are described in the user-documentation for

HSL 2011, A collection of Fortran codes for large-scale scientific computation (2011). 

- http://www.hsl.rl.ac.uk .
