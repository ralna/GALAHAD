.. _doxid-index_lp:

GALAHAD LP package
==================

.. module:: galahad.lp

purpose
-------

The ``lp`` package provides a **common interface to a variety of solvers
for the linear programming problem** of minimizing the linear objective
function
$$\ell(x) = g^T x + f$$
subject to the general linear constraints and simple bounds
$$c_l \leq A x \leq c_u \;\;\mbox{and} \;\; x_l \leq x \leq x_u,$$
where $A$ is a given $m$ by $n$ matrix, $g$ is a vector, $f$ is a scalar,
and any of the components of the vectors $c_l$, $c_u$, $x_l$ or $x_u$ may
be infinite. Full advantage is taken of any zero coefficients in the
matrix $A$.

The problem is passed, unchanged, to a solver selected by the user,
optionally after it has been scaled and/or presolved. Currently supported
solvers include LPA, LPB and DLP from GALAHAD,
BPMPD from Csaba Mészáros, BQPD from Roger Fletcher, E04NQF from NAG,
HiGHS from the University of Edinburgh, CLP from the COIN-OR
Foundation, SoPlex from the Zuse Institute Berlin, PIQP from EPFL,
Clarabel from the University of
Oxford, and SCS from Stanford University. Note that, with the exception
of the solvers from GALAHAD, **the solvers themselves do not form part of
this package and must be obtained separately**. Dummy instances are
provided for solvers that are unavailable. Also note that additional
flexibility may be obtained by calling the solvers directly rather that
via this package.

See Section 4 of $GALAHAD/doc/lp.pdf for additional details.

terminology
-----------

Any required solution $x$ necessarily satisfies
the **primal optimality conditions**
$$A x = c\;\;\mbox{(1a)}$$
and
$$c_l \leq c \leq c_u, \;\; x_l \leq x \leq x_u,\;\;\mbox{(1b)}$$
the **dual optimality conditions**
$$g = A^{T} y + z,\;\;  y = y_l + y_u \;\;\mbox{and}\;\;
z = z_l + z_u,\;\;\mbox{(2a)}$$
and
$$y_l \geq 0, \;\; y_u \leq 0, \;\; z_l \geq 0 \;\;\mbox{and}\;\;
z_u \leq 0,\;\;\mbox{(2b)}$$
and the **complementary slackness conditions**
$$( A x - c_l )^{T} y_l = 0,\;\; ( A x - c_u )^{T} y_u = 0,\;\;
(x -x_l )^{T} z_l = 0 \;\;\mbox{and}\;\;(x -x_u )^{T} z_u = 0,\;\;\mbox{(3)}$$
where the vectors $y$ and $z$ are known as the **Lagrange multipliers** for
the general linear constraints, and the **dual variables** for the bounds,
respectively, and where the vector inequalities hold component-wise.

method
------

The solver is chosen when calling
:ref:`lp_initialize <doxid-galahad__lp_8h_lp_initialize>`.
If the solver "default" (or an empty string) is chosen, LPB is used.
The characteristics of the solvers are as follows; details of their methods
are provided in the documentation of the individual packages.

.. list-table::
	:header-rows: 1

	*
		- solver
		- source
		- method
		- licence
	*
		- LPA
		- GALAHAD (+ HSL LA04)
		- simplex
		- BSD-3 (+ HSL)
	*
		- LPB
		- GALAHAD
		- primal-dual interior point
		- BSD-3
	*
		- DLP
		- GALAHAD
		- dual gradient projection
		- BSD-3
	*
		- BPMPD
		- C. Mészáros
		- primal-dual interior point
		- see source
	*
		- BQPD
		- R. Fletcher
		- active set (null space)
		- see source
	*
		- E04NQF
		- NAG
		- active set (reduced gradient)
		- commercial
	*
		- HiGHS
		- U. Edinburgh
		- simplex or interior point
		- MIT
	*
		- CLP
		- COIN-OR
		- simplex or interior point
		- EPL 2.0
	*
		- SoPlex
		- ZIB
		- simplex (optionally exact)
		- Apache 2.0
	*
		- PIQP
		- EPFL
		- proximal interior point
		- BSD 2-clause
	*
		- Clarabel
		- U. Oxford
		- homogeneous interior point
		- Apache 2.0
	*
		- SCS
		- Stanford U.
		- ADMM (homogeneous embedding)
		- MIT

The GALAHAD solver LPA is an interface to the HSL package LA04, which
must be obtained separately (see the documentation for
:ref:`LPA <doxid-index_lpa>`). The solvers Clarabel and SCS terminate
with a solution of reduced accuracy if they are unable to achieve the
accuracy requested; this is flagged by the warning status = 2. Only the
GALAHAD solvers are available in quadruple precision.

The C structure :ref:`lp_control_type <doxid-structlp__control__type>`
provides the control parameters of PRESOLVE, LPA, LPB and DLP. Those
of the other solvers, and of the scaling package SCALE, take their default
values, and may only be changed by reading a specification file with
:ref:`lp_read_specfile <doxid-galahad__lp_8h_lp_read_specfile>`.

call order
----------

.. toctree::
	:hidden:

	lp_functions.rst

To solve a given problem, functions from the lp package must be called in the following order:

* :ref:`lp_initialize <doxid-galahad__lp_8h_lp_initialize>` - provide default control parameters and set up initial data structures

* :ref:`lp_read_specfile <doxid-galahad__lp_8h_lp_read_specfile>` (optional) - override control values by reading replacement values from a file

* :ref:`lp_import <doxid-galahad__lp_8h_lp_import>` - set up problem data structures and fixed values

* :ref:`lp_reset_control <doxid-galahad__lp_8h_lp_reset_control>` (optional) - possibly change control parameters if a sequence of problems are being solved

* :ref:`lp_solve_lp <doxid-galahad__lp_8h_lp_solve_lp>` - solve the problem

* :ref:`lp_information <doxid-galahad__lp_8h_lp_information>` (optional) - recover information about the solution and solution process

* :ref:`lp_terminate <doxid-galahad__lp_8h_lp_terminate>` - deallocate data structures

See the :ref:`examples <doxid-index_lp_examples>` section for illustrations
of use.

.. _details-lp_storage__unsym:

matrix storage
--------------

The **unsymmetric** $m$ by $n$ matrix $A$ may be presented
and stored in a variety of convenient input formats. 

*Dense row-wise* storage format:
The matrix $A$ is stored as a compact dense matrix by rows, that is,
the values of the entries of each row in turn are
stored in order within an appropriate real one-dimensional array.
In this case, component $n \ast i + j$  of the storage array A_val
will hold the value $A_{ij}$ for $0 \leq i \leq m-1$, $0 \leq j \leq n-1$.
The string A_type = 'dense' or 'dense_by_rows' should be specified.

*Dense by columns* storage format:
The matrix $A$ is stored as a compact dense matrix by columns, that is,
the values of the entries of each column in turn are
stored in order within an appropriate real one-dimensional array.
In this case, component $m \ast j + i$  of the storage array A_val
will hold the value $A_{ij}$ for $0 \leq i \leq m-1$, $0 \leq j \leq n-1$.
The string A_type = 'dense_by_columns' should be specified.

*Sparse co-ordinate* storage format:
Only the nonzero entries of the matrix are stored.
For the $l$-th entry, $0 \leq l \leq ne-1$, of $A$,
its row index i, column index j and value $A_{ij}$,
$0 \leq i \leq m-1$, $0 \leq j \leq n-1$,  are stored as the $l$-th 
components of the integer arrays A_row and A_col and real array A_val, 
respectively, while the number of nonzeros is recorded as A_ne = $ne$.
The string A_type = 'coordinate' should be specified.

*Sparse row-wise storage* format:
Again only the nonzero entries are stored, but this time
they are ordered so that those in row i appear directly before those
in row i+1. For the i-th row of $A$ the i-th component of the
integer array A_ptr holds the position of the first entry in this row,
while A_ptr(m) holds the total number of entries.
The column indices j, $0 \leq j \leq n-1$, and values
$A_{ij}$ of the  nonzero entries in the i-th row are stored in components
l = A_ptr(i), $\ldots$, A_ptr(i+1)-1, $0 \leq i \leq m-1,$
of the integer array A_col, and real array A_val, respectively.
For sparse matrices, this scheme almost always requires less storage than
its predecessor.
The string A_type = 'sparse_by_rows' should be specified.

*Sparse column-wise* storage format:
Once again only the nonzero entries are stored, but this time
they are ordered so that those in column j appear directly before those
in column j+1. For the j-th column of $A$ the j-th component of the
integer array A_ptr holds the position of the first entry in this column,
while A_ptr(n) holds the total number of entries.
The row indices i, $0 \leq i \leq m-1$, and values $A_{ij}$
of the  nonzero entries in the j-th columns are stored in components
l = A_ptr(j), $\ldots$, A_ptr(j+1)-1, $0 \leq j \leq n-1$,
of the integer array A_row, and real array A_val, respectively.
As before, for sparse matrices, this scheme almost always requires less
storage than the co-ordinate format.
The string A_type = 'sparse_by_columns' should be specified.

callable functions
------------------

.. include:: lp_functions.rst

available structures
--------------------

.. include :: struct_lp_control_type.rst

.. include :: struct_lp_time_type.rst

.. include :: struct_lp_inform_type.rst

|	:ref:`genindex`

.. _doxid-index_lp_examples:

example calls
-------------

This is an example of how to use the package to solve a given linear
program with each of the solvers "default", "lpa", "lpb" and "dlp";
the code is available in $GALAHAD/src/lp/C/lpt.c .
A variety of supported constraint matrix storage formats are shown.

Notice that C-style indexing is used, and that this is flagged by setting
``control.f_indexing`` to ``false``. The floating-point type ``rpc_``
is set in ``galahad_precision.h`` to ``double`` by default, but to ``float``
if the preprocessor variable ``SINGLE`` is defined. Similarly, the integer
type ``ipc_`` from ``galahad_precision.h`` is set to ``int`` by default,
but to ``int64_t`` if the preprocessor variable ``INTEGER_64`` is defined.

.. include :: ../../../src/lp/C/lpt.c
   :code: C

This is the same example, but now fortran-style indexing is used;
the code is available in $GALAHAD/src/lp/C/lptf.c .

.. include :: ../../../src/lp/C/lptf.c
   :code: C
