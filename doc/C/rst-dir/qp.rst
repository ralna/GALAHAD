.. _doxid-index_qp:

GALAHAD QP package
==================

.. module:: galahad.qp

purpose
-------

The ``qp`` package provides a **common interface to a variety of solvers
for the quadratic programming problem** of minimizing the quadratic objective
function
$$q(x) = \frac{1}{2} x^T H x + g^T x + f$$
subject to the general linear constraints and simple bounds
$$c_l \leq A x \leq c_u \;\;\mbox{and} \;\; x_l \leq x \leq x_u,$$
where $H$ and $A$ are, respectively, given $n$ by $n$ symmetric and
$m$ by $n$ matrices, $g$ is a vector, $f$ is a scalar, and any of the
components of the vectors $c_l$, $c_u$, $x_l$ or $x_u$ may be infinite.
Full advantage is taken of any zero coefficients in the matrices $H$ and $A$.

The problem is passed, unchanged, to a solver selected by the user,
optionally after it has been scaled and/or presolved. Currently supported
solvers include QPA, QPB, QPC, CQP, DQP and CDQP from GALAHAD,
BPMPD from Csaba Mészáros, BQPD from Roger Fletcher, E04NQF from NAG,
HiGHS from the University of Edinburgh, CLP from the COIN-OR
Foundation, PIQP from EPFL, OSQP from the University of Oxford,
QPALM from KU Leuven, qpOASES from KU Leuven/the University of Heidelberg,
Clarabel from the University of Oxford, and SCS from Stanford University.
Some of these solvers require that $H$ be positive semi-definite or
positive definite, while others allow general $H$, in which case a local
minimizer is sought. Note that, with the exception of the solvers from
GALAHAD, **the solvers themselves do not form part of this package and
must be obtained separately**. Dummy instances are provided for solvers
that are unavailable. Also note that additional flexibility may be obtained
by calling the solvers directly rather that via this package.

See Section 4 of $GALAHAD/doc/qp.pdf for additional details.

method
------

The solver is chosen when calling
:ref:`qp_initialize <doxid-galahad__qp_8h_qp_initialize>`.
If the solver "default" (or an empty string) is chosen, CQP is used if
control.convex is true, or if the Hessian is known to be positive
semi-definite from the way that it is stored (that is, if H_type is
'diagonal' or 'scaled_identity' with non-negative values, 'identity',
'zero' or 'none'), and QPB is used otherwise.
The characteristics of the solvers are as follows; details of their methods
are provided in the documentation of the individual packages. The column
headed "$H$" indicates whether the solver requires that $H$ be positive
definite ("definite"), positive semi-definite ("convex"), or whether it
allows general symmetric $H$ ("general"), in which case a local minimizer
will be sought.

.. list-table::
	:header-rows: 1

	*
		- solver
		- source
		- method
		- $H$
		- licence
	*
		- QPA
		- GALAHAD
		- active set
		- general
		- BSD-3
	*
		- QPB
		- GALAHAD
		- primal-dual interior point
		- general
		- BSD-3
	*
		- QPC
		- GALAHAD
		- interior point + active set
		- general
		- BSD-3
	*
		- CQP
		- GALAHAD
		- primal-dual interior point
		- convex
		- BSD-3
	*
		- DQP
		- GALAHAD
		- dual gradient projection
		- definite
		- BSD-3
	*
		- CDQP
		- GALAHAD
		- interior point + dual gradient projection
		- definite
		- BSD-3
	*
		- BPMPD
		- C. Mészáros
		- primal-dual interior point
		- convex
		- see source
	*
		- BQPD
		- R. Fletcher
		- active set (null space)
		- general
		- see source
	*
		- E04NQF
		- NAG
		- active set (reduced gradient)
		- convex
		- commercial
	*
		- HiGHS
		- U. Edinburgh
		- active set
		- convex
		- MIT
	*
		- CLP
		- COIN-OR
		- simplex or interior point
		- convex
		- EPL 2.0
	*
		- PIQP
		- EPFL
		- proximal interior point
		- convex
		- BSD 2-clause
	*
		- OSQP
		- U. Oxford
		- ADMM (operator splitting)
		- convex
		- Apache 2.0
	*
		- QPALM
		- KU Leuven
		- proximal augmented Lagrangian
		- general
		- LGPL 3.0
	*
		- qpOASES
		- KU Leuven/U. Heidelberg
		- parametric active set
		- convex
		- LGPL 2.1
	*
		- Clarabel
		- U. Oxford
		- homogeneous interior point
		- convex
		- Apache 2.0
	*
		- SCS
		- Stanford U.
		- ADMM (homogeneous embedding)
		- convex
		- MIT

The solvers Clarabel and SCS terminate with a solution of reduced accuracy
if they are unable to achieve the accuracy requested; this is flagged by
the warning status = 2. Only the GALAHAD solvers are available in
quadruple precision.

The C structure :ref:`qp_control_type <doxid-structqp__control__type>`
provides the control parameters of PRESOLVE, QPA, QPB, CQP and DQP. Those
of the other solvers, and of the scaling package SCALE, take their default
values, and may only be changed by reading a specification file with
:ref:`qp_read_specfile <doxid-galahad__qp_8h_qp_read_specfile>`.

call order
----------

.. toctree::
	:hidden:

	qp_functions.rst

To solve a given problem, functions from the qp package must be called in the following order:

* :ref:`qp_initialize <doxid-galahad__qp_8h_qp_initialize>` - provide default control parameters and set up initial data structures

* :ref:`qp_read_specfile <doxid-galahad__qp_8h_qp_read_specfile>` (optional) - override control values by reading replacement values from a file

* :ref:`qp_import <doxid-galahad__qp_8h_qp_import>` - set up problem data structures and fixed values

* :ref:`qp_reset_control <doxid-galahad__qp_8h_qp_reset_control>` (optional) - possibly change control parameters if a sequence of problems are being solved

* :ref:`qp_solve_qp <doxid-galahad__qp_8h_qp_solve_qp>` - solve the problem

* :ref:`qp_information <doxid-galahad__qp_8h_qp_information>` (optional) - recover information about the solution and solution process

* :ref:`qp_terminate <doxid-galahad__qp_8h_qp_terminate>` - deallocate data structures

See the :ref:`examples <doxid-index_qp_examples>` section for illustrations 
of use.

.. _details-qp_storage__unsym:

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
Only the nonzero entries of the matrices are stored.
For the $l$-th entry, $0 \leq l \leq ne-1$, of $A$,
its row index i, column index j and value $A_{ij}$,
$0 \leq i \leq m-1$, $0 \leq j \leq n-1$,  are stored as the $l$-th 
components of the integer arrays A_row and A_col and real array A_val, 
respectively, while the number of nonzeros is recorded as A_ne = $ne$.
The string A_type = 'coordinate'should be specified.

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

.. _details-qp_storage__sym:

The **symmetric** $n$ by $n$ matrix $H$ may also
be presented and stored in a variety of formats. But crucially symmetry
is exploited by only storing values from the *lower triangular* part
(i.e, those entries that lie on or below the leading diagonal).

*Dense row-wise* storage format:
The matrix $H$ is stored as a compact  dense matrix by rows, that
is, the values of the entries of each row in turn are stored in order
within an appropriate real one-dimensional array. Since $H$ is
symmetric, only the lower triangular part (that is the part
$H_{ij}$ for $0 \leq j \leq i \leq n-1$) need be held.
In this case the lower triangle should be stored by rows, that is
component $i * (i + 1) / 2 + j$  of the storage array H_val
will hold the value $H_{ij}$ (and, by symmetry, $H_{ji}$)
for $0 \leq j \leq i \leq n-1$.
The string H_type = 'dense' or 'dense_by_rows' should be specified.

*Dense by columns* storage format:
The matrix $H$ is stored as a compact dense matrix by columns, that
is, the values of the entries of each column in turn are stored in order
within an appropriate real one-dimensional array. Since $H$ is
symmetric, only the lower triangular part (that is the part
$H_{ij}$ for $0 \leq j \leq i \leq n-1$) need be held.
In this case the lower triangle should be stored by columns, that is
component $n \ast j - j \ast (j-1) / 2 + i - j$  of the storage array H_val
will hold the value $H_{ij}$ (and, by symmetry, $H_{ji}$)
for $0 \leq j \leq i \leq n-1$.
The string H_type = 'dense_by_columns' should be specified.

*Sparse co-ordinate* storage format:
Only the nonzero entries of the matrices are stored.
For the $l$-th entry, $0 \leq l \leq ne-1$, of $H$,
its row index i, column index j and value $H_{ij}$,
$0 \leq j \leq i \leq n-1$,  are stored as the $l$-th
components of the integer arrays H_row and H_col and real array H_val,
respectively, while the number of nonzeros is recorded as
H_ne = $ne$. Note that only the entries in the lower triangle
should be stored.
The string H_type = 'coordinate' should be specified.

*Sparse row-wise* storage format:
Again only the nonzero entries are stored, but this time
they are ordered so that those in row i appear directly before those
in row i+1. For the i-th row of $H$ the i-th component of the
integer array H_ptr holds the position of the first entry in this row,
while H_ptr(n) holds the total number of entries.
The column indices j, $0 \leq j \leq i$, and values
$H_{ij}$ of the  entries in the i-th row are stored in components
l = H_ptr(i), ..., H_ptr(i+1)-1, $0 \leq i \leq n-1,$ of the
integer array H_col, and real array H_val, respectively. Note that as before
only the entries in the lower triangle should be stored. For sparse matrices, 
this scheme almost always requires less storage than its predecessor.
The string H_type = 'sparse_by_rows' should be specified.

*Sparse column-wise* storage format:
Once again only the nonzero entries are stored, but this time
they are ordered so that those in column j appear directly before those
in column j+1. For the j-th column of $H$ the j-th component of the
integer array H_ptr holds the position of the first entry in this column,
while H_ptr(n) holds the total number of entries.
The row indices i, $j \leq i \leq n-1$, and values $H_{ij}$ of the entries
in the j-th column are stored in components l = H_ptr(j), ..., H_ptr(j+1)-1,
$0 \leq j \leq n-1,$ of the integer array H_row, and real array H_val,
respectively. Note that as before only the entries in the lower triangle
should be stored. As before, for sparse matrices, this scheme almost always
requires less storage than the co-ordinate format.
The string H_type = 'sparse_by_columns' should be specified.

*Diagonal* storage format:
If $H$ is diagonal (i.e., $H_{ij} = 0$ for all
$0 \leq i \neq j \leq n-1$) only the diagonals entries
$H_{ii}$, $0 \leq i \leq n-1$ need be stored, 
and the first n components of the array H_val may be used for the purpose.
The string H_type = 'diagonal' should be specified.

*Multiples of the identity* storage format:
If $H$ is a multiple of the identity matrix, (i.e., $H = \alpha I$
where $I$ is the n by n identity matrix and $\alpha$ is a scalar),
it suffices to store $\alpha$ as the first component of H_val.
The string H_type = 'scaled_identity' should be specified.

The *identity matrix* format:
If $H$ is the identity matrix, no values need be stored.
The string H_type = 'identity' should be specified.

The *zero matrix* format:
The same is true if $H$ is the zero matrix, but now
the string H_type = 'zero' or 'none' should be specified.

callable functions
------------------

.. include:: qp_functions.rst

available structures
--------------------

.. include :: struct_qp_control_type.rst

.. include :: struct_qp_time_type.rst

.. include :: struct_qp_inform_type.rst

|	:ref:`genindex`

.. _doxid-index_qp_examples:

example calls
-------------

This is an example of how to use the package to solve a given quadratic
program with each of the solvers "default", "qpa", "qpb", "cqp" and "dqp";
the code is available in $GALAHAD/src/qp/C/qpt.c .
A variety of supported Hessian and constraint matrix storage formats are shown,
and each problem is solved a second time with different values, reusing the
imported structure.

Notice that C-style indexing is used, and that this is flagged by setting 
``control.f_indexing`` to ``false``. The floating-point type ``rpc_``
is set in ``galahad_precision.h`` to ``double`` by default, but to ``float``
if the preprocessor variable ``SINGLE`` is defined. Similarly, the integer
type ``ipc_`` from ``galahad_precision.h`` is set to ``int`` by default, 
but to ``int64_t`` if the preprocessor variable ``INTEGER_64`` is defined.

.. include :: ../../../src/qp/C/qpt.c
   :code: C

This is the same example, but now fortran-style indexing is used;
the code is available in $GALAHAD/src/qp/C/qptf.c .

.. include :: ../../../src/qp/C/qptf.c
   :code: C
