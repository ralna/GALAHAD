.. _doxid-index_l1qp:

GALAHAD L1QP package
====================

.. module:: galahad.l1qp

purpose
-------

The ``l1qp`` package uses a **primal-dual interior-point method**, optionally
followed by a **dual gradient-projection refinement**, to minimize the
**l_1 penalty function**
$$q(x) + \rho \sum_{i=1}^m \max \left( c_i^l - a_i^T x, a_i^T x - c_i^u, 0
\right),$$
involving the convex quadratic objective function
$$q(x) = f + g^T x + \frac{1}{2} x^T H x,$$
subject to the simple bounds
$$x_l \leq x \leq x_u,$$
where $H$ and $A$ are, respectively, given
$n$ by $n$ symmetric postive-semi-definite and $m$ by $n$ matrices,
whose rows are the vectors $a_i^T$,
$g$ is a vector, $f$ is a scalar, $\rho > 0$ is a given penalty weight,
and any of the components of the vectors $c_l$, $c_u$, $x_l$ or $x_u$ may
be infinite. If instead $\rho = 0$, the package solves the
**convex quadratic program** of minimizing $q(x)$ subject to the
general linear constraints and simple bounds
$$c_l \leq A x \leq c_u \;\;\mbox{and} \;\; x_l \leq x \leq x_u.$$
The method is most suitable for problems involving a large number of
unknowns $x$.

See Section 4 of $GALAHAD/doc/l1qp.pdf for additional details.

method
------

If $\rho > 0$, the l_1 penalty problem is first rewritten as an equivalent
quadratic program by the package ``LPQP``. To do so, additional non-negative
"elastic" variables are introduced for each general constraint, the
constraints are relaxed by these variables, and the sum of the elastic
variables, weighted by $\rho$, is added to the objective. For example, a
constraint $c_i^l \leq a_i^T x$ is replaced by $a_i^T x + s_i \geq c_i^l$
and $s_i \geq 0$, and the term $\rho s_i$ is added to the objective;
equality and two-sided constraints are treated similarly, using one or two
elastic variables. If instead $\rho = 0$, the problem is used as given.
If the problem has no general constraints and its Hessian is diagonal, it
is solved explicitly.

The (possibly reformulated) problem is then preprocessed by the package
``QPP`` to reorder the variables and constraints, and solved by the
primal-dual interior-point method from the package ``CQP``; see the
documentation for ``CQP`` for full details of this method.
The stopping tolerances stop_abs_p, stop_rel_p, stop_abs_d, stop_rel_d,
stop_abs_c and stop_rel_c from control are passed to ``CQP`` unless the
corresponding components of control.cqp_control have been set to
non-negative values.

If control.crossover is true and the interior-point solve has been
successful, the solution is then crossed over by the package ``CRO``
to one defined by a set of linearly-independent active constraints
whenever this is possible. The original problem and its solution are then
recovered from the preprocessed and (if $\rho > 0$) reformulated versions.

Finally, if control.refine is true and the interior-point solve has been
successful, the solution is refined by the dual gradient-projection method
from the package ``DQP``, applied to the original problem with the penalty
weight $\rho$. The dual gradient-projection method requires that the
objective be strictly convex. Thus, if the problem is a linear program
(that is, $H = 0$), the interior-point method is instead applied to a
perturbed problem in which a positive multiple of the identity, given by
control.dlp_control.initial_perturbation, is added to $H$, and the
refinement then solves a sequence of such problems with decreasing
perturbations, using the facilities provided by the package ``DLP``,
until either the solution of the linear program is obtained from that of
a perturbed problem (directly, when $\rho = 0$, or by extrapolation) or
the perturbation reaches its lower limit; in the latter case, the
refinement is regarded as having failed. If the refinement fails for any
reason, the solution found before the refinement (which, for a linear
program, is that of the initial perturbed problem) is retained.

references
----------

The interior-point method is described by

  N. I. M. Gould, D. Orban and D. P. Robinson,
  ''Trajectory-following methods for large-scale degenerate
  convex quadratic programming'',
  *Mathematical Programming Computation* **5(2)** (2013) 113-142,

and the dual gradient-projection method by

  N. I. M. Gould and D. P. Robinson,
  ''A dual gradient-projection method for large-scale strictly-convex
  quadratic problems'',
  *Computational Optimization and Applications* **67(1)** (2017) 1-38.

call order
----------

.. toctree::
	:hidden:

	l1qp_functions.rst

To solve a given problem, functions from the l1qp package must be called in the following order:

* :ref:`l1qp_initialize <doxid-galahad__l1qp_8h_l1qp_initialize>` - provide default control parameters and set up initial data structures

* :ref:`l1qp_read_specfile <doxid-galahad__l1qp_8h_l1qp_read_specfile>` (optional) - override control values by reading replacement values from a file

* :ref:`l1qp_import <doxid-galahad__l1qp_8h_l1qp_import>` - set up problem data structures and fixed values

* :ref:`l1qp_reset_control <doxid-galahad__l1qp_8h_l1qp_reset_control>` (optional) - possibly change control parameters if a sequence of problems are being solved

* :ref:`l1qp_solve_qp <doxid-galahad__l1qp_8h_l1qp_solve_qp>` - solve the problem

* :ref:`l1qp_information <doxid-galahad__l1qp_8h_l1qp_information>` (optional) - recover information about the solution and solution process

* :ref:`l1qp_terminate <doxid-galahad__l1qp_8h_l1qp_terminate>` - deallocate data structures

See the :ref:`examples <doxid-index_l1qp_examples>` section for illustrations 
of use.

.. _details-l1qp_storage__unsym:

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

.. _details-l1qp_storage__sym:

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

.. include:: l1qp_functions.rst

available structures
--------------------

.. include :: struct_l1qp_control_type.rst

.. include :: struct_l1qp_time_type.rst

.. include :: struct_l1qp_inform_type.rst

|	:ref:`genindex`

.. _doxid-index_l1qp_examples:

example calls
-------------

This is an example of how to use the package to solve a given convex quadratic 
program, both directly ($\rho = 0$) and as an l_1 penalty problem
($\rho = 10$); the code is available in $GALAHAD/src/l1qp/C/l1qpt.c .
A variety of supported Hessian and constraint matrix storage formats are shown,
and each problem is solved a second time with different values, reusing the
imported structure.

Notice that C-style indexing is used, and that this is flagged by setting 
``control.f_indexing`` to ``false``. The floating-point type ``rpc_``
is set in ``galahad_precision.h`` to ``double`` by default, but to ``float``
if the preprocessor variable ``SINGLE`` is defined. Similarly, the integer
type ``ipc_`` from ``galahad_precision.h`` is set to ``int`` by default, 
but to ``int64_t`` if the preprocessor variable ``INTEGER_64`` is defined.

.. include :: ../../../src/l1qp/C/l1qpt.c
   :code: C

This is the same example, but now fortran-style indexing is used;
the code is available in $GALAHAD/src/l1qp/C/l1qptf.c .

.. include :: ../../../src/l1qp/C/l1qptf.c
   :code: C
