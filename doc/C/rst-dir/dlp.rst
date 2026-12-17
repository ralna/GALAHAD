.. _doxid-index_dlp:

GALAHAD DLP package
===================

.. module:: galahad.dlp

purpose
-------

The ``dlp`` package uses a **dual gradient-projection method** to solve a
given **linear program**.
The aim is to minimize the linear objective function
$$q(x) = f + g^T x$$
subject to the general linear constraints and simple bounds
$$c_l \leq A x \leq c_u \;\;\mbox{and} \;\; x_l \leq x \leq x_u,$$
where $A$ is a given $m$ by $n$ matrix,
$g$ is a vector, $f$ is a scalar, and any of the components
of the vectors $c_l$, $c_u$, $x_l$ or $x_u$ may be infinite.
The method is most suitable for problems involving a large number of
unknowns $x$.

The control, inform and time structures for the package are those for
the package DQP, namely
:ref:`dqp_control_type <doxid-structdqp__control__type>`,
:ref:`dqp_inform_type <doxid-structdqp__inform__type>` and
:ref:`dqp_time_type <doxid-structdqp__time__type>`. The default values of
the control parameters set by
:ref:`dlp_initialize <doxid-galahad__dlp_8h_dlp_initialize>` differ from
those for DQP only in that the required primal accuracies
control.stop_abs_p and control.stop_rel_p are $\epsilon^{1/2}$, where
$\epsilon$ is the machine precision, and that the names of the SIF and
QPLIB files that may be generated are DLPPROB.SIF and DLPPROB.qplib.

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

The dual gradient-projection method used by the package DQP requires that
the objective function be strictly convex. The linear program is therefore
solved as a sequence of perturbed problems
$$\mbox{minimize}\;\; g^T x + f + \frac{\delta}{2} x^T x$$
subject to the same constraints, each by DQP, with decreasing values of
the perturbation $\delta > 0$; the initial perturbation and the factor by
which it is reduced are given by control.initial_perturbation and
control.perturbation_reduction. After each perturbed problem has been
solved, an attempt is made to find the solution of the linear program
directly, by solving the linear equations defined by the constraints and
bounds that are active at the solution of the perturbed problem (a
"pounce"). If this fails, the solution of the perturbed problem is
extrapolated towards a zero perturbation for as long as its active set
remains unchanged; if the extrapolated point is optimal for the linear
program, it is accepted, and otherwise the perturbation is reduced and the
next perturbed problem is solved, warm started from the solution of the
last. The process fails if the perturbation falls below
control.final_perturbation before the solution of the linear program has
been found.

reference
---------

The basic algorithm for each perturbed problem is described in

  N. I. M. Gould and D. P. Robinson,
  ''A dual gradient-projection method for large-scale strictly-convex
  quadratic problems'',
  *Computational Optimization and Applications* **67(1)** (2017) 1-38.

.. _details-dlp_storage__unsym:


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
$0 \leq i \leq m-1$,  $0 \leq j \leq n-1$,  are stored as the $l$-th 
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
l = A_ptr(i), $\ldots$, A_ptr(i+1)-1,  $0 \leq i \leq m-1$,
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

.. toctree::
	:hidden:

	dlp_functions.rst

introduction to function calls
------------------------------

To solve a given problem, functions from the dlp package must be
called in the following order:

* :ref:`dlp_initialize <doxid-galahad__dlp_8h_dlp_initialize>` - provide default control parameters and set up initial data structures

* :ref:`dlp_read_specfile <doxid-galahad__dlp_8h_dlp_read_specfile>` (optional) - override control values by reading replacement values from a file

* :ref:`dlp_import <doxid-galahad__dlp_8h_dlp_import>` - set up problem data structures and fixed values

* :ref:`dlp_reset_control <doxid-galahad__dlp_8h_dlp_reset_control>` (optional) - possibly change control parameters if a sequence of problems are being solved

* :ref:`dlp_solve_lp <doxid-galahad__dlp_8h_dlp_solve_lp>` - solve the linear program

* :ref:`dlp_information <doxid-galahad__dlp_8h_dlp_information>` (optional) - recover information about the solution and solution process

* :ref:`dlp_terminate <doxid-galahad__dlp_8h_dlp_terminate>` - deallocate data structures

See the :ref:`examples <doxid-index_dlp_examples>` section for
illustrations of use.

callable functions
------------------

.. include:: dlp_functions.rst

available structures
--------------------

The package uses the structures
:ref:`dqp_control_type <doxid-structdqp__control__type>`,
:ref:`dqp_time_type <doxid-structdqp__time__type>` and
:ref:`dqp_inform_type <doxid-structdqp__inform__type>` provided by the
package :ref:`DQP <doxid-index_dqp>`.

|	:ref:`genindex`

.. _doxid-index_dlp_examples:

example calls
-------------

This is an example of how to use the package to solve a linear program;
the code is available in $GALAHAD/src/dlp/C/dlpt.c .
A variety of supported constraint matrix storage formats are shown,
and each problem is solved a second time with different values, reusing
the imported structure.

Notice that C-style indexing is used, and that this is flagged by setting
``control.f_indexing`` to ``false``. The floating-point type ``rpc_``
is set in ``galahad_precision.h`` to ``double`` by default, but to ``float``
if the preprocessor variable ``SINGLE`` is defined. Similarly, the integer
type ``ipc_`` from ``galahad_precision.h`` is set to ``int`` by default,
but to ``int64_t`` if the preprocessor variable ``INTEGER_64`` is defined.

.. include :: ../../../src/dlp/C/dlpt.c
   :code: C

This is the same example, but now fortran-style indexing is used;
the code is available in $GALAHAD/src/dlp/C/dlptf.c .

.. include :: ../../../src/dlp/C/dlptf.c
   :code: C
