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

The structure :ref:`qp_control_type <doxid-structqp__control__type>`
provides the control parameters of PRESOLVE, QPA, QPB, CQP and DQP. Those
of the other solvers, and of the scaling package SCALE, take their default
values, and may only be changed by reading a specification file with
:ref:`qp_read_specfile <doxid-galahad__qp_8h_qp_read_specfile>`.

.. include:: ahc_storage.rst

.. toctree::
	:hidden:

	qp_functions.rst

introduction to function calls
------------------------------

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

.. include:: irt.rst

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
the code is available in $GALAHAD/src/qp/Julia/test_qp.jl .
A variety of supported Hessian and constraint matrix storage formats are shown,
and each problem is solved a second time with different values, reusing the
imported structure.

.. include :: ../../../src/qp/Julia/test_qp.jl
   :code: julia
