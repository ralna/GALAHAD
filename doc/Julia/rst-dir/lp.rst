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

The structure :ref:`lp_control_type <doxid-structlp__control__type>`
provides the control parameters of PRESOLVE, LPA, LPB and DLP. Those
of the other solvers, and of the scaling package SCALE, take their default
values, and may only be changed by reading a specification file with
:ref:`lp_read_specfile <doxid-galahad__lp_8h_lp_read_specfile>`.

.. include:: a_storage.rst

.. toctree::
	:hidden:

	lp_functions.rst

introduction to function calls
------------------------------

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

.. include:: irt.rst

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
the code is available in $GALAHAD/src/lp/Julia/test_lp.jl .
A variety of supported constraint matrix storage formats are shown,
and each problem is solved a second time with different values, reusing
the imported structure.

.. include :: ../../../src/lp/Julia/test_lp.jl
   :code: julia
