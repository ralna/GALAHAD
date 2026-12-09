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

.. include:: ahc_storage.rst

.. toctree::
	:hidden:

	l1qp_functions.rst

introduction to function calls
------------------------------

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

.. include:: irt.rst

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
($\rho = 10$); the code is available in $GALAHAD/src/l1qp/Julia/test_l1qp.jl .
A variety of supported Hessian and constraint matrix storage formats are shown,
and each problem is solved a second time with different values, reusing the
imported structure.

.. include :: ../../../src/l1qp/Julia/test_l1qp.jl
   :code: julia
