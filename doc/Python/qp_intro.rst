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
``qp.initialize``.
If the solver "default" (or an empty string) is chosen, CQP is used if
options['convex'] is True, or if the Hessian is known to be positive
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
the warning inform['status'] = 2. Only the GALAHAD solvers are available in
quadruple precision.

The options dictionary returned by ``qp.initialize`` contains the control
options of PRESOLVE, QPA, QPB, CQP and DQP. Those of the other solvers,
and of the scaling package SCALE, take their default values.
