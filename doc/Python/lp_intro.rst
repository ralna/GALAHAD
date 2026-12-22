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
``lp.initialize``.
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
must be obtained separately (see the documentation for ``lpa``). The
solvers Clarabel and SCS terminate with a solution of reduced accuracy
if they are unable to achieve the accuracy requested; this is flagged by
the warning inform['status'] = 2. Only the GALAHAD solvers are available
in quadruple precision.

The options dictionary returned by ``lp.initialize`` contains the control
options of PRESOLVE, LPA, LPB and DLP. Those of the other solvers,
and of the scaling package SCALE, take their default values.
