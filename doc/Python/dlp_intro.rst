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

The options and inform dictionaries for the package are those for
the package DQP (see ``dqp.initialize`` and ``dqp.information``).
The default values of the options set by ``dlp.initialize``
differ from those for DQP only in that the required primal accuracies
options['stop_abs_p'] and options['stop_rel_p'] are $\epsilon^{1/2}$, where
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
which it is reduced are given by options['initial_perturbation'] and
options['perturbation_reduction']. After each perturbed problem has been
solved, an attempt is made to find the solution of the linear program
directly, by solving the linear equations defined by the constraints and
bounds that are active at the solution of the perturbed problem (a
"pounce"). If this fails, the solution of the perturbed problem is
extrapolated towards a zero perturbation for as long as its active set
remains unchanged; if the extrapolated point is optimal for the linear
program, it is accepted, and otherwise the perturbation is reduced and the
next perturbed problem is solved, warm started from the solution of the
last. The process fails if the perturbation falls below
options['final_perturbation'] before the solution of the linear program has
been found.

reference
---------

The basic algorithm for each perturbed problem is described in

  N. I. M. Gould and D. P. Robinson,
  ''A dual gradient-projection method for large-scale strictly-convex
  quadratic problems'',
  *Computational Optimization and Applications* **67(1)** (2017) 1-38.

call order
----------

The functions should be called in the following order, with
[] indicating an optional call

  ``dlp.initialize`` - provide default control parameters
  and set up initial data structures

  ``dlp.load`` - import control and matrix data structures

  ``dlp.solve_lp`` - solve the linear program

  [``dlp.information``] - recover information about the solution
  and solution process

  ``dlp.terminate`` - deallocate data structures

See the example code at the end of the functions section below for
illustrative calls.

array indexing
--------------

Indices follow the Python convention, that is, they start from 0.
