.. _doxid-index_lpqp:

GALAHAD LPQP package
====================

.. module:: galahad.lpqp

purpose
-------

The ``lpqp`` package converts the **quadratic program**
$$\mbox{minimize}\;\; \frac{1}{2} x^T H x + g^T x + f
\;\;\mbox{subject to}\;\; c_l \leq A x \leq c_u
\;\;\mbox{and}\;\; x_l \leq x \leq x_u$$
into the equivalent **l_1 penalty quadratic program**
$$\mbox{minimize}\;\; \frac{1}{2} x^T H x + g^T x + f
+ \rho \| \max( 0, c_l - A x, A x - c_u ) \|_1
\;\;\mbox{subject to}\;\; x_l \leq x \leq x_u$$
for a given penalty parameter $\rho > 0$, by introducing additional
non-negative "elastic" variables.

Currently, only the control and inform parameters are exposed;
these are provided and used by other GALAHAD packages with Julia interfaces,
most notably :ref:`l1qp <doxid-index_l1qp>`.

available structures
--------------------

.. include :: struct_lpqp_control_type.rst

.. include :: struct_lpqp_inform_type.rst

|	:ref:`genindex`
