.. index:: pair: struct; qp_time_type
.. _doxid-structqp__time__type:

qp_time_type structure
----------------------

.. toctree::
	:hidden:

.. ref-code-block:: julia
	:class: doxyrest-overview-code-block

        struct qp_time_type{T}
          total::T
          presolve::T
          scale::T
          solve::T
          clock_total::T
          clock_presolve::T
          clock_scale::T
          clock_solve::T

.. _details-structqp__time__type:

detailed documentation
----------------------

time derived type as a Julia structure

components
~~~~~~~~~~

.. index:: pair: variable; total
.. _doxid-structqp__time__type_total:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T total

the total CPU time spent in the package

.. index:: pair: variable; presolve
.. _doxid-structqp__time__type_presolve:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T presolve

the CPU time spent presolving the problem

.. index:: pair: variable; scale
.. _doxid-structqp__time__type_scale:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T scale

the CPU time spent scaling the problem

.. index:: pair: variable; solve
.. _doxid-structqp__time__type_solve:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T solve

the CPU time spent in the optimization

.. index:: pair: variable; clock_total
.. _doxid-structqp__time__type_clock_total:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T clock_total

the total clock time spent in the package

.. index:: pair: variable; clock_presolve
.. _doxid-structqp__time__type_clock_presolve:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T clock_presolve

the clock time spent presolving the problem

.. index:: pair: variable; clock_scale
.. _doxid-structqp__time__type_clock_scale:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T clock_scale

the clock time spent scaling the problem

.. index:: pair: variable; clock_solve
.. _doxid-structqp__time__type_clock_solve:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T clock_solve

the clock time spent in the optimization
