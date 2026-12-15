.. index:: pair: struct; qp_time_type
.. _doxid-structqp__time__type:

qp_time_type structure
----------------------

.. toctree::
	:hidden:


.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	#include <galahad_qp.h>
	
	struct qp_time_type {
		// components
	
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`total<doxid-structqp__time__type_total>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`presolve<doxid-structqp__time__type_presolve>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`scale<doxid-structqp__time__type_scale>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`solve<doxid-structqp__time__type_solve>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`clock_total<doxid-structqp__time__type_clock_total>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`clock_presolve<doxid-structqp__time__type_clock_presolve>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`clock_scale<doxid-structqp__time__type_clock_scale>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`clock_solve<doxid-structqp__time__type_clock_solve>`;
	};
.. _details-structqp__time__type:

detailed documentation
----------------------

time derived type as a C struct

components
~~~~~~~~~~

.. index:: pair: variable; total
.. _doxid-structqp__time__type_total:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` total

the total CPU time spent in the package

.. index:: pair: variable; presolve
.. _doxid-structqp__time__type_presolve:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` presolve

the CPU time spent presolving the problem

.. index:: pair: variable; scale
.. _doxid-structqp__time__type_scale:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` scale

the CPU time spent scaling the problem

.. index:: pair: variable; solve
.. _doxid-structqp__time__type_solve:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` solve

the CPU time spent in the optimization

.. index:: pair: variable; clock_total
.. _doxid-structqp__time__type_clock_total:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` clock_total

the total clock time spent in the package

.. index:: pair: variable; clock_presolve
.. _doxid-structqp__time__type_clock_presolve:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` clock_presolve

the clock time spent presolving the problem

.. index:: pair: variable; clock_scale
.. _doxid-structqp__time__type_clock_scale:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` clock_scale

the clock time spent scaling the problem

.. index:: pair: variable; clock_solve
.. _doxid-structqp__time__type_clock_solve:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` clock_solve

the clock time spent in the optimization
