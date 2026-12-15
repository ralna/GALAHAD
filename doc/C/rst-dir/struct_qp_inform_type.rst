.. index:: pair: struct; qp_inform_type
.. _doxid-structqp__inform__type:

qp_inform_type structure
------------------------

.. toctree::
	:hidden:


.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	#include <galahad_qp.h>
	
	struct qp_inform_type {
		// components
	
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`status<doxid-structqp__inform__type_status>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`alloc_status<doxid-structqp__inform__type_alloc_status>`;
		char :ref:`bad_alloc<doxid-structqp__inform__type_bad_alloc>`[81];
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`obj<doxid-structqp__inform__type_obj>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`primal_infeasibility<doxid-structqp__inform__type_primal_infeasibility>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`dual_infeasibility<doxid-structqp__inform__type_dual_infeasibility>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`complementary_slackness<doxid-structqp__inform__type_complementary_slackness>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`iter<doxid-structqp__inform__type_iter>`;
		struct :ref:`qp_time_type<doxid-structqp__time__type>` :ref:`time<doxid-structqp__inform__type_time>`;
		struct :ref:`presolve_inform_type<doxid-structpresolve__inform__type>` :ref:`presolve_inform<doxid-structqp__inform__type_presolve_inform>`;
		struct :ref:`qpa_inform_type<doxid-structqpa__inform__type>` :ref:`qpa_inform<doxid-structqp__inform__type_qpa_inform>`;
		struct :ref:`qpb_inform_type<doxid-structqpb__inform__type>` :ref:`qpb_inform<doxid-structqp__inform__type_qpb_inform>`;
		struct :ref:`cqp_inform_type<doxid-structcqp__inform__type>` :ref:`cqp_inform<doxid-structqp__inform__type_cqp_inform>`;
		struct :ref:`dqp_inform_type<doxid-structdqp__inform__type>` :ref:`dqp_inform<doxid-structqp__inform__type_dqp_inform>`;
	};
.. _details-structqp__inform__type:

detailed documentation
----------------------

inform derived type as a C struct

components
~~~~~~~~~~

.. index:: pair: variable; status
.. _doxid-structqp__inform__type_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` status

return status. See :ref:`qp_solve_qp <doxid-galahad__qp_8h_qp_solve_qp>` for details.

.. index:: pair: variable; alloc_status
.. _doxid-structqp__inform__type_alloc_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` alloc_status

the status of the last attempted allocation/deallocation

.. index:: pair: variable; bad_alloc
.. _doxid-structqp__inform__type_bad_alloc:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char bad_alloc[81]

the name of the array for which an allocation/deallocation error occurred

.. index:: pair: variable; obj
.. _doxid-structqp__inform__type_obj:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` obj

the value of the objective function at the best estimate of the solution determined by :ref:`qp_solve_qp <doxid-galahad__qp_8h_qp_solve_qp>`

.. index:: pair: variable; primal_infeasibility
.. _doxid-structqp__inform__type_primal_infeasibility:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` primal_infeasibility

the value of the primal infeasibility

.. index:: pair: variable; dual_infeasibility
.. _doxid-structqp__inform__type_dual_infeasibility:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` dual_infeasibility

the value of the dual infeasibility

.. index:: pair: variable; complementary_slackness
.. _doxid-structqp__inform__type_complementary_slackness:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` complementary_slackness

the value of the complementary slackness

.. index:: pair: variable; iter
.. _doxid-structqp__inform__type_iter:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` iter

the number of iterations required by the selected solver. For QPC and CDQP, this is the sum of the iterations performed by their component solvers

.. index:: pair: variable; time
.. _doxid-structqp__inform__type_time:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`qp_time_type<doxid-structqp__time__type>` time

timings (see above)

.. index:: pair: variable; presolve_inform
.. _doxid-structqp__inform__type_presolve_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`presolve_inform_type<doxid-structpresolve__inform__type>` presolve_inform

inform parameters for PRESOLVE

.. index:: pair: variable; qpa_inform
.. _doxid-structqp__inform__type_qpa_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`qpa_inform_type<doxid-structqpa__inform__type>` qpa_inform

inform parameters for QPA

.. index:: pair: variable; qpb_inform
.. _doxid-structqp__inform__type_qpb_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`qpb_inform_type<doxid-structqpb__inform__type>` qpb_inform

inform parameters for QPB

.. index:: pair: variable; cqp_inform
.. _doxid-structqp__inform__type_cqp_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`cqp_inform_type<doxid-structcqp__inform__type>` cqp_inform

inform parameters for CQP

.. index:: pair: variable; dqp_inform
.. _doxid-structqp__inform__type_dqp_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`dqp_inform_type<doxid-structdqp__inform__type>` dqp_inform

inform parameters for DQP
