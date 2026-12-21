.. index:: pair: struct; lp_inform_type
.. _doxid-structlp__inform__type:

lp_inform_type structure
------------------------

.. toctree::
	:hidden:


.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	#include <galahad_lp.h>
	
	struct lp_inform_type {
		// components
	
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`status<doxid-structlp__inform__type_status>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`alloc_status<doxid-structlp__inform__type_alloc_status>`;
		char :ref:`bad_alloc<doxid-structlp__inform__type_bad_alloc>`[81];
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`obj<doxid-structlp__inform__type_obj>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`primal_infeasibility<doxid-structlp__inform__type_primal_infeasibility>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`dual_infeasibility<doxid-structlp__inform__type_dual_infeasibility>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`complementary_slackness<doxid-structlp__inform__type_complementary_slackness>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`iter<doxid-structlp__inform__type_iter>`;
		struct :ref:`lp_time_type<doxid-structlp__time__type>` :ref:`time<doxid-structlp__inform__type_time>`;
		struct :ref:`presolve_inform_type<doxid-structpresolve__inform__type>` :ref:`presolve_inform<doxid-structlp__inform__type_presolve_inform>`;
		struct :ref:`lpa_inform_type<doxid-structlpa__inform__type>` :ref:`lpa_inform<doxid-structlp__inform__type_lpa_inform>`;
		struct :ref:`lpb_inform_type<doxid-structlpb__inform__type>` :ref:`lpb_inform<doxid-structlp__inform__type_lpb_inform>`;
		struct :ref:`dqp_inform_type<doxid-structdqp__inform__type>` :ref:`dlp_inform<doxid-structlp__inform__type_dlp_inform>`;
	};
.. _details-structlp__inform__type:

detailed documentation
----------------------

inform derived type as a C struct

components
~~~~~~~~~~

.. index:: pair: variable; status
.. _doxid-structlp__inform__type_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` status

return status. See :ref:`lp_solve_lp <doxid-galahad__lp_8h_lp_solve_lp>` for details.

.. index:: pair: variable; alloc_status
.. _doxid-structlp__inform__type_alloc_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` alloc_status

the status of the last attempted allocation/deallocation

.. index:: pair: variable; bad_alloc
.. _doxid-structlp__inform__type_bad_alloc:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char bad_alloc[81]

the name of the array for which an allocation/deallocation error occurred

.. index:: pair: variable; obj
.. _doxid-structlp__inform__type_obj:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` obj

the value of the objective function at the best estimate of the solution determined by :ref:`lp_solve_lp <doxid-galahad__lp_8h_lp_solve_lp>`

.. index:: pair: variable; primal_infeasibility
.. _doxid-structlp__inform__type_primal_infeasibility:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` primal_infeasibility

the value of the primal infeasibility

.. index:: pair: variable; dual_infeasibility
.. _doxid-structlp__inform__type_dual_infeasibility:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` dual_infeasibility

the value of the dual infeasibility

.. index:: pair: variable; complementary_slackness
.. _doxid-structlp__inform__type_complementary_slackness:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` complementary_slackness

the value of the complementary slackness

.. index:: pair: variable; iter
.. _doxid-structlp__inform__type_iter:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` iter

the number of iterations required by the selected solver

.. index:: pair: variable; time
.. _doxid-structlp__inform__type_time:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`lp_time_type<doxid-structlp__time__type>` time

timings (see above)

.. index:: pair: variable; presolve_inform
.. _doxid-structlp__inform__type_presolve_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`presolve_inform_type<doxid-structpresolve__inform__type>` presolve_inform

inform parameters for PRESOLVE

.. index:: pair: variable; lpa_inform
.. _doxid-structlp__inform__type_lpa_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`lpa_inform_type<doxid-structlpa__inform__type>` lpa_inform

inform parameters for LPA

.. index:: pair: variable; lpb_inform
.. _doxid-structlp__inform__type_lpb_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`lpb_inform_type<doxid-structlpb__inform__type>` lpb_inform

inform parameters for LPB

.. index:: pair: variable; dlp_inform
.. _doxid-structlp__inform__type_dlp_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`dqp_inform_type<doxid-structdqp__inform__type>` dlp_inform

inform parameters for DLP (whose inform type is that of DQP)
