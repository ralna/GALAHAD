.. index:: pair: struct; l1qp_inform_type
.. _doxid-structl1qp__inform__type:

l1qp_inform_type structure
--------------------------

.. toctree::
	:hidden:


.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	#include <galahad_l1qp.h>
	
	struct l1qp_inform_type {
		// components
	
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`status<doxid-structl1qp__inform__type_status>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`alloc_status<doxid-structl1qp__inform__type_alloc_status>`;
		char :ref:`bad_alloc<doxid-structl1qp__inform__type_bad_alloc>`[81];
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`factorization_status<doxid-structl1qp__inform__type_factorization_status>`;
		int64_t :ref:`factorization_integer<doxid-structl1qp__inform__type_factorization_integer>`;
		int64_t :ref:`factorization_real<doxid-structl1qp__inform__type_factorization_real>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`threads<doxid-structl1qp__inform__type_threads>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`obj<doxid-structl1qp__inform__type_obj>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`primal_infeasibility<doxid-structl1qp__inform__type_primal_infeasibility>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`dual_infeasibility<doxid-structl1qp__inform__type_dual_infeasibility>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`complementary_slackness<doxid-structl1qp__inform__type_complementary_slackness>`;
		bool :ref:`feasible<doxid-structl1qp__inform__type_feasible>`;
		struct :ref:`l1qp_time_type<doxid-structl1qp__time__type>` :ref:`time<doxid-structl1qp__inform__type_time>`;
		struct :ref:`lpqp_inform_type<doxid-structlpqp__inform__type>` :ref:`lpqp_inform<doxid-structl1qp__inform__type_lpqp_inform>`;
		struct :ref:`cqp_inform_type<doxid-structcqp__inform__type>` :ref:`cqp_inform<doxid-structl1qp__inform__type_cqp_inform>`;
		struct :ref:`dqp_inform_type<doxid-structdqp__inform__type>` :ref:`dqp_inform<doxid-structl1qp__inform__type_dqp_inform>`;
		struct :ref:`cro_inform_type<doxid-structcro__inform__type>` :ref:`cro_inform<doxid-structl1qp__inform__type_cro_inform>`;
		struct :ref:`rpd_inform_type<doxid-structrpd__inform__type>` :ref:`rpd_inform<doxid-structl1qp__inform__type_rpd_inform>`;
	};
.. _details-structl1qp__inform__type:

detailed documentation
----------------------

inform derived type as a C struct

components
~~~~~~~~~~

.. index:: pair: variable; status
.. _doxid-structl1qp__inform__type_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` status

return status. See :ref:`l1qp_solve_qp <doxid-galahad__l1qp_8h_l1qp_solve_qp>` for details.

.. index:: pair: variable; alloc_status
.. _doxid-structl1qp__inform__type_alloc_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` alloc_status

the status of the last attempted allocation/deallocation.

.. index:: pair: variable; bad_alloc
.. _doxid-structl1qp__inform__type_bad_alloc:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char bad_alloc[81]

the name of the array for which an allocation/deallocation error occurred.

.. index:: pair: variable; factorization_status
.. _doxid-structl1qp__inform__type_factorization_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` factorization_status

the return status from the factorization

.. index:: pair: variable; factorization_integer
.. _doxid-structl1qp__inform__type_factorization_integer:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	int64_t factorization_integer

the total integer workspace required for the factorization

.. index:: pair: variable; factorization_real
.. _doxid-structl1qp__inform__type_factorization_real:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	int64_t factorization_real

the total real workspace required for the factorization

.. index:: pair: variable; threads
.. _doxid-structl1qp__inform__type_threads:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` threads

the number of threads used

.. index:: pair: variable; obj
.. _doxid-structl1qp__inform__type_obj:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` obj

the value of the objective function (including the penalty term when control.rho > 0) at the best estimate of the solution determined by L1QP_solve

.. index:: pair: variable; primal_infeasibility
.. _doxid-structl1qp__inform__type_primal_infeasibility:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` primal_infeasibility

the value of the primal infeasibility

.. index:: pair: variable; dual_infeasibility
.. _doxid-structl1qp__inform__type_dual_infeasibility:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` dual_infeasibility

the value of the dual infeasibility

.. index:: pair: variable; complementary_slackness
.. _doxid-structl1qp__inform__type_complementary_slackness:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` complementary_slackness

the value of the complementary slackness

.. index:: pair: variable; feasible
.. _doxid-structl1qp__inform__type_feasible:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool feasible

is the returned "solution" feasible?

.. index:: pair: variable; time
.. _doxid-structl1qp__inform__type_time:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`l1qp_time_type<doxid-structl1qp__time__type>` time

timings (see above)

.. index:: pair: variable; lpqp_inform
.. _doxid-structl1qp__inform__type_lpqp_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`lpqp_inform_type<doxid-structlpqp__inform__type>` lpqp_inform

inform parameters for LPQP

.. index:: pair: variable; cqp_inform
.. _doxid-structl1qp__inform__type_cqp_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`cqp_inform_type<doxid-structcqp__inform__type>` cqp_inform

inform parameters for CQP

.. index:: pair: variable; dqp_inform
.. _doxid-structl1qp__inform__type_dqp_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`dqp_inform_type<doxid-structdqp__inform__type>` dqp_inform

inform parameters for DLP/DQP

.. index:: pair: variable; cro_inform
.. _doxid-structl1qp__inform__type_cro_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`cro_inform_type<doxid-structcro__inform__type>` cro_inform

inform parameters for CRO

.. index:: pair: variable; rpd_inform
.. _doxid-structl1qp__inform__type_rpd_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`rpd_inform_type<doxid-structrpd__inform__type>` rpd_inform

inform parameters for RPD
