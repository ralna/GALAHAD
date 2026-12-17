.. index:: pair: struct; qp_inform_type
.. _doxid-structqp__inform__type:

qp_inform_type structure
------------------------

.. toctree::
	:hidden:

.. ref-code-block:: julia
	:class: doxyrest-overview-code-block

        struct qp_inform_type{T,INT}
          status::INT
          alloc_status::INT
          bad_alloc::NTuple{81,Cchar}
          obj::T
          primal_infeasibility::T
          dual_infeasibility::T
          complementary_slackness::T
          iter::INT
          time::qp_time_type{T}
          presolve_inform::presolve_inform_type{INT}
          qpa_inform::qpa_inform_type{T,INT}
          qpb_inform::qpb_inform_type{T,INT}
          cqp_inform::cqp_inform_type{T,INT}
          dqp_inform::dqp_inform_type{T,INT}

.. _details-structqp__inform__type:

detailed documentation
----------------------

inform derived type as a Julia structure

components
~~~~~~~~~~

.. index:: pair: variable; status
.. _doxid-structqp__inform__type_status:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT status

return status. See :ref:`qp_solve_qp <doxid-galahad__qp_8h_qp_solve_qp>` for details.

.. index:: pair: variable; alloc_status
.. _doxid-structqp__inform__type_alloc_status:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT alloc_status

the status of the last attempted allocation/deallocation

.. index:: pair: variable; bad_alloc
.. _doxid-structqp__inform__type_bad_alloc:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	NTuple{81,Cchar} bad_alloc

the name of the array for which an allocation/deallocation error occurred

.. index:: pair: variable; obj
.. _doxid-structqp__inform__type_obj:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T obj

the value of the objective function at the best estimate of the solution determined by :ref:`qp_solve_qp <doxid-galahad__qp_8h_qp_solve_qp>`

.. index:: pair: variable; primal_infeasibility
.. _doxid-structqp__inform__type_primal_infeasibility:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T primal_infeasibility

the value of the primal infeasibility

.. index:: pair: variable; dual_infeasibility
.. _doxid-structqp__inform__type_dual_infeasibility:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T dual_infeasibility

the value of the dual infeasibility

.. index:: pair: variable; complementary_slackness
.. _doxid-structqp__inform__type_complementary_slackness:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T complementary_slackness

the value of the complementary slackness

.. index:: pair: variable; iter
.. _doxid-structqp__inform__type_iter:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT iter

the number of iterations required by the selected solver. For QPC and CDQP, this is the sum of the iterations performed by their component solvers

.. index:: pair: variable; time
.. _doxid-structqp__inform__type_time:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`qp_time_type<doxid-structqp__time__type>` time

timings (see above)

.. index:: pair: variable; presolve_inform
.. _doxid-structqp__inform__type_presolve_inform:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`presolve_inform_type<doxid-structpresolve__inform__type>` presolve_inform

inform parameters for PRESOLVE

.. index:: pair: variable; qpa_inform
.. _doxid-structqp__inform__type_qpa_inform:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`qpa_inform_type<doxid-structqpa__inform__type>` qpa_inform

inform parameters for QPA

.. index:: pair: variable; qpb_inform
.. _doxid-structqp__inform__type_qpb_inform:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`qpb_inform_type<doxid-structqpb__inform__type>` qpb_inform

inform parameters for QPB

.. index:: pair: variable; cqp_inform
.. _doxid-structqp__inform__type_cqp_inform:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`cqp_inform_type<doxid-structcqp__inform__type>` cqp_inform

inform parameters for CQP

.. index:: pair: variable; dqp_inform
.. _doxid-structqp__inform__type_dqp_inform:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`dqp_inform_type<doxid-structdqp__inform__type>` dqp_inform

inform parameters for DQP
