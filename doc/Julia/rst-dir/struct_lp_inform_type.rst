.. index:: pair: struct; lp_inform_type
.. _doxid-structlp__inform__type:

lp_inform_type structure
------------------------

.. toctree::
	:hidden:

.. ref-code-block:: julia
	:class: doxyrest-overview-code-block

        struct lp_inform_type{T,INT}
          status::INT
          alloc_status::INT
          bad_alloc::NTuple{81,Cchar}
          obj::T
          primal_infeasibility::T
          dual_infeasibility::T
          complementary_slackness::T
          iter::INT
          time::lp_time_type{T}
          presolve_inform::presolve_inform_type{INT}
          lpa_inform::lpa_inform_type{T,INT}
          lpb_inform::lpb_inform_type{T,INT}
          dlp_inform::dqp_inform_type{T,INT}

.. _details-structlp__inform__type:

detailed documentation
----------------------

inform derived type as a Julia structure

components
~~~~~~~~~~

.. index:: pair: variable; status
.. _doxid-structlp__inform__type_status:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT status

return status. See :ref:`lp_solve_lp <doxid-galahad__lp_8h_lp_solve_lp>` for details.

.. index:: pair: variable; alloc_status
.. _doxid-structlp__inform__type_alloc_status:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT alloc_status

the status of the last attempted allocation/deallocation

.. index:: pair: variable; bad_alloc
.. _doxid-structlp__inform__type_bad_alloc:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	NTuple{81,Cchar} bad_alloc

the name of the array for which an allocation/deallocation error occurred

.. index:: pair: variable; obj
.. _doxid-structlp__inform__type_obj:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T obj

the value of the objective function at the best estimate of the solution determined by :ref:`lp_solve_lp <doxid-galahad__lp_8h_lp_solve_lp>`

.. index:: pair: variable; primal_infeasibility
.. _doxid-structlp__inform__type_primal_infeasibility:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T primal_infeasibility

the value of the primal infeasibility

.. index:: pair: variable; dual_infeasibility
.. _doxid-structlp__inform__type_dual_infeasibility:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T dual_infeasibility

the value of the dual infeasibility

.. index:: pair: variable; complementary_slackness
.. _doxid-structlp__inform__type_complementary_slackness:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T complementary_slackness

the value of the complementary slackness

.. index:: pair: variable; iter
.. _doxid-structlp__inform__type_iter:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT iter

the number of iterations required by the selected solver

.. index:: pair: variable; time
.. _doxid-structlp__inform__type_time:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`lp_time_type<doxid-structlp__time__type>` time

timings (see above)

.. index:: pair: variable; presolve_inform
.. _doxid-structlp__inform__type_presolve_inform:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`presolve_inform_type<doxid-structpresolve__inform__type>` presolve_inform

inform parameters for PRESOLVE

.. index:: pair: variable; lpa_inform
.. _doxid-structlp__inform__type_lpa_inform:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`lpa_inform_type<doxid-structlpa__inform__type>` lpa_inform

inform parameters for LPA

.. index:: pair: variable; lpb_inform
.. _doxid-structlp__inform__type_lpb_inform:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`lpb_inform_type<doxid-structlpb__inform__type>` lpb_inform

inform parameters for LPB

.. index:: pair: variable; dlp_inform
.. _doxid-structlp__inform__type_dlp_inform:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`dqp_inform_type<doxid-structdqp__inform__type>` dlp_inform

inform parameters for DLP (whose inform type is that of DQP)
