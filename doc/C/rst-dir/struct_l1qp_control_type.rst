.. index:: pair: struct; l1qp_control_type
.. _doxid-structl1qp__control__type:

l1qp_control_type structure
---------------------------

.. toctree::
	:hidden:


.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	#include <galahad_l1qp.h>
	
	struct l1qp_control_type {
		// components
	
		bool :ref:`f_indexing<doxid-structl1qp__control__type_f_indexing>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`error<doxid-structl1qp__control__type_error>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`out<doxid-structl1qp__control__type_out>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`print_level<doxid-structl1qp__control__type_print_level>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`restore_problem<doxid-structl1qp__control__type_restore_problem>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`sif_file_device<doxid-structl1qp__control__type_sif_file_device>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`qplib_file_device<doxid-structl1qp__control__type_qplib_file_device>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`converted_sif_file_device<doxid-structl1qp__control__type_converted_sif_file_device>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`converted_qplib_file_device<doxid-structl1qp__control__type_converted_qplib_file_device>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`infinity<doxid-structl1qp__control__type_infinity>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`stop_abs_p<doxid-structl1qp__control__type_stop_abs_p>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`stop_rel_p<doxid-structl1qp__control__type_stop_rel_p>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`stop_abs_d<doxid-structl1qp__control__type_stop_abs_d>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`stop_rel_d<doxid-structl1qp__control__type_stop_rel_d>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`stop_abs_c<doxid-structl1qp__control__type_stop_abs_c>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`stop_rel_c<doxid-structl1qp__control__type_stop_rel_c>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`identical_bounds_tol<doxid-structl1qp__control__type_identical_bounds_tol>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`rho<doxid-structl1qp__control__type_rho>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`cpu_time_limit<doxid-structl1qp__control__type_cpu_time_limit>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`clock_time_limit<doxid-structl1qp__control__type_clock_time_limit>`;
		bool :ref:`treat_zero_bounds_as_general<doxid-structl1qp__control__type_treat_zero_bounds_as_general>`;
		bool :ref:`crossover<doxid-structl1qp__control__type_crossover>`;
		bool :ref:`refine<doxid-structl1qp__control__type_refine>`;
		bool :ref:`space_critical<doxid-structl1qp__control__type_space_critical>`;
		bool :ref:`deallocate_error_fatal<doxid-structl1qp__control__type_deallocate_error_fatal>`;
		bool :ref:`generate_sif_file<doxid-structl1qp__control__type_generate_sif_file>`;
		bool :ref:`generate_qplib_file<doxid-structl1qp__control__type_generate_qplib_file>`;
		bool :ref:`generate_converted_sif_file<doxid-structl1qp__control__type_generate_converted_sif_file>`;
		bool :ref:`generate_converted_qplib_file<doxid-structl1qp__control__type_generate_converted_qplib_file>`;
		char :ref:`sif_file_name<doxid-structl1qp__control__type_sif_file_name>`[31];
		char :ref:`qplib_file_name<doxid-structl1qp__control__type_qplib_file_name>`[31];
		char :ref:`converted_sif_file_name<doxid-structl1qp__control__type_converted_sif_file_name>`[31];
		char :ref:`converted_qplib_file_name<doxid-structl1qp__control__type_converted_qplib_file_name>`[31];
		char :ref:`prefix<doxid-structl1qp__control__type_prefix>`[31];
		struct :ref:`lpqp_control_type<doxid-structlpqp__control__type>` :ref:`lpqp_control<doxid-structl1qp__control__type_lpqp_control>`;
		struct :ref:`cqp_control_type<doxid-structcqp__control__type>` :ref:`cqp_control<doxid-structl1qp__control__type_cqp_control>`;
		struct :ref:`cro_control_type<doxid-structcro__control__type>` :ref:`cro_control<doxid-structl1qp__control__type_cro_control>`;
		struct :ref:`dqp_control_type<doxid-structdqp__control__type>` :ref:`dlp_control<doxid-structl1qp__control__type_dlp_control>`;
		struct :ref:`dqp_control_type<doxid-structdqp__control__type>` :ref:`dqp_control<doxid-structl1qp__control__type_dqp_control>`;
	};
.. _details-structl1qp__control__type:

detailed documentation
----------------------

control derived type as a C struct. Default values are those set by :ref:`l1qp_initialize <doxid-galahad__l1qp_8h_l1qp_initialize>`.

components
~~~~~~~~~~

.. index:: pair: variable; f_indexing
.. _doxid-structl1qp__control__type_f_indexing:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool f_indexing

use C or Fortran sparse matrix indexing. The default is false (C indexing).

.. index:: pair: variable; error
.. _doxid-structl1qp__control__type_error:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` error

error and warning diagnostics occur on stream error. The default is 6.

.. index:: pair: variable; out
.. _doxid-structl1qp__control__type_out:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` out

general output occurs on stream out. The default is 6.

.. index:: pair: variable; print_level
.. _doxid-structl1qp__control__type_print_level:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` print_level

the level of output required is specified by print_level

* $\leq$ 0 gives no output,

* $\geq$ 1 gives a summary of the progress of the solution process, and larger values give increasing detail.

The default is 0.

.. index:: pair: variable; restore_problem
.. _doxid-structl1qp__control__type_restore_problem:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` restore_problem

indicate whether and how much of the input problem should be restored on output. Possible values are

* 0 nothing restored

* 1 scalar and vector parameters

* 2 all parameters

The default is 2.

.. index:: pair: variable; sif_file_device
.. _doxid-structl1qp__control__type_sif_file_device:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` sif_file_device

specifies the unit number to write generated SIF file describing the current problem. The default is 52.

.. index:: pair: variable; qplib_file_device
.. _doxid-structl1qp__control__type_qplib_file_device:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` qplib_file_device

specifies the unit number to write generated QPLIB file describing the current problem. The default is 53.

.. index:: pair: variable; converted_sif_file_device
.. _doxid-structl1qp__control__type_converted_sif_file_device:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` converted_sif_file_device

specifies the unit number to write generated SIF file describing the converted ($\ell_1$ penalty) problem. The default is 54.

.. index:: pair: variable; converted_qplib_file_device
.. _doxid-structl1qp__control__type_converted_qplib_file_device:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` converted_qplib_file_device

specifies the unit number to write generated QPLIB file describing the converted ($\ell_1$ penalty) problem. The default is 55.

.. index:: pair: variable; infinity
.. _doxid-structl1qp__control__type_infinity:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` infinity

any bound larger than infinity in modulus will be regarded as infinite. The default is $10^{19}$.

.. index:: pair: variable; stop_abs_p
.. _doxid-structl1qp__control__type_stop_abs_p:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` stop_abs_p

the required absolute accuracy for the primal infeasibility. This is passed to CQP unless the corresponding component of cqp_control is non-negative. The default is $10^{-5}$ ($10^{-3}$ for ``float`` reals).

.. index:: pair: variable; stop_rel_p
.. _doxid-structl1qp__control__type_stop_rel_p:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` stop_rel_p

the required relative accuracy for the primal infeasibility. This is passed to CQP unless the corresponding component of cqp_control is non-negative, and to DQP or DLP unless the corresponding component of dqp_control or dlp_control is non-negative. The default is $u$, where $u$ is the machine precision (``FLT_EPSILON`` for ``float`` reals, ``DBL_EPSILON`` for ``double``, and the corresponding value for ``__float128``).

.. index:: pair: variable; stop_abs_d
.. _doxid-structl1qp__control__type_stop_abs_d:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` stop_abs_d

the required absolute accuracy for the dual infeasibility, passed to the packages called in the same way as stop_abs_p. The default is $10^{-5}$ ($10^{-3}$ for ``float`` reals).

.. index:: pair: variable; stop_rel_d
.. _doxid-structl1qp__control__type_stop_rel_d:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` stop_rel_d

the required relative accuracy for the dual infeasibility, passed to the packages called in the same way as stop_rel_p. The default is $u$.

.. index:: pair: variable; stop_abs_c
.. _doxid-structl1qp__control__type_stop_abs_c:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` stop_abs_c

the required absolute accuracy for the complementary slackness, passed to the packages called in the same way as stop_abs_p. The default is $10^{-5}$ ($10^{-3}$ for ``float`` reals).

.. index:: pair: variable; stop_rel_c
.. _doxid-structl1qp__control__type_stop_rel_c:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` stop_rel_c

the required relative accuracy for the complementary slackness, passed to the packages called in the same way as stop_rel_p. The default is $u$.

.. index:: pair: variable; identical_bounds_tol
.. _doxid-structl1qp__control__type_identical_bounds_tol:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` identical_bounds_tol

any pair of constraint bounds $(c_l,c_u)$ or $(x_l,x_u)$ that are closer than identical_bounds_tol will be reset to the average of their values. The default is $u$.

.. index:: pair: variable; rho
.. _doxid-structl1qp__control__type_rho:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` rho

the penalty weight, $\rho$. The general constraints are not enforced explicitly, but instead included in the objective as a penalty term weighted by $\rho$ when $\rho > 0$. If $\rho \leq 0$, the general constraints are explicit (that is, there is no penalty term in the objective function). The default is 0.

.. index:: pair: variable; cpu_time_limit
.. _doxid-structl1qp__control__type_cpu_time_limit:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` cpu_time_limit

the maximum CPU time allowed (-ve means infinite). The default is -1.

.. index:: pair: variable; clock_time_limit
.. _doxid-structl1qp__control__type_clock_time_limit:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` clock_time_limit

the maximum elapsed clock time allowed (-ve means infinite). The default is -1.

.. index:: pair: variable; treat_zero_bounds_as_general
.. _doxid-structl1qp__control__type_treat_zero_bounds_as_general:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool treat_zero_bounds_as_general

any problem bound with the value zero will be treated as if it were a general value if true. The default is false.

.. index:: pair: variable; crossover
.. _doxid-structl1qp__control__type_crossover:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool crossover

if .crossover is true, cross over the solution to one defined by linearly-independent constraints if possible. The default is true.

.. index:: pair: variable; refine
.. _doxid-structl1qp__control__type_refine:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool refine

if .refine is true, apply the dual gradient-projection method to refine the solution. The default is false.

.. index:: pair: variable; space_critical
.. _doxid-structl1qp__control__type_space_critical:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool space_critical

if .space_critical true, every effort will be made to use as little space as possible. This may result in longer computation time. The default is false.

.. index:: pair: variable; deallocate_error_fatal
.. _doxid-structl1qp__control__type_deallocate_error_fatal:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool deallocate_error_fatal

if .deallocate_error_fatal is true, any array/pointer deallocation error will terminate execution. Otherwise, computation will continue. The default is false.

.. index:: pair: variable; generate_sif_file
.. _doxid-structl1qp__control__type_generate_sif_file:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool generate_sif_file

if .generate_sif_file is .true. if a SIF file describing the current problem is to be generated. The default is false.

.. index:: pair: variable; generate_qplib_file
.. _doxid-structl1qp__control__type_generate_qplib_file:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool generate_qplib_file

if .generate_qplib_file is .true. if a QPLIB file describing the current problem is to be generated. The default is false.

.. index:: pair: variable; generate_converted_sif_file
.. _doxid-structl1qp__control__type_generate_converted_sif_file:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool generate_converted_sif_file

if .generate_converted_sif_file is .true. if a SIF file describing the converted ($\ell_1$ penalty) problem is to be generated. The default is false.

.. index:: pair: variable; generate_converted_qplib_file
.. _doxid-structl1qp__control__type_generate_converted_qplib_file:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool generate_converted_qplib_file

if .generate_converted_qplib_file is .true. if a QPLIB file describing the converted ($\ell_1$ penalty) problem is to be generated. The default is false.

.. index:: pair: variable; sif_file_name
.. _doxid-structl1qp__control__type_sif_file_name:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char sif_file_name[31]

name of generated SIF file containing input problem. The default is "L1QPPROB.SIF".

.. index:: pair: variable; qplib_file_name
.. _doxid-structl1qp__control__type_qplib_file_name:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char qplib_file_name[31]

name of generated QPLIB file containing input problem. The default is "L1QPPROB.qplib".

.. index:: pair: variable; converted_sif_file_name
.. _doxid-structl1qp__control__type_converted_sif_file_name:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char converted_sif_file_name[31]

name of generated SIF file containing converted problem. The default is "L1QPCPROB.SIF".

.. index:: pair: variable; converted_qplib_file_name
.. _doxid-structl1qp__control__type_converted_qplib_file_name:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char converted_qplib_file_name[31]

name of generated QPLIB file containing converted problem. The default is "L1QPCPROB.qplib".

.. index:: pair: variable; prefix
.. _doxid-structl1qp__control__type_prefix:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char prefix[31]

all output lines will be prefixed by .prefix(2:LEN(TRIM(.prefix))-1) where .prefix contains the required string enclosed in quotes, e.g. "string" or 'string'. The default is "".

.. index:: pair: variable; lpqp_control
.. _doxid-structl1qp__control__type_lpqp_control:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`lpqp_control_type<doxid-structlpqp__control__type>` lpqp_control

control parameters for LPQP. The defaults are those for LPQP, except that prefix is '" -LPQP:"'.

.. index:: pair: variable; cqp_control
.. _doxid-structl1qp__control__type_cqp_control:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`cqp_control_type<doxid-structcqp__control__type>` cqp_control

control parameters for CQP. The defaults are those for CQP, except that prefix is '" - CQP:"', and stop_abs_p, stop_rel_p, stop_abs_d, stop_rel_d, stop_abs_c and stop_rel_c are -1, so that the corresponding components of l1qp_control_type are used instead.

.. index:: pair: variable; cro_control
.. _doxid-structl1qp__control__type_cro_control:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`cro_control_type<doxid-structcro__control__type>` cro_control

control parameters for CRO. The defaults are those for CRO, except that prefix is '" - CRO:"'.

.. index:: pair: variable; dlp_control
.. _doxid-structl1qp__control__type_dlp_control:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`dqp_control_type<doxid-structdqp__control__type>` dlp_control

control parameters for DLP, used to refine the solution of a linear program (that is, when $H = 0$). The components are those of dqp_control_type, and the defaults are those for DLP, except that prefix is '" - DLP:"', and stop_abs_p, stop_rel_p, stop_abs_d, stop_rel_d, stop_abs_c and stop_rel_c are -1, in which case each absolute tolerance is replaced by half the corresponding measure achieved by CQP, and each relative tolerance by the corresponding component of l1qp_control_type.

.. index:: pair: variable; dqp_control
.. _doxid-structl1qp__control__type_dqp_control:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`dqp_control_type<doxid-structdqp__control__type>` dqp_control

control parameters for DQP, used to refine the solution of a problem with $H \neq 0$. The defaults are those for DQP, except that prefix is '" - DQP:"', and stop_abs_p, stop_rel_p, stop_abs_d, stop_rel_d, stop_abs_c and stop_rel_c are -1, with the same meaning as for dlp_control.
