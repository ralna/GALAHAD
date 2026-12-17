.. index:: pair: struct; qp_control_type
.. _doxid-structqp__control__type:

qp_control_type structure
-------------------------

.. toctree::
	:hidden:

.. ref-code-block:: julia
	:class: doxyrest-overview-code-block

        struct qp_control_type{T,INT}
          f_indexing::Bool
          error::INT
          out::INT
          print_level::INT
          scale::INT
          sif_file_device::INT
          infinity::T
          presolve::Bool
          convex::Bool
          space_critical::Bool
          deallocate_error_fatal::Bool
          generate_sif_file::Bool
          sif_file_name::NTuple{31,Cchar}
          prefix::NTuple{31,Cchar}
          presolve_control::presolve_control_type{T,INT}
          qpa_control::qpa_control_type{T,INT}
          qpb_control::qpb_control_type{T,INT}
          cqp_control::cqp_control_type{T,INT}
          dqp_control::dqp_control_type{T,INT}

.. _details-structqp__control__type:

detailed documentation
----------------------

control derived type as a Julia structure. Default values are those set by :ref:`qp_initialize <doxid-galahad__qp_8h_qp_initialize>`. Control parameters for the solvers "qpc" and "cdqp", the external solvers and the scaling package SCALE are not available as Julia structures; they take their default values, and may only be changed through a specification file (see :ref:`qp_read_specfile <doxid-galahad__qp_8h_qp_read_specfile>`).

components
~~~~~~~~~~

.. index:: pair: variable; f_indexing
.. _doxid-structqp__control__type_f_indexing:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	Bool f_indexing

use C or Fortran sparse matrix indexing

.. index:: pair: variable; error
.. _doxid-structqp__control__type_error:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT error

error and warning diagnostics occur on stream error. The default is 6.

.. index:: pair: variable; out
.. _doxid-structqp__control__type_out:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT out

general output occurs on stream out. The default is 6.

.. index:: pair: variable; print_level
.. _doxid-structqp__control__type_print_level:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT print_level

the level of output required is specified by print_level. The default is 0.

.. index:: pair: variable; scale
.. _doxid-structqp__control__type_scale:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT scale

scaling is controlled by scale. Possible values are:

* 0 no scaling

* 1 scale to try to map all variables and constraints to [0,1]

* 2 normalize rows of K = ( H A^T ; A 0 ) using Curtis and Reid's symmetric method

* 3 normalize rows and columns of A using Curtis and Reid's unsymmetric method

* 4 normalize rows of A so that each has one-norm close to 1

* 5 normalize rows of K (cf 2) then normalize rows of A (cf 4)

* 6 normalize rows and columns of A (cf 3) then normalize rows of A (cf 4)

* 7 normalize rows and columns using Sinkhorn-Knopp equilibration

* <0 apply -(scale = 1-7) above but before trying presolve

The default is 0.

.. index:: pair: variable; sif_file_device
.. _doxid-structqp__control__type_sif_file_device:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT sif_file_device

specifies the unit number to write generated SIF file describing the current problem. The default is 52.

.. index:: pair: variable; infinity
.. _doxid-structqp__control__type_infinity:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T infinity

any bound larger than infinity in modulus will be regarded as infinite. The default is $10^{19}$.

.. index:: pair: variable; presolve
.. _doxid-structqp__control__type_presolve:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	Bool presolve

if presolve is true, the problem will be simplified by calling GALAHAD's presolve package. The default is false.

.. index:: pair: variable; convex
.. _doxid-structqp__control__type_convex:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	Bool convex

if convex is true, the problem is known to be convex, and the solver "default" will use CQP rather than QPB. The problem is convex if the Hessian is positive semi-definite. N.B. if convex is true for a nonconvex problem, CQP may return a point that is not a local minimizer without warning. The default is false.

.. index:: pair: variable; space_critical
.. _doxid-structqp__control__type_space_critical:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	Bool space_critical

if space_critical is true, every effort will be made to use as little space as possible. This may result in longer computation time. The default is false.

.. index:: pair: variable; deallocate_error_fatal
.. _doxid-structqp__control__type_deallocate_error_fatal:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	Bool deallocate_error_fatal

if deallocate_error_fatal is true, any array/pointer deallocation error will terminate execution. Otherwise, computation will continue. The default is false.

.. index:: pair: variable; generate_sif_file
.. _doxid-structqp__control__type_generate_sif_file:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	Bool generate_sif_file

if generate_sif_file is true, a SIF file describing the current problem is to be generated. The default is false.

.. index:: pair: variable; sif_file_name
.. _doxid-structqp__control__type_sif_file_name:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	NTuple{31,Cchar} sif_file_name

name of generated SIF file containing input problem. The default is "QPPROB.SIF".

.. index:: pair: variable; prefix
.. _doxid-structqp__control__type_prefix:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	NTuple{31,Cchar} prefix

all output lines will be prefixed by prefix(2:LEN(TRIM(.prefix))-1) where prefix contains the required string enclosed in quotes, e.g. "string" or 'string'. The default is "".

.. index:: pair: variable; presolve_control
.. _doxid-structqp__control__type_presolve_control:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`presolve_control_type<doxid-structpresolve__control__type>` presolve_control

control parameters for PRESOLVE. The defaults are those for PRESOLVE.

.. index:: pair: variable; qpa_control
.. _doxid-structqp__control__type_qpa_control:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`qpa_control_type<doxid-structqpa__control__type>` qpa_control

control parameters for QPA. These are used by the solver "qpa". If it is selected by qp_initialize, the defaults are those for QPA, except that prefix is '" - QPA:"'.

.. index:: pair: variable; qpb_control
.. _doxid-structqp__control__type_qpb_control:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`qpb_control_type<doxid-structqpb__control__type>` qpb_control

control parameters for QPB. These are used by the solvers "qpb" and "default". If one of them is selected by qp_initialize, the defaults are those for QPB, except that prefix is '" - QPB:"'.

.. index:: pair: variable; cqp_control
.. _doxid-structqp__control__type_cqp_control:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`cqp_control_type<doxid-structcqp__control__type>` cqp_control

control parameters for CQP. These are used by the solvers "cqp" and "default". If one of them is selected by qp_initialize, the defaults are those for CQP, except that prefix is '" - CQP:"'.

.. index:: pair: variable; dqp_control
.. _doxid-structqp__control__type_dqp_control:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	struct :ref:`dqp_control_type<doxid-structdqp__control__type>` dqp_control

control parameters for DQP. These are used by the solver "dqp". If it is selected by qp_initialize, the defaults are those for DQP, except that prefix is '" - DQP:"'.
