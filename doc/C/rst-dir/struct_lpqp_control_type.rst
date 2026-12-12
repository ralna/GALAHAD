.. index:: pair: struct; lpqp_control_type
.. _doxid-structlpqp__control__type:

lpqp_control_type structure
---------------------------

.. toctree::
	:hidden:


.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	#include <galahad_lpqp.h>
	
	struct lpqp_control_type {
		// components
	
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`error<doxid-structlpqp__control__type_error>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`out<doxid-structlpqp__control__type_out>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`print_level<doxid-structlpqp__control__type_print_level>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`infinity<doxid-structlpqp__control__type_infinity>`;
		bool :ref:`space_critical<doxid-structlpqp__control__type_space_critical>`;
		bool :ref:`deallocate_error_fatal<doxid-structlpqp__control__type_deallocate_error_fatal>`;
		char :ref:`h_output_format<doxid-structlpqp__control__type_h_output_format>`[31];
		char :ref:`a_output_format<doxid-structlpqp__control__type_a_output_format>`[31];
		char :ref:`prefix<doxid-structlpqp__control__type_prefix>`[31];
	};
.. _details-structlpqp__control__type:

detailed documentation
----------------------

control derived type as a C struct

components
~~~~~~~~~~

.. index:: pair: variable; error
.. _doxid-structlpqp__control__type_error:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` error

error and warning diagnostics occur on stream error. The default is 6.

.. index:: pair: variable; out
.. _doxid-structlpqp__control__type_out:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` out

general output occurs on stream out. The default is 6.

.. index:: pair: variable; print_level
.. _doxid-structlpqp__control__type_print_level:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` print_level

the level of output required is specified by print_level

* $\leq$ 0 gives no output,

* = 1 gives a one-line summary for every iteration,

* = 2 gives a summary of the inner iteration for each iteration,

* $\geq$ 3 gives increasingly verbose (debugging) output

The default is 0.

.. index:: pair: variable; infinity
.. _doxid-structlpqp__control__type_infinity:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` infinity

any bound larger than infinity in modulus will be regarded as infinite. The default is $10^{19}$.

.. index:: pair: variable; space_critical
.. _doxid-structlpqp__control__type_space_critical:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool space_critical

if .space_critical true, every effort will be made to use as little space as possible. This may result in longer computation time. The default is false.

.. index:: pair: variable; deallocate_error_fatal
.. _doxid-structlpqp__control__type_deallocate_error_fatal:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool deallocate_error_fatal

if .deallocate_error_fatal is true, any array/pointer deallocation error will terminate execution. Otherwise, computation will continue. The default is false.

.. index:: pair: variable; h_output_format
.. _doxid-structlpqp__control__type_h_output_format:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char h_output_format[31]

output format for the problem Hessian, $H$; possible values are

* 'COORDINATE'

* 'SPARSE_BY_ROWS'

* 'DIAGONAL'

* 'NONE'

any other value defaults to 'SPARSE_BY_ROWS'. 'DIAGONAL' will result in an error if the matrix is not diagonal, while 'NONE' will do the same if the matrix has any nonzeros. The default is 'SPARSE_BY_ROWS'.

.. index:: pair: variable; a_output_format
.. _doxid-structlpqp__control__type_a_output_format:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char a_output_format[31]

output format for the problem constraint Jacobian, $A$; possible values are

* 'COORDINATE'

* 'SPARSE_BY_ROWS'

any other value defaults to 'SPARSE_BY_ROWS'. The default is 'SPARSE_BY_ROWS'.

.. index:: pair: variable; prefix
.. _doxid-structlpqp__control__type_prefix:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char prefix[31]

all output lines will be prefixed by .prefix(2:LEN(TRIM(.prefix))-1) where .prefix contains the required string enclosed in quotes, e.g. "string" or 'string'. The default is "".
