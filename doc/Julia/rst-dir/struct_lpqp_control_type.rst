.. index:: pair: struct; lpqp_control_type
.. _doxid-structlpqp__control__type:

lpqp_control_type structure
---------------------------

.. toctree::
	:hidden:

.. ref-code-block:: julia
	:class: doxyrest-overview-code-block

        struct lpqp_control_type{T,INT}
          error::INT
          out::INT
          print_level::INT
          infinity::T
          space_critical::Bool
          deallocate_error_fatal::Bool
          h_output_format::NTuple{31,Cchar}
          a_output_format::NTuple{31,Cchar}
          prefix::NTuple{31,Cchar}

.. _details-structlpqp__control__type:

detailed documentation
----------------------

control derived type as a Julia structure

components
~~~~~~~~~~

.. index:: pair: variable; error
.. _doxid-structlpqp__control__type_error:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT error

error and warning diagnostics occur on stream error. The default is 6.

.. index:: pair: variable; out
.. _doxid-structlpqp__control__type_out:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT out

general output occurs on stream out. The default is 6.

.. index:: pair: variable; print_level
.. _doxid-structlpqp__control__type_print_level:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	INT print_level

the level of output required is specified by print_level

* $\leq$ 0 gives no output,

* = 1 gives a one-line summary for every iteration,

* = 2 gives a summary of the inner iteration for each iteration,

* $\geq$ 3 gives increasingly verbose (debugging) output

The default is 0.

.. index:: pair: variable; infinity
.. _doxid-structlpqp__control__type_infinity:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	T infinity

any bound larger than infinity in modulus will be regarded as infinite. The default is $10^{19}$.

.. index:: pair: variable; space_critical
.. _doxid-structlpqp__control__type_space_critical:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	Bool space_critical

if .space_critical true, every effort will be made to use as little space as possible. This may result in longer computation time. The default is false.

.. index:: pair: variable; deallocate_error_fatal
.. _doxid-structlpqp__control__type_deallocate_error_fatal:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	Bool deallocate_error_fatal

if .deallocate_error_fatal is true, any array/pointer deallocation error will terminate execution. Otherwise, computation will continue. The default is false.

.. index:: pair: variable; h_output_format
.. _doxid-structlpqp__control__type_h_output_format:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	NTuple{31,Cchar} h_output_format

output format for the problem Hessian, $H$; possible values are

* 'COORDINATE'

* 'SPARSE_BY_ROWS'

* 'DIAGONAL'

* 'NONE'

any other value defaults to 'SPARSE_BY_ROWS'. 'DIAGONAL' will result in an error if the matrix is not diagonal, while 'NONE' will do the same if the matrix has any nonzeros. The default is 'SPARSE_BY_ROWS'.

.. index:: pair: variable; a_output_format
.. _doxid-structlpqp__control__type_a_output_format:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	NTuple{31,Cchar} a_output_format

output format for the problem constraint Jacobian, $A$; possible values are

* 'COORDINATE'

* 'SPARSE_BY_ROWS'

any other value defaults to 'SPARSE_BY_ROWS'. The default is 'SPARSE_BY_ROWS'.

.. index:: pair: variable; prefix
.. _doxid-structlpqp__control__type_prefix:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

	NTuple{31,Cchar} prefix

all output lines will be prefixed by .prefix(2:LEN(TRIM(.prefix))-1) where .prefix contains the required string enclosed in quotes, e.g. "string" or 'string'. The default is "".
