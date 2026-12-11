.. index:: pair: struct; lpqp_inform_type
.. _doxid-structlpqp__inform__type:

lpqp_inform_type structure
--------------------------

.. toctree::
	:hidden:


.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	#include <galahad_lpqp.h>
	
	struct lpqp_inform_type {
		// components
	
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`status<doxid-structlpqp__inform__type_status>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`alloc_status<doxid-structlpqp__inform__type_alloc_status>`;
		char :ref:`bad_alloc<doxid-structlpqp__inform__type_bad_alloc>`[81];
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`time<doxid-structlpqp__inform__type_time>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`clock_time<doxid-structlpqp__inform__type_clock_time>`;
	};
.. _details-structlpqp__inform__type:

detailed documentation
----------------------

inform derived type as a C struct

components
~~~~~~~~~~

.. index:: pair: variable; status
.. _doxid-structlpqp__inform__type_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` status

return status. Possible values are:

* **0** The call was successful.

* **-1** An allocation error occurred. A message indicating the offending array is written on unit control.error, and the returned allocation status and a string containing the name of the offending array are held in inform.alloc_status and inform.bad_alloc respectively.

* **-2** A deallocation error occurred. A message indicating the offending array is written on unit control.error and the returned allocation status and a string containing the name of the offending array are held in inform.alloc_status and inform.bad_alloc respectively.

* **-3** The restriction n > 0 or m >= 0 or a requirement that a matrix type contains a relevant string has been violated.

* **-5** The constraints appear to have no feasible point.

* **-23** An entry from the strict upper triangle of $H$ has been specified.

* **-24** An error was reported by the sorting routines.

* **-27** The requested facility has not yet been implemented.

* **-86** The Hessian is not diagonal, as required by h_output_format = 'DIAGONAL'.

* **-87** The Hessian is nonzero, but h_output_format = 'NONE'.

.. index:: pair: variable; alloc_status
.. _doxid-structlpqp__inform__type_alloc_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` alloc_status

the status of the last attempted allocation/deallocation

.. index:: pair: variable; bad_alloc
.. _doxid-structlpqp__inform__type_bad_alloc:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char bad_alloc[81]

the name of the array for which an allocation/deallocation error occurred

.. index:: pair: variable; time
.. _doxid-structlpqp__inform__type_time:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` time

the total CPU time spent in the package

.. index:: pair: variable; clock_time
.. _doxid-structlpqp__inform__type_clock_time:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` clock_time

the total clock time spent in the package
