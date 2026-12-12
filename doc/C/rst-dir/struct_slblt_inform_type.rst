.. index:: pair: table; slblt_inform_type
.. _doxid-structslblt__inform__type:

slblt_inform_type structure
---------------------------

.. toctree::
	:hidden:

.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	#include <galahad_slblt.h>
	
	struct slblt_inform_type {
		// fields
	
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`status<doxid-structslblt__inform__type_status>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`matrix_dup<doxid-structslblt__inform__type_matrix_dup>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`matrix_missing_diag<doxid-structslblt__inform__type_matrix_missing_diag>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`matrix_outrange<doxid-structslblt__inform__type_matrix_outrange>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`matrix_rank<doxid-structslblt__inform__type_matrix_rank>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`maxdepth<doxid-structslblt__inform__type_maxdepth>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`maxfront<doxid-structslblt__inform__type_maxfront>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`maxsupernode<doxid-structslblt__inform__type_maxsupernode>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`num_delay<doxid-structslblt__inform__type_num_delay>`;
		int64_t :ref:`num_factor<doxid-structslblt__inform__type_num_factor>`;
		int64_t :ref:`num_flops<doxid-structslblt__inform__type_num_flops>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`num_neg<doxid-structslblt__inform__type_num_neg>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`num_sup<doxid-structslblt__inform__type_num_sup>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`num_two<doxid-structslblt__inform__type_num_two>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`alloc_status<doxid-structslblt__inform__type_alloc_status>`;
		char :ref:`bad_alloc<doxid-structslblt__inform__type_bad_alloc>`[81];
		struct :ref:`nodend_inform_type<doxid-structnodend__inform__type>` :ref:`nodend_inform<doxid-structslblt__inform__type_nodend_inform>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`not_first_pass<doxid-structslblt__inform__type_not_first_pass>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`not_second_pass<doxid-structslblt__inform__type_not_second_pass>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`nparts<doxid-structslblt__inform__type_nparts>`;
		int64_t :ref:`flops<doxid-structslblt__inform__type_flops>`;
	};

.. _details-structslblt__inform__type:

detailed documentation
----------------------

inform derived type as a C struct

components
~~~~~~~~~~

.. index:: pair: variable; status
.. _doxid-structslblt__inform__type_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` status

the exit status. Possible values are:

* 0 success

* 1 out-of-range variable indices found and ignored in the input data;
  matrix_outrange is set to the number of such entries

* 2 duplicate entries found and summed in the input data; matrix_dup
  is set to the number of such entries

* 3 combination of 1 and 2

* 4 one or more diagonal entries of $A$ are missing

* 5 combination of 4 and 1 or 2

* 6 the matrix is found to be (structurally) singular during the analyse
  phase. This will overwrite any of the above warning flags

* 7 the matrix is found to be singular during the factorization phase

* 8 a matching-based scaling found as a side-effect of the
  matching-based ordering was ignored (consider setting scaling = 3)

* 50 OpenMP processor binding is disabled. Consider setting the
  environment variable OMP_PROC_BIND=true (this may affect performance
  on NUMA systems)

* -1 an allocation error occurred

* -3 one of the restrictions n >= 0 and ne >= 0 has been violated
  (or n has changed since the analysis), there is an error in ptr,
  all the entries are out of range, or the requested part of a
  partial solve is not recognised

* -20 posdef is true, but the matrix is not positive definite

* -29 the requested ordering is not available because METIS has not
  been provided

* -31 the functions have been called out of order. This may be caused
  by the failure of a preceding call

* -39 ordering is out of range, or ordering = 0, but a user-supplied
  pivot order is not available with the high-level interface

* -49 scaling = 3, but a matching-based ordering was not performed
  during the analyse phase

* -51 OpenMP cancellation is disabled. Please set the environment
  variable OMP_CANCELLATION=true

* -58 the matrix is singular and action is false

* -59 part = 'S' has been requested from a partial solve after an
  indefinite factorization

* -79 an array required for the requested storage scheme is missing

* -90 the requested storage scheme is not one of those supported

.. index:: pair: variable; matrix_dup
.. _doxid-structslblt__inform__type_matrix_dup:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` matrix_dup

the number of duplicate entries encountered

.. index:: pair: variable; matrix_missing_diag
.. _doxid-structslblt__inform__type_matrix_missing_diag:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` matrix_missing_diag

the number of diagonal entries without an explicit value

.. index:: pair: variable; matrix_outrange
.. _doxid-structslblt__inform__type_matrix_outrange:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` matrix_outrange

the number of out-of-range entries encountered

.. index:: pair: variable; matrix_rank
.. _doxid-structslblt__inform__type_matrix_rank:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` matrix_rank

the (estimated) rank (structural after the analyse phase, numerical
after the factorization phase)

.. index:: pair: variable; maxdepth
.. _doxid-structslblt__inform__type_maxdepth:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` maxdepth

the maximum depth of the assembly tree

.. index:: pair: variable; maxfront
.. _doxid-structslblt__inform__type_maxfront:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` maxfront

the maximum front size (without pivoting after the analyse phase, with
pivoting after the factorization phase)

.. index:: pair: variable; maxsupernode
.. _doxid-structslblt__inform__type_maxsupernode:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` maxsupernode

the maximum supernode size (without pivoting after the analyse phase,
with pivoting after the factorization phase)

.. index:: pair: variable; num_delay
.. _doxid-structslblt__inform__type_num_delay:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` num_delay

the number of delayed pivots, that is the total number of fully-summed
variables that were passed to the father node because of stability
considerations. If a variable is passed further up the tree, it will
be counted again

.. index:: pair: variable; num_factor
.. _doxid-structslblt__inform__type_num_factor:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	int64_t num_factor

the number of entries in $L$ (without pivoting after the analyse phase,
and with pivoting after the factorization phase)

.. index:: pair: variable; num_flops
.. _doxid-structslblt__inform__type_num_flops:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	int64_t num_flops

the number of floating-point operations for a Cholesky factorization
(an indefinite factorization needs slightly more), without pivoting
after the analyse phase, and with pivoting after the factorization
phase

.. index:: pair: variable; num_neg
.. _doxid-structslblt__inform__type_num_neg:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` num_neg

the number of negative eigenvalues of the matrix $B$ after the
factorization phase

.. index:: pair: variable; num_sup
.. _doxid-structslblt__inform__type_num_sup:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` num_sup

the number of supernodes in the assembly tree

.. index:: pair: variable; num_two
.. _doxid-structslblt__inform__type_num_two:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` num_two

the number of $2 \times 2$ pivots used by the factorization (i.e., in
the matrix $B$)

.. index:: pair: variable; alloc_status
.. _doxid-structslblt__inform__type_alloc_status:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` alloc_status

the allocation status parameter in the event of an allocation error
(0 otherwise)

.. index:: pair: variable; bad_alloc
.. _doxid-structslblt__inform__type_bad_alloc:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	char bad_alloc[81]

the name of the last internal array for which there was an allocation
or deallocation error. This will be the null string if there have
been no allocation or deallocation errors

.. index:: pair: variable; nodend_inform
.. _doxid-structslblt__inform__type_nodend_inform:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`nodend_inform_type<doxid-structnodend__inform__type>` nodend_inform

the output structure from nodend

.. index:: pair: variable; not_first_pass
.. _doxid-structslblt__inform__type_not_first_pass:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` not_first_pass

the number of pivots that could not be eliminated during the first (a
posteriori, or threshold partial when pivot_method = 3) pivoting pass

.. index:: pair: variable; not_second_pass
.. _doxid-structslblt__inform__type_not_second_pass:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` not_second_pass

the number of pivots that could not be eliminated during the second
(threshold partial) pivoting pass

.. index:: pair: variable; nparts
.. _doxid-structslblt__inform__type_nparts:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` nparts

the number of parts (leaf subtrees) into which the assembly tree is
partitioned for parallel execution

.. index:: pair: variable; flops
.. _doxid-structslblt__inform__type_flops:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	int64_t flops

the number of floating-point operations predicted for the
factorization by the analyse phase
