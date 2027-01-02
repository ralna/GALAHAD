.. index:: pair: table; slblt_control_type
.. _doxid-structslblt__control__type:

slblt_control_type structure
----------------------------

.. toctree::
	:hidden:

.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	#include <galahad_slblt.h>
	
	struct slblt_control_type {
		// fields
	
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`array_base<doxid-structslblt__control__type_array_base>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`print_level<doxid-structslblt__control__type_print_level>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`out<doxid-structslblt__control__type_out>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`error<doxid-structslblt__control__type_error>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`warning<doxid-structslblt__control__type_warning>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`ordering<doxid-structslblt__control__type_ordering>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`nemin<doxid-structslblt__control__type_nemin>`;
		bool :ref:`ignore_numa<doxid-structslblt__control__type_ignore_numa>`;
		:ref:`spc_<doxid-galahad__spc_8h_>` :ref:`max_load_inbalance<doxid-structslblt__control__type_max_load_inbalance>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`scaling<doxid-structslblt__control__type_scaling>`;
		int64_t :ref:`small_subtree_threshold<doxid-structslblt__control__type_small_subtree_threshold>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`block_size<doxid-structslblt__control__type_block_size>`;
		bool :ref:`action<doxid-structslblt__control__type_action>`;
		bool :ref:`posdef<doxid-structslblt__control__type_posdef>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`pivot_method<doxid-structslblt__control__type_pivot_method>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`panel_width<doxid-structslblt__control__type_panel_width>`;
		int64_t :ref:`memory_release_threshold<doxid-structslblt__control__type_memory_release_threshold>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`blas_threads<doxid-structslblt__control__type_blas_threads>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`absolute_pivot_tolerance<doxid-structslblt__control__type_absolute_pivot_tolerance>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`relative_pivot_tolerance<doxid-structslblt__control__type_relative_pivot_tolerance>`;
		struct :ref:`nodend_control_type<doxid-structnodend__control__type>` :ref:`nodend_control<doxid-structslblt__control__type_nodend_control>`;
		:ref:`rpc_<doxid-galahad__rpc_8h_>` :ref:`multiplier<doxid-structslblt__control__type_multiplier>`;
		:ref:`spc_<doxid-galahad__spc_8h_>` :ref:`min_loadbalance<doxid-structslblt__control__type_min_loadbalance>`;
		:ref:`ipc_<doxid-galahad__ipc_8h_>` :ref:`failed_pivot_method<doxid-structslblt__control__type_failed_pivot_method>`;
	};

.. _details-structslblt__control__type:

detailed documentation
----------------------

control derived type as a C struct

components
~~~~~~~~~~

.. index:: pair: variable; array_base
.. _doxid-structslblt__control__type_array_base:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` array_base

use C (0-based) or Fortran (1-based) sparse matrix indexing. A value of
0 indicates C-style indexing, while any other value (normally 1)
indicates Fortran-style indexing. This component does not appear in
the Fortran control type. slblt_initialize sets array_base = 0.

.. index:: pair: variable; print_level
.. _doxid-structslblt__control__type_print_level:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` print_level

the level of printing. Possible values are:

* <0 no printing

* 0 error and warning messages only

* 1 as 0, plus basic diagnostic printing

* >1 as 1, plus some additional diagnostic printing

The default is print_level = 0.

.. index:: pair: variable; out
.. _doxid-structslblt__control__type_out:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` out

the unit number for diagnostics printing. Printing is suppressed if
out < 0. The default is out = 6.

.. index:: pair: variable; error
.. _doxid-structslblt__control__type_error:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` error

the unit number for printing error messages. Printing is suppressed
if error < 0. The default is error = 6.

.. index:: pair: variable; warning
.. _doxid-structslblt__control__type_warning:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` warning

the unit number for printing warning messages. Printing is suppressed
if warning < 0. The default is warning = 6.

.. index:: pair: variable; ordering
.. _doxid-structslblt__control__type_ordering:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` ordering

the ordering method to use in the analyse phase. Possible values are:

* 0 a user-supplied ordering is used. This is not available via the
  high-level interface described here, and will result in an error

* 1 a METIS ordering with default settings is used

* 2 a matching-based elimination ordering is computed (the Hungarian
  algorithm is used to identify large off-diagonal entries; a
  restricted METIS ordering is then used that forces these on to the
  subdiagonal). This option should only be chosen for indefinite
  systems. A scaling is also computed that may be used in the
  factorization (see scaling below)

* 3 an approximate minimum degree (AMD) ordering is used

The default is ordering = 1.

An AMD ordering is usually much cheaper to compute than a METIS one,
and is often the faster choice when a single factorization of a
positive-definite or mildly indefinite matrix follows the analysis.
METIS orderings usually give sparser factors, and are preferable when
the analysis is reused for several factorizations, for example of
H + lambda I for a number of values of lambda.
An AMD ordering can, however, be very slow for singular saddle-point
systems, for example those from discretized optimal-control problems.
The elimination tree may then be a long chain of small nodes, and
columns that cannot be pivoted are passed up the whole chain. A METIS
ordering should be used for such systems.

.. index:: pair: variable; nemin
.. _doxid-structslblt__control__type_nemin:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` nemin

the supernode amalgamation threshold. Two neighbours in the elimination
tree are merged if they both involve fewer than nemin eliminations.
The default is used if nemin < 1. The default is nemin = 32.

.. index:: pair: variable; ignore_numa
.. _doxid-structslblt__control__type_ignore_numa:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool ignore_numa

if true, all CPUs are treated as belonging to a single NUMA region.
The default is ignore_numa = true.

.. index:: pair: variable; max_load_inbalance
.. _doxid-structslblt__control__type_max_load_inbalance:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`spc_<doxid-galahad__spc_8h_>` max_load_inbalance

the maximum permissible load inbalance for leaf subtree allocations.
Values less than 1.0 are treated as 1.0. The default is
max_load_inbalance = 1.2.

.. index:: pair: variable; scaling
.. _doxid-structslblt__control__type_scaling:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` scaling

the scaling algorithm to use. Possible values are:

* <=0 no scaling

* 1 compute a scaling using weighted bipartite matching via the
  (Kuhn-Munkres) Hungarian (maximum-weight matching) algorithm.

* 2 compute a scaling using weighted bipartite matching via the (Bertsekas)
  Auction algorithm (may be lower quality than that computed using the
  Hungarian algorithm, but can be considerably faster)

* 3 use the scaling generated during the analyse phase by the
  matching-based ordering ordering = 2. The scaling will be the same
  as that generated with scaling = 1 if the matrix values have not
  changed. This option will generate an error if a matching-based
  ordering was not used during analysis

* >=4 compute a scaling using the norm-equilibration algorithm of Ruiz

The default is scaling = 0.
A scaling (particularly scaling = 2) can greatly reduce the time and
storage needed for difficult saddle-point systems, as it leads to fewer
delayed pivots. However, a matrix that is exactly singular may then no
longer be found to be singular, as rounding in the scaled values perturbs
its zero pivots, and the pivots returned by slblt_enquire_indef and
slblt_enquire_posdef are those of the scaled matrix.

.. index:: pair: variable; small_subtree_threshold
.. _doxid-structslblt__control__type_small_subtree_threshold:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	int64_t small_subtree_threshold

the maximum number of flops in a subtree treated as a single task.
The default is small_subtree_threshold = 4,000,000.

.. index:: pair: variable; block_size
.. _doxid-structslblt__control__type_block_size:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` block_size

the block size to use for parallelization of large nodes on CPU
resources (it is not used when pivot_method = 3). Values smaller than
1 are replaced by 1, but very small block sizes create a great many
small tasks and can make the factorization very much slower.
The default is block_size = 256.

.. index:: pair: variable; action
.. _doxid-structslblt__control__type_action:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool action

if true, factorization of a singular matrix continues on discovery of
a zero pivot (a warning is issued), while if false, the factorization
is aborted. The default is action = true.

.. index:: pair: variable; posdef
.. _doxid-structslblt__control__type_posdef:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	bool posdef

if true, the matrix $A$ is believed to be positive definite, and
the factorization function seeks a Cholesky factorization
$A = P L L^T P^T$; an error (status -20) is returned if $A$ turns out
not to be positive definite. If false, an indefinite factorization
$A = P L B L^T P^T$, where $B$ is block diagonal with $1 \times 1$
and $2 \times 2$ blocks, is computed. The default is posdef = false.

.. index:: pair: variable; pivot_method
.. _doxid-structslblt__control__type_pivot_method:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` pivot_method

the pivot method to be used on the CPU. Possible values are:

* 1 aggressive a posteori pivoting. A Cholesky-like communication
  pattern is used, but a single failed pivot requires restart of node
  factorization and potential recalculation of all uneliminated
  entries

* 2 block a posteori pivoting. A failed pivot only requires
  recalculation of entries within its own block column

* 3 threshold partial pivoting. This is not parallel

Any other value is treated as 2. The default is pivot_method = 2.

.. index:: pair: variable; panel_width
.. _doxid-structslblt__control__type_panel_width:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` panel_width

the number of pivots in each panel of the threshold partial pivoting
factorization, used by pivot method 3 and, when failed_pivot_method = 1,
to eliminate the columns that the a posteriori pivoting of methods 1 and
2 fails to eliminate. The updates from the pivots of a panel are applied
together, at matrix-matrix (BLAS-3) speed; apart from the effects of
rounding, the pivots chosen do not depend on the panel width. Values
smaller than 2 give the unblocked factorization. The default is
panel_width = 32.

.. index:: pair: variable; memory_release_threshold
.. _doxid-structslblt__control__type_memory_release_threshold:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	int64_t memory_release_threshold

when the factorization of a node releases at least this number of bytes
(the contribution blocks of its children and its own temporary storage),
free memory is returned to the operating system. Otherwise, memory freed
in the middle of the heap remains part of the process, and its resident
size may then be much larger than the memory actually in use. This costs
a little time, and only has an effect with the GNU C library. Values
smaller than 1 mean that memory is never returned in this way. The
default is memory_release_threshold = 33554432 (32 megabytes).

.. index:: pair: variable; blas_threads
.. _doxid-structslblt__control__type_blas_threads:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` blas_threads

the number of threads that the BLAS may use while the factorization runs
more than one OpenMP thread. Each thread then calls the BLAS for its own
part of the factorization, and a BLAS that starts further threads of its
own would oversubscribe the processors. The BLAS setting is restored on
return. This only has an effect with OpenBLAS, whose pthreads build
otherwise ignores the OpenMP threads (other BLAS libraries either do this
themselves or are left unchanged); as the OpenBLAS setting applies to the
whole program, other BLAS calls made at the same time are also affected.
Values smaller than 1 leave the BLAS unchanged. The default is blas_threads = 1.

.. index:: pair: variable; absolute_pivot_tolerance
.. _doxid-structslblt__control__type_absolute_pivot_tolerance:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` absolute_pivot_tolerance

the threshold below which an entry is treated as equivalent to zero.
Values smaller than the smallest positive normalized floating-point
number are replaced by this value, so that a zero pivot is never
accepted. The default is absolute_pivot_tolerance = 1E-20.

.. index:: pair: variable; relative_pivot_tolerance
.. _doxid-structslblt__control__type_relative_pivot_tolerance:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` relative_pivot_tolerance

the relative pivot threshold used in the symmetric indefinite case.
Values outside the range $[\epsilon,0.5]$, where $\epsilon$ is the
relative machine precision, are treated as the closest value in that
range. Very small values can cause large growth in the factors.
Smaller values allow more pivots to be accepted at each node, so that
fewer are delayed, and the factorization may then be much faster and
need much less memory, particularly when many pivots are delayed, as
often happens with matrices that have not been scaled. The price is that
the factors may be less accurate, so the solution should then be
improved by iterative refinement, and its accuracy checked. With these
precautions, values of 0.0001, and even 0.00000001, are worth trying.
The default is relative_pivot_tolerance = 0.01.

.. index:: pair: variable; nodend_control
.. _doxid-structslblt__control__type_nodend_control:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	struct :ref:`nodend_control_type<doxid-structnodend__control__type>` nodend_control

the input control structure for nodend

.. index:: pair: variable; multiplier
.. _doxid-structslblt__control__type_multiplier:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`rpc_<doxid-galahad__rpc_8h_>` multiplier

the factor by which the expected memory size is multiplied when making
the initial allocation, to allow for delayed pivots.
The default is multiplier = 1.1.

.. index:: pair: variable; min_loadbalance
.. _doxid-structslblt__control__type_min_loadbalance:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`spc_<doxid-galahad__spc_8h_>` min_loadbalance

the minimum load balance required when finding the level sets used for
multiple streams (not used at present).
The default is min_loadbalance = 0.8.

.. index:: pair: variable; failed_pivot_method
.. _doxid-structslblt__control__type_failed_pivot_method:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	:ref:`ipc_<doxid-galahad__ipc_8h_>` failed_pivot_method

what to do with failed pivots. Possible values are:

* <=1 attempt to eliminate them with a threshold partial pivoting pass

* >=2 pass them straight to the parent node

The default is failed_pivot_method = 1.
