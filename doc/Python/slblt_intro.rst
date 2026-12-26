purpose
-------

The ``slblt`` package
**solves dense or sparse symmetric systems of linear equations**
using a multifrontal variant of Gaussian elimination.
Given a sparse symmetric matrix $A = \{ a_{ij} \}_{n \times n}$, and an
$n$-vector $b$, this function solves the system $A x = b$.
The matrix $A$ need not be definite. Specifically,
the following cases are covered:

1. $A$ is **indefinite**. In this case, ``slblt`` computes the
   sparse factorization
   $$A = P L B L^T P^T,$$
   where $P$ is a permutation matrix, $L$ is unit lower triangular,
   and $B$ is block diagonal with blocks of size $1 \times 1$
   and $2 \times 2$.

2. $A$ is **positive definite**. Now ``slblt`` computes the
   **sparse Cholesky factorization**
   $$A = P L L^T P^T,$$
   where $P$ is a permutation matrix and $L$ is lower triangular.
   However, as ``slblt`` is designed primarily for indefinite
   systems, this may sometimes be slower than a dedicated Cholesky solver.

There is an option to scale the matrix. In this case, the factorization
of the scaled matrix $\bar{A} = S A S$ is computed, where $S$ is a
diagonal scaling matrix. The package returns bit-compatible results,
and uses OpenMP to exploit parallelism.

``slblt`` is a translated and extended fork of the open-source
``SSIDS`` package from SPRAL, https://github.com/ralna/spral,
by J. Hogg and J. A. Scott. Note that the GPU features supported by
``SSIDS`` are not (yet) provided by ``slblt``. The package is also
available as one of the solvers supported by the ``sls`` package.

terminology
-----------

The factorization of $A$ (or of its scaled variant) may be written as
$$A = P L B L^T P^T,$$
where $P$ is a permutation matrix, $L$ is a (unit) lower triangular
matrix and $B$ is a block diagonal matrix with blocks of order 1 and 2.
When $A$ is positive definite, and a Cholesky factorization is
requested, $B = I$.

method
------

Once the ordering has been determined and the assembly tree determined
in the analyse phase, the tree is broken into a number of leaf subtrees
rooted at a single node, leaving a root subtree/forest consisting of all
remaining nodes above those. Each leaf subtree is pre-assigned to a
particular NUMA region for the factorization phase. Details of the
algorithm used for finding these subtrees and their assignment can be
found in the paper by Duff, Hogg and Lopez (2020) given below.

The factorization phase has two steps. In the first, leaf subtrees are
factorized in parallel on their assigned resources. Once all leaf
subtrees are factored, the second phase begins where all CPU resources
cooperate to factorize the root subtree. At present the solve phase is
performed in serial.

Each OpenMP thread used by the package calls the BLAS, so the BLAS
library should itself be single-threaded. A multithreaded BLAS starts
further threads within each of those used by the package; this
oversubscribes the processor cores, and can make the factorization
several times slower than with a single thread. When a multithreaded
BLAS is used, it should be restricted to one thread, for example by
setting the environment variable ``OPENBLAS_NUM_THREADS=1`` for OpenBLAS
(or ``MKL_NUM_THREADS=1`` for MKL, or ``BLIS_NUM_THREADS=1`` for BLIS),
and the number of threads used by the package controlled by
``OMP_NUM_THREADS``.

On Linux, the package asks the operating system to store its large
frontal matrices using transparent huge pages. Where these are enabled
in the common "madvise" mode, this reduces the time spent by the
kernel providing fresh memory to the threads, which can otherwise
dominate the factorization of problems with large fronts. On other
systems, or when transparent huge pages are disabled, ordinary pages
are used.

For subtrees allocated to run on the CPU, the factorization of small
nodes near the leaves of the tree can be amalgamated into a single
parallel task (normally each would be treated as its own OpenMP task to
be scheduled). This can reduce scheduling overheads, especially on small
problems. If the total number of operations for a subtree root at a
given node is less than the control parameter
``small_subtree_threshold``, that subtree is treated as a single task.

The factorization performed depends on whether $A$ is believed to be
positive definite (as indicated by the control parameter ``posdef``).
If it is, a Cholesky factorization
$$S A S = P L L^T P^T$$
is performed. Pivoting is not performed, so $P$ is the permutation
determined in the analysis phase, and $S$ is a diagonal scaling matrix.
Otherwise, a symmetric indefinite factorization
$$S A S = P L B L^T P^T$$
is performed. Pivoting is performed, so $P$ may differ from the
permutation determined in the analysis phase, though it is kept as close
as possible to minimize fill. The exact pivoting algorithm varies
depending on the particular kernel the algorithm chooses to employ.

See Section 4 of $GALAHAD/doc/slblt.pdf for further details.

references
----------

The detailed algorithm is described for GPUs in

  J. D. Hogg, E. Ovtchinnikov and J. A. Scott,
  "A sparse symmetric indefinite direct solver for GPU architectures".
  ACM Transactions on Mathematical Software **42(1)** (2014), Article 1,

and its adaptation for CPUs in

  I. S. Duff, J. D. Hogg and F. Lopez,
  "A new sparse $LDL^T$ solver using a posteriori threshold pivoting".
  SIAM Journal on Scientific Computing **42(2)** (2020) C23--C42.
