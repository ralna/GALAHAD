SLBLT
=====

.. module:: galahad.slblt

.. include:: slblt_intro.rst

.. include:: slblt_storage.rst

functions
---------

   .. function:: slblt.initialize()

      Set default option values and initialize private data

      **Returns:**

      options : dict
        dictionary containing default control options:
          print_level : int
             the level of output required is specified by print_level.
             Possible values are

             * **<0**

               gives no output.

             * **0**

               gives error and warning messages only.

             * **1**

               as 0, plus basic diagnostic printing.

             * **>1**

               as 1, plus some additional diagnostic printing.

          out : int
             general output occurs on stream out.
          error : int
             error diagnostics occur on stream error.
          warning : int
             warning diagnostics occur on stream warning.
          ordering : int
             the ordering method to use in the analyse phase.
             Possible values are

             * **0**

               a user-supplied ordering is used. This is not available
               via this interface, and will result in an error.

             * **1**

               a METIS ordering with default settings is used.

             * **2**

               a matching-based elimination ordering is computed (the
               Hungarian algorithm is used to identify large
               off-diagonal entries; a restricted METIS ordering is then
               used that forces these on to the subdiagonal). This
               option should only be chosen for indefinite systems.
               A scaling is also computed that may be used by
               ``slblt.factorize_matrix`` (see options['scaling'] below).

             * **3**

               an approximate minimum degree (AMD) ordering is used.

             An AMD ordering is usually much cheaper to compute than a
             METIS one, and is often the faster choice when a single
             factorization of a positive-definite or mildly indefinite
             matrix follows the analysis. METIS orderings usually give
             sparser factors, and are preferable when the analysis is
             reused for several factorizations, for example of
             H + lambda I for a number of values of lambda.
             An AMD ordering can, however, be very slow for singular
             saddle-point systems, for example those from discretized
             optimal-control problems. The elimination tree may then be
             a long chain of small nodes, and columns that cannot be
             pivoted are passed up the whole chain. A METIS ordering
             should be used for such systems.

          nemin : int
             the supernode amalgamation threshold. Two neighbours in the
             elimination tree are merged if they both involve fewer than
             nemin eliminations. The default is used if nemin < 1.
             The default is nemin = 16.
          ignore_numa : bool
             if True, all CPUs are treated as belonging to a single
             NUMA region.
          max_load_inbalance : float
             the maximum permissible load inbalance for leaf subtree
             allocations. Values less than 1.0 are treated as 1.0.
          scaling : int
             the scaling algorithm to use. Possible values are

             * **<=0**

               no scaling.

             * **1**

               compute a scaling using weighted bipartite matching via the
               (Kuhn-Munkres) Hungarian (maximum-weight matching) algorithm.

             * **2**

               compute a scaling using weighted bipartite matching via
               the (Bertsekas) Auction algorithm (may be lower quality than 
               that computed using the Hungarian algorithm, but can be
               considerably faster).

             * **3**

               use the scaling generated during the analyse phase
               by the matching-based ordering options['ordering'] = 2.
               This will generate an error if a matching-based ordering
               was not used during analysis.

             * **>=4**

               compute a scaling using the norm-equilibration
               algorithm of Ruiz.

             The default is 0. A scaling (particularly 2) can greatly
             reduce the time and storage needed for difficult
             saddle-point systems, as it leads to fewer delayed pivots.
             However, a matrix that is exactly singular may then no
             longer be found to be singular, as rounding in the scaled
             values perturbs its zero pivots.

          small_subtree_threshold : int
             the maximum number of flops in a subtree treated as a
             single task.
          block_size : int
             the block size to use for parallelization of large nodes
             on CPU resources.
          action : bool
             if True, continue factorization of a singular matrix on
             discovery of a zero pivot (a warning is issued);
             if False, abort the factorization.
          posdef : bool
             if True, $A$ is believed to be positive definite, and
             ``slblt.factorize_matrix`` seeks a Cholesky factorization
             $A = P L L^T P^T$ (an error is returned if $A$ is found
             not to be positive definite). If False, an indefinite
             factorization $A = P L B L^T P^T$, with $B$ block diagonal
             with $1 \times 1$ and $2 \times 2$ blocks, is computed.
          pivot_method : int
             the pivot method to be used on the CPU.
             Possible values are

             * **1**

               aggressive a posteori pivoting. A Cholesky-like
               communication pattern is used, but a single failed pivot
               requires restart of node factorization and potential
               recalculation of all uneliminated entries.

             * **2**

               block a posteori pivoting. A failed pivot only requires
               recalculation of entries within its own block column.

             * **3**

               threshold partial pivoting. This is not parallel.

          panel_width : int
             the number of pivots in each panel of the threshold partial
             pivoting factorization, used by pivot method 3 and, when
             failed_pivot_method = 1, to eliminate the columns that the a
             posteriori pivoting of methods 1 and 2 fails to eliminate.
             The updates from the pivots of a panel are applied together,
             at matrix-matrix (BLAS-3) speed; apart from the effects of
             rounding, the pivots chosen do not depend on the panel
             width. Values smaller than 2 give the unblocked
             factorization.
          memory_release_threshold : int
             when the factorization of a node releases at
             least this number of bytes (the contribution
             blocks of its children and its own temporary
             storage), free memory is returned to the
             operating system. Otherwise, memory freed in the
             middle of the heap remains part of the process,
             and its resident size may then be much larger
             than the memory actually in use. This costs a
             little time, and only has an effect with the GNU
             C library. Values smaller than 1 mean that memory
             is never returned in this way.
          blas_threads : int
             the number of threads that the BLAS may use while
             the factorization runs more than one OpenMP thread.
             Each thread then calls the BLAS for its own part of
             the factorization, and a BLAS that starts further
             threads of its own would oversubscribe the
             processors. The BLAS setting is restored on return.
             This only has an effect with OpenBLAS, whose
             pthreads build otherwise ignores the OpenMP threads
             (other BLAS libraries either do this themselves or
             are left unchanged); as the OpenBLAS setting applies
             to the whole program, other BLAS calls made at the
             same time are also affected. Values smaller than 1
             leave the BLAS unchanged.
             The default is 1.
          absolute_pivot_tolerance : float
             the threshold below which an entry is treated as zero.
             Values smaller than the smallest positive normalized
             floating-point number are replaced by this value, so that
             a zero pivot is never accepted.
          relative_pivot_tolerance : float
             the relative pivot threshold used in the symmetric
             indefinite case. Values outside the range
             $[\epsilon,0.5]$, where $\epsilon$ is the relative machine
             precision, are treated as the closest value in that range.
             Smaller values allow more pivots to be accepted at each
             node, so that fewer are delayed, and the factorization may
             then be much faster and need much less memory, particularly
             when many pivots are delayed, as often happens with
             matrices that have not been scaled. The price is that the
             factors may be less accurate, so the solution should then
             be improved by iterative refinement, and its accuracy
             checked. With these precautions, values of 0.0001, and even
             0.00000001, are worth trying.
             The default is 0.01.
          multiplier : float
             the factor by which the expected memory size is multiplied
             when making the initial allocation, to allow for delayed
             pivots.
          min_loadbalance : float
             the minimum load balance required when finding the level
             sets used for multiple streams (not used at present).
          failed_pivot_method : int
             what to do with failed pivots. Possible values are

             * **<=1**

               attempt to eliminate them with a threshold partial
               pivoting pass.

             * **>=2**

               pass them straight to the parent node.

          nodend_options : dict
             default control options for NODEND
             (see ``nodend.initialize``).

   .. function:: slblt.analyse_matrix(n, A_type, A_ne, A_row, A_col, A_ptr, options=None)

      Import problem data into internal storage and compute
      sparsity-based reorderings prior to factorization.

      **Parameters:**

      n : int
          holds the dimension of the system, $n$.
      A_type : string
          specifies the symmetric storage scheme used for the matrix $A$.
          It should be one of 'coordinate', 'sparse_by_rows',
          'sparse_by_columns', 'dense' or 'diagonal';
          lower or upper case variants are allowed.
      A_ne : int
          holds the number of entries in the  lower triangular part of
          $A$ in the sparse co-ordinate storage scheme. It need
          not be set for any of the other schemes.
      A_row : ndarray(A_ne)
          holds the row indices of the lower triangular part of $A$
          in either the sparse co-ordinate, or the sparse column-wise
          storage scheme. It need not be set for any of the other
          schemes, and in this case can be None.
      A_col : ndarray(A_ne)
          holds the column indices of the  lower triangular part of
          $A$ in either the sparse co-ordinate, or the sparse row-wise
          storage scheme. It need not be set when the other storage schemes
          are used, and in this case can be None.
      A_ptr : ndarray(n+1)
          holds the starting position of each row (sparse row-wise
          scheme) or column (sparse column-wise scheme) of the lower
          triangular part of $A$, as well as the total number of
          entries. It need not be set when the other schemes are used,
          and in this case can be None.
      options : dict, optional
          dictionary of control options (see ``slblt.initialize``).

   .. function:: slblt.factorize_matrix(A_ne, A_val)

      Factorize the matrix $A$ prior to solution. If options['posdef']
      is True, a Cholesky factorization $A = P L L^T P^T$ is sought, and
      otherwise an indefinite factorization $A = P L B L^T P^T$.

      **Parameters:**

      A_ne : int
          holds the number of entries in the lower triangular part of
          the matrix $A$, that is n(n+1)/2 for the dense scheme, and
          n for the diagonal scheme.
      A_val : ndarray(A_ne)
          holds the values of the nonzeros in the lower triangle of the matrix
          $A$ in the same order as specified in the sparsity pattern in
          ``slblt.analyse_matrix``. It may be None when A_ne is 0.

   .. function:: slblt.solve_system(n, b)

      Given the factors of $A$, solve the system of linear equations $Ax=b$.

      **Parameters:**

      n : int
          holds the dimension of the system, $n$.
      b : ndarray(n)
          holds the values of the right-hand side vector $b$. It is
          overwritten by the solution $x$.

      **Returns:**

      x : ndarray(n)
          holds the values of the solution $x$ after a successful call
          (this is the array ``b``).

   .. function:: slblt.partial_solve_system(part, n, b)

      Given the factorization $A = P L B L^T P^T$,
      solve the system of linear equations
      $Mx=b$, where $M$ is one of $PL,$ $B,$ $L^TP^T$ or, if $A$
      was factorized as positive definite (and thus $B = I$), $PL$.

      **Parameters:**

      part : str
          single character code that specifies which factor $M$ applies.
          Possible values are:

          * **L**

            solve $PL x = b $

          * **D** or **B**

            solve $B x = b $ (this does nothing if $A$ was factorized
            as positive definite)

          * **U**

            solve $L^TP^T x = b $

          * **S**

            solve $PL x = b $; this is only permitted if $A$ was
            factorized as positive definite

          lower or upper case variants are allowed.
      n : int
          holds the dimension of the system, $n$.
      b : ndarray(n)
          holds the values of the right-hand side vector $b$. It is
          overwritten by the solution $x$.

      **Returns:**

      x : ndarray(n)
          holds the values of the solution $x$ after a successful call
          (this is the array ``b``).

   .. function:: [optional] slblt.information()

      Provide optional output information

      **Returns:**

      inform : dict
         dictionary containing output information:
          status : int
             reported return status. Possible values are

             * **0**

               The run was successful.

             * **1**

               Out-of-range variable indices were found and ignored in
               the input data; inform['matrix_outrange'] is set to the
               number of such entries.

             * **2**

               Duplicate entries were found and summed in the input
               data; inform['matrix_dup'] is set to the number of such
               entries.

             * **3**

               A combination of 1 and 2.

             * **4**

               One or more diagonal entries of $A$ are missing.

             * **5**

               A combination of 4 and 1 or 2.

             * **6**

               $A$ is found to be (structurally) singular during the
               analyse phase. This will overwrite any of the above
               warnings.

             * **7**

               $A$ is found to be singular during the factorization
               phase.

             * **8**

               A matching-based scaling found as a side-effect of the
               matching-based ordering has been ignored (consider
               setting options['scaling'] = 3).

             * **50**

               OpenMP processor binding is disabled. Consider setting
               the environment variable OMP_PROC_BIND=true (this may
               affect performance on NUMA systems).

             * **-1**

               An allocation error occurred. A message indicating the
               offending array is written on unit options['error'], and
               the returned allocation status and a string containing
               the name of the offending array are held in
               inform['alloc_status'] and inform['bad_alloc'] respectively.

             * **-3**

               One of the restrictions n $\geq$ 0 and A_ne $\geq$ 0
               has been violated, there is an error in A_ptr, all the
               entries are out of range, or the part requested in
               ``slblt.partial_solve_system`` is not recognised.

             * **-20**

               options['posdef'] is True, but the matrix $A$ is not
               positive definite.

             * **-29**

               The requested ordering is not available because METIS
               has not been provided.

             * **-31**

               The functions have been called out of order. This may
               be caused by the failure of a preceding call.

             * **-39**

               options['ordering'] = 0, but a user-supplied pivot order
               is not available with this interface, or
               options['ordering'] is out of range.

             * **-49**

               options['scaling'] = 3, but a matching-based ordering
               was not performed during the analyse phase.

             * **-51**

               OpenMP cancellation is disabled. Please set the
               environment variable OMP_CANCELLATION=true.

             * **-58**

               The matrix $A$ is singular and options['action'] is
               False.

             * **-59**

               part = 'S' has been requested from
               ``slblt.partial_solve_system`` after an indefinite
               factorization.

             * **-79**

               An array required for the requested storage scheme
               is None.

             * **-90**

               The requested storage scheme is not one of those
               supported.

          matrix_dup : int
             the number of duplicate entries encountered.
          matrix_missing_diag : int
             the number of diagonal entries without an explicit value.
          matrix_outrange : int
             the number of out-of-range entries encountered.
          matrix_rank : int
             the (estimated) rank (structural after the analyse phase,
             numerical after the factorization phase).
          maxdepth : int
             the maximum depth of the assembly tree.
          maxfront : int
             the maximum front size (without pivoting after the analyse
             phase, with pivoting after the factorization phase).
          maxsupernode : int
             the maximum supernode size (without pivoting after the
             analyse phase, with pivoting after the factorization phase).
          num_delay : int
             the number of delayed pivots, that is the total number of
             fully-summed variables that were passed to the father node
             because of stability considerations. If a variable is
             passed further up the tree, it will be counted again.
          num_factor : long
             the number of entries in $L$ (without pivoting after the
             analyse phase, and with pivoting after the factorization
             phase).
          num_flops : long
             the number of floating-point operations for a Cholesky
             factorization (an indefinite factorization needs slightly
             more), without pivoting after the analyse phase, and with
             pivoting after the factorization phase.
          num_neg : int
             the number of negative eigenvalues of the matrix $B$ after
             the factorization phase.
          num_sup : int
             the number of supernodes in the assembly tree.
          num_two : int
             the number of $2 \times 2$ pivots used by the factorization
             (i.e., in the matrix $B$).
          alloc_status : int
             the status of the last attempted allocation/deallocation.
          bad_alloc : str
             the name of the array for which an allocation/deallocation
             error occurred.
          nodend_inform : dict
             inform parameters for NODEND (see ``nodend.information``).
          not_first_pass : int
             the number of pivots that could not be eliminated during
             the first (a posteriori, or threshold partial for
             options['pivot_method'] = 3) pivoting pass.
          not_second_pass : int
             the number of pivots that could not be eliminated during
             the second (threshold partial) pivoting pass.
          nparts : int
             the number of parts (leaf subtrees) into which the assembly
             tree is partitioned for parallel execution.
          flops : long
             the number of floating-point operations predicted for the
             factorization by the analyse phase.

   .. function:: slblt.terminate()

     Deallocate all internal private storage.

example code
------------

.. include:: ../../src/slblt/Python/test_slblt.py
   :code: python

This example code is available in $GALAHAD/src/slblt/Python/test_slblt.py .
