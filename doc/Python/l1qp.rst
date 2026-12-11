L1QP
====

.. module:: galahad.l1qp

.. include:: l1qp_intro.rst

.. include:: l1qp_storage.rst

functions
---------

   .. function:: l1qp.initialize()

      Set default option values and initialize private data

      **Returns:**

      options : dict
        dictionary containing default control options:
          error : int
             error and warning diagnostics occur on stream error.
          out : int
             general output occurs on stream out.
          print_level : int
             the level of output required is specified by print_level.
             Possible values are

             * **<=0**

               gives no output,

             * **>=1**

               gives a summary of the progress of the solution process,
               and larger values give increasing detail.

          restore_problem : int
             indicate whether and how much of the input problem should
             be restored on output. Possible values are

             * **0**

               nothing restored

             * **1**

               scalar and vector parameters

             * **2**

               all parameters.

          sif_file_device : int
             specifies the unit number to write generated SIF file
             describing the current problem.
          qplib_file_device : int
             specifies the unit number to write generated QPLIB file
             describing the current problem.
          converted_sif_file_device : int
             specifies the unit number to write generated SIF file
             describing the converted (l_1 penalty) problem.
          converted_qplib_file_device : int
             specifies the unit number to write generated QPLIB file
             describing the converted (l_1 penalty) problem.
          infinity : float
             any bound larger than infinity in modulus will be regarded
             as infinite.
          stop_abs_p : float
             the required absolute and relative accuracies for the
             primal infeasibility. These are passed to CQP unless the
             corresponding components of ``cqp_options`` are
             non-negative.
          stop_rel_p : float
             see stop_abs_p.
          stop_abs_d : float
             the required absolute and relative accuracies for the dual
             infeasibility, passed to CQP in the same way as
             ``stop_abs_p`` and ``stop_rel_p``.
          stop_rel_d : float
             see stop_abs_d.
          stop_abs_c : float
             the required absolute and relative accuracies for the
             complementarity, passed to CQP in the same way as
             ``stop_abs_p`` and ``stop_rel_p``.
          stop_rel_c : float
             see stop_abs_c.
          identical_bounds_tol : float
             any pair of constraint bounds $(c_l,c_u)$ or $(x_l,x_u)$
             that are closer than ``identical_bounds_tol`` will be
             reset to the average of their values.
          rho : float
             the penalty weight, $\rho$. The general constraints are not
             enforced explicitly, but instead included in the objective
             as a penalty term weighted by $\rho$ when $\rho > 0$. If
             $\rho \leq 0$, the general constraints are explicit (that
             is, there is no penalty term in the objective function).
          cpu_time_limit : float
             the maximum CPU time allowed (-ve means infinite).
          clock_time_limit : float
             the maximum elapsed clock time allowed (-ve means
             infinite).
          treat_zero_bounds_as_general : bool
             any problem bound with the value zero will be treated as
             if it were a general value if True.
          crossover : bool
             if ``crossover`` is True, cross over the solution to one
             defined by linearly-independent constraints if possible.
          refine : bool
             if ``refine`` is True, apply the dual projected-gradient
             method to refine the solution.
          space_critical : bool
             if ``space_critical`` is True, every effort will be made to
             use as little space as possible. This may result in longer
             computation time.
          deallocate_error_fatal : bool
             if ``deallocate_error_fatal`` is True, any array/pointer
             deallocation error will terminate execution. Otherwise,
             computation will continue.
          generate_sif_file : bool
             if ``generate_sif_file`` is True, a SIF file
             describing the current problem is to be generated.
          generate_qplib_file : bool
             if ``generate_qplib_file`` is True, a QPLIB file
             describing the current problem is to be generated.
          generate_converted_sif_file : bool
             if ``generate_converted_sif_file`` is True, a SIF file
             describing the converted (l_1 penalty) problem is to be
             generated.
          generate_converted_qplib_file : bool
             if ``generate_converted_qplib_file`` is True, a QPLIB file
             describing the converted (l_1 penalty) problem is to be
             generated.
          sif_file_name : str
             name of generated SIF file containing input problem.
          qplib_file_name : str
             name of generated QPLIB file containing input problem.
          converted_sif_file_name : str
             name of generated SIF file containing converted problem.
          converted_qplib_file_name : str
             name of generated QPLIB file containing converted problem.
          prefix : str
            all output lines will be prefixed by the string contained
            in quotes within ``prefix``, e.g. 'word' (note the qutoes)
            will result in the prefix word.
          lpqp_options : dict
             default control options for LPQP, the package that
             reformulates the problem as an l_1 penalty quadratic
             program:
               error : int
                  error and warning diagnostics occur on stream error.
               out : int
                  general output occurs on stream out.
               print_level : int
                  the level of output required is specified by
                  print_level (<= 0 gives no output).
               infinity : float
                  any bound larger than infinity in modulus will be
                  regarded as infinite.
               space_critical : bool
                  if ``space_critical`` is True, every effort will be
                  made to use as little space as possible. This may
                  result in longer computation time.
               deallocate_error_fatal : bool
                  if ``deallocate_error_fatal`` is True, any
                  array/pointer deallocation error will terminate
                  execution. Otherwise, computation will continue.
               h_output_format : str
                  output format for the reformulated Hessian, $H$; one
                  of 'COORDINATE', 'SPARSE_BY_ROWS', 'DIAGONAL' or
                  'NONE'. Any other value defaults to 'SPARSE_BY_ROWS'.
                  'DIAGONAL' will result in an error if the matrix is
                  not diagonal, while 'NONE' will do the same if the
                  matrix has any nonzeros.
               a_output_format : str
                  output format for the reformulated constraint
                  Jacobian, $A$; one of 'COORDINATE' or
                  'SPARSE_BY_ROWS'. Any other value defaults to
                  'SPARSE_BY_ROWS'.
               prefix : str
                  all output lines will be prefixed by the string
                  contained in quotes within ``prefix``.
          cqp_options : dict
             default control options for CQP (see ``cqp.initialize``).
          cro_options : dict
             default control options for CRO (see ``cro.initialize``).
          dlp_options : dict
             default control options for DLP, the variant of DQP used
             to refine the solution of a linear program; it has the
             same components as ``dqp_options`` (see
             ``dqp.initialize``).
          dqp_options : dict
             default control options for DQP (see ``dqp.initialize``).

   .. function:: l1qp.load(n, m, H_type, H_ne, H_row, H_col, H_ptr, A_type, A_ne, A_row, A_col, A_ptr, options=None)

      Import problem data into internal storage prior to solution.

      **Parameters:**

      n : int
          holds the number of variables.
      m : int
          holds the number of constraints.
      H_type : string
          specifies the symmetric storage scheme used for the Hessian $H$.
          It should be one of 'coordinate', 'sparse_by_rows',
          'sparse_by_columns', 'dense', 'dense_by_rows', 'dense_by_columns',
          'diagonal', 'scaled_identity', 'identity', 'zero'  or 'none'; lower
          or upper case variants are allowed.
      H_ne : int
          holds the number of entries in the lower triangular part of
          $H$ in the sparse co-ordinate storage scheme. It need
          not be set for any of the other schemes.
      H_row : ndarray(H_ne)
          holds the row indices of the lower triangular part of $H$
          in the sparse co-ordinate or sparse column-wise storage schemes. It
          need not be set for any of the other schemes, and in this case can
          be None.
      H_col : ndarray(H_ne)
          holds the column indices of the lower triangular part of
          $H$ in either the sparse co-ordinate, or the sparse row-wise
          storage scheme. It need not be set when the other storage schemes
          are used, and in this case can be None.
      H_ptr : ndarray(n+1)
          holds the starting position of each row of the lower triangular
          part of $H$ in the sparse row-wise storage scheme, or of each column
          in the sparse column-wise scheme, as well as the total number of
          entries. It need not be set when the other schemes are used, and in
          this case can be None.
      A_type : string
          specifies the unsymmetric storage scheme used for the constraints 
          Jacobian $A$.
          It should be one of 'coordinate', 'sparse_by_rows',
          'sparse_by_columns', 'dense', 'dense_by_rows' or 'dense_by_columns';
          lower or upper case variants are allowed.
      A_ne : int
          holds the number of entries in $A$ in the sparse co-ordinate storage 
          scheme. It need not be set for any of the other two schemes.
      A_row : ndarray(A_ne)
          holds the row indices of $A$
          in the sparse co-ordinate or sparse column-wise storage schemes. It
          need not be set for any of the other schemes, and in this case can
          be None.
      A_col : ndarray(A_ne)
          holds the column indices of $A$ in either the sparse co-ordinate, 
          or the sparse row-wise storage scheme. It need not be set when the
          other storage schemes are used, and in this case can be None.
      A_ptr : ndarray(m+1) or ndarray(n+1)
          holds the starting position of each row of $A$ in the sparse
          row-wise storage scheme, or of each column in the sparse column-wise
          scheme, as well as the total number of entries. It need not be set
          when the other schemes are used, and in this case can be None.
      options : dict, optional
          dictionary of control options (see ``l1qp.initialize``).

   .. function:: l1qp.solve_qp(n, m, f, g, H_ne, H_val, A_ne, A_val, c_l, c_u, x_l, x_u, x, y, z)

      Find a solution to the l_1 penalty problem (if options['rho'] > 0)
      or the convex quadratic program (if options['rho'] <= 0) involving
      the quadratic objective function $q(x)$.

      **Parameters:**

      n : int
          holds the number of variables.
      m : int
          holds the number of general linear constraints.
      f : float
          holds the constant term $f$ in the objective function.
      g : ndarray(n)
          holds the values of the linear term $g$ in the objective function.
      H_ne : int
          holds the number of entries in the lower triangular part of 
          the Hessian $H$.
      H_val : ndarray(H_ne)
          holds the values of the nonzeros in the lower triangle of the Hessian
          $H$ in the same order as specified in the sparsity pattern in 
          ``l1qp.load``.
      A_ne : int
          holds the number of entries in the constraint Jacobian $A$.
      A_val : ndarray(A_ne)
          holds the values of the nonzeros in the constraint Jacobian
          $A$ in the same order as specified in the sparsity pattern in 
          ``l1qp.load``.
      c_l : ndarray(m)
          holds the values of the lower bounds $c_l$ on the constraints
          The lower bound on any component of $A x$ that is unbounded from 
          below should be set no larger than minus ``options.infinity``.
      c_u : ndarray(m)
          holds the values of the upper bounds $c_u$ on the constraints
          The upper bound on any component of $A x$ that is unbounded from 
          above should be set no smaller than ``options.infinity``.
      x_l : ndarray(n)
          holds the values of the lower bounds $x_l$ on the variables.
          The lower bound on any component of $x$ that is unbounded from 
          below should be set no larger than minus ``options.infinity``.
      x_u : ndarray(n)
          holds the values of the upper bounds $x_u$ on the variables.
          The upper bound on any component of $x$ that is unbounded from 
          above should be set no smaller than ``options.infinity``.
      x : ndarray(n)
          holds the initial estimate of the minimizer $x$, if known.
          This is not crucial, and if no suitable value is known, then any
          value, such as $x=0$, suffices and will be adjusted accordingly.
      y : ndarray(m)
          holds the initial estimate of the Lagrange multipliers $y$
          associated with the general constraints, if known.
          This is not crucial, and if no suitable value is known, then any
          value, such as $y=0$, suffices and will be adjusted accordingly.
      z : ndarray(n)
          holds the initial estimate of the dual variables $z$
          associated with the simple bound constraints, if known.
          This is not crucial, and if no suitable value is known, then any
          value, such as $z=0$, suffices and will be adjusted accordingly.

      **Returns:**

      x : ndarray(n)
          holds the values of the approximate minimizer $x$ after
          a successful call.
      c : ndarray(m)
          holds the values of the residuals $c(x) = Ax$.
      y : ndarray(m)
          holds the values of the Lagrange multipliers associated with the 
          general linear constraints.
      z : ndarray(n)
          holds the values of the dual variables associated with the 
          simple bound constraints.
      c_stat : ndarray(m)
          holds the return status for each constraint. The i-th component will 
          be negative if the value of the $i$-th constraint $(Ax)_i$) lies on 
          its lower bound, positive if it lies on its upper bound, and 
          zero if it lies between bounds.
      x_stat : ndarray(n)
          holds the return status for each variable. The i-th component will be
          negative if the $i$-th variable lies on its lower bound, 
          positive if it lies on its upper bound, and zero if it lies
          between bounds.

   .. function:: [optional] l1qp.information()

      Provide optional output information

      **Returns:**

      inform : dict
         dictionary containing output information:
          status : int
            return status.  Possible values are:

            * **0**

              The run was successful.

            * **2**

              The refinement of the solution of a linear program
              requested by options['refine'] failed, and so the less
              accurate solution of the perturbed problem found before
              it has been returned.

            * **-1**

              An allocation error occurred. A message indicating the
              offending array is written on unit options['error'], and
              the returned allocation status and a string containing
              the name of the offending array are held in
              inform['alloc_status'] and inform['bad_alloc'] respectively.

            * **-2**

              A deallocation error occurred.  A message indicating the
              offending array is written on unit options['error'] and
              the returned allocation status and a string containing
              the name of the offending array are held in
              inform['alloc_status'] and inform['bad_alloc'] respectively.

            * **-3**

              The restriction n > 0 and m >= 0 or requirement that type
              contains its relevant string 'dense', 'dense_by_rows',
              'dense_by_columns', 'coordinate', 'sparse_by_rows',
              'sparse_by_columns', 'diagonal', 'scaled_identity',
              'identity', 'zero' or 'none' has been violated.

            * **-4**

              The constraint bounds are inconsistent.

            * **-5**

              The constraints appear to have no feasible point.

            * **-7**

              The objective function appears to be unbounded from below
              on the feasible set.

            * **-8**

              The analytic center appears to be unbounded.

            * **-9**

              The analysis phase of the factorization failed; the return
              status from the factorization package is given by
              inform['factorization_status'].

            * **-10**

              The factorization failed; the return status from the
              factorization package is given by
              inform['factorization_status'].

            * **-11**

              The solution of a set of linear equations using factors
              from the factorization package failed; the return status
              from the factorization package is given by
              inform['factorization_status'].

            * **-16**

              The problem is so ill-conditioned that further progress
              is impossible.

            * **-17**

              The step is too small to make further impact.

            * **-18**

              Too many iterations have been performed. This may happen if
              the maxit component of options['cqp_options'],
              options['dqp_options'] or options['dlp_options'] is too
              small, but may also be symptomatic of a badly scaled
              problem.

            * **-19**

              The elapsed CPU or system clock time limit has been
              reached. This may happen if either
              options['cpu_time_limit'] or options['clock_time_limit']
              is too small, but may also be symptomatic of a badly
              scaled problem.

            * **-23**

              An entry from the strict upper triangle of $H$ has been
              specified.

            * **-28**

              The l_1 penalty reformulation of the problem by the
              package LPQP failed; its return status is given by
              inform['lpqp_inform']['status'].

          alloc_status : int
             the status of the last attempted allocation/deallocation.
          bad_alloc : str
             the name of the array for which an allocation/deallocation
             error occurred.
          factorization_status : int
             the return status from the factorization.
          factorization_integer : long
             the total integer workspace required for the factorization.
          factorization_real : long
             the total real workspace required for the factorization.
          threads : int
             the number of threads used.
          obj : float
             the value of the objective function (including the penalty
             term when options['rho'] > 0) at the best estimate of the
             solution determined by l1qp.solve_qp.
          primal_infeasibility : float
             the value of the primal infeasibility.
          dual_infeasibility : float
             the value of the dual infeasibility.
          complementary_slackness : float
             the value of the complementary slackness.
          feasible : bool
             is the returned "solution" feasible?.
          time : dict
             dictionary containing timing information:
               total : float
                  the total CPU time spent in the package.
               preprocess : float
                  the CPU time spent preprocessing the problem.
               find_dependent : float
                  the CPU time spent detecting linear dependencies.
               analyse : float
                  the CPU time spent analysing the required matrices prior
                  to factorization.
               factorize : float
                  the CPU time spent factorizing the required matrices.
               solve : float
                  the CPU time spent computing the search direction.
               clock_total : float
                  the total clock time spent in the package.
               clock_preprocess : float
                  the clock time spent preprocessing the problem.
               clock_find_dependent : float
                  the clock time spent detecting linear dependencies.
               clock_analyse : float
                  the clock time spent analysing the required matrices prior
                  to factorization.
               clock_factorize : float
                  the clock time spent factorizing the required matrices.
               clock_solve : float
                  the clock time spent computing the search direction.
          lpqp_inform : dict
             inform parameters for LPQP:
               status : int
                  return status (0 means success; see the documentation
                  for LPQP for other values).
               alloc_status : int
                  the status of the last attempted allocation/deallocation.
               bad_alloc : str
                  the name of the array for which an
                  allocation/deallocation error occurred.
               time : float
                  the total CPU time spent in the package.
               clock_time : float
                  the total clock time spent in the package.
          cqp_inform : dict
             inform parameters for CQP (see ``cqp.information``).
          dqp_inform : dict
             inform parameters for DLP/DQP (see ``dqp.information``).
          cro_inform : dict
             inform parameters for CRO (see ``cro.information``).
          rpd_inform : dict
             inform parameters for RPD (see ``rpd.information``).


   .. function:: l1qp.terminate()

     Deallocate all internal private storage.

example code
------------

.. include:: ../../src/l1qp/Python/test_l1qp.py
   :code: python

This example code is available in $GALAHAD/src/l1qp/Python/test_l1qp.py .
