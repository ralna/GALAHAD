QP
==

.. module:: galahad.qp

.. include:: qp_intro.rst

.. include:: qp_storage.rst

functions
---------

   .. function:: qp.initialize(solver='default')

      Select the solver, set default option values and initialize private
      data

      **Parameters:**

      solver : str, optional
          the name of the solver to be used. Possible values are
          'default' (or an empty string), which uses CQP if
          options['convex'] is True, or the Hessian is known to be
          positive semi-definite from the way that it is stored, and QPB
          otherwise; the GALAHAD packages 'qpa', 'qpb', 'qpc', 'cqp', 'dqp'
          and 'cdqp'; and the external packages 'bpmpd', 'bqpd', 'clarabel',
          'clp', 'e04nqf', 'highs', 'osqp', 'piqp', 'qpalm', 'qpoases' and
          'scs', if they are available. Lower or upper case variants are allowed. An
          unknown solver raises a ValueError, while a known solver that
          is unavailable is reported, with inform['status'] = -26, when
          ``qp.solve_qp`` is called.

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

               gives increasing levels of output.

          scale : int
             scaling is controlled by scale. Possible values are

             * **0**

               no scaling.

             * **1**

               scale to try to map all variables and constraints to [0,1].

             * **2**

               normalize rows of K = ( H A^T ; A 0 ) using Curtis and
               Reid's symmetric method.

             * **3**

               normalize rows and columns of A using Curtis and Reid's
               unsymmetric method.

             * **4**

               normalize rows of A so that each has one-norm close to 1.

             * **5**

               normalize rows of K (cf 2) then normalize rows of A (cf 4).

             * **6**

               normalize rows and columns of A (cf 3) then normalize rows
               of A (cf 4).

             * **7**

               normalize rows and columns using Sinkhorn-Knopp
               equilibration.

             * **<0**

               apply -(scale = 1-7) above but before trying presolve.

          sif_file_device : int
             specifies the unit number to write generated SIF file
             describing the current problem.
          infinity : float
             any bound larger than infinity in modulus will be regarded as
             infinite.
          presolve : bool
             if ``presolve`` is True, the problem will be simplified by
             calling GALAHAD's presolve package.
          convex : bool
             if ``convex`` is True, the problem is known to be convex, and
             the solver 'default' will use CQP rather than QPB. The problem
             is convex if the Hessian is positive semi-definite. N.B. if
             ``convex`` is True for a nonconvex problem, CQP may return a
             point that is not a local minimizer without warning.
          space_critical : bool
             if ``space_critical`` is True, every effort will be made to
             use as little space as possible. This may result in longer
             computation time.
          deallocate_error_fatal : bool
             if ``deallocate_error_fatal`` is True, any array/pointer
             deallocation error will terminate execution. Otherwise,
             computation will continue.
          generate_sif_file : bool
             if ``generate_sif_file`` is True, a SIF file describing the
             current problem is to be generated.
          sif_file_name : str
             name of generated SIF file containing input problem.
          prefix : str
             all output lines will be prefixed by the string contained
             in quotes within ``prefix``.
          presolve_options : dict
             default control options for PRESOLVE (see
             ``presolve.initialize``).
          qpa_options : dict
             default control options for QPA (see ``qpa.initialize``).
          qpb_options : dict
             default control options for QPB (see ``qpb.initialize``).
          cqp_options : dict
             default control options for CQP (see ``cqp.initialize``).
          dqp_options : dict
             default control options for DQP (see ``dqp.initialize``).

   .. function:: qp.load(n, m, H_type, H_ne, H_row, H_col, H_ptr, A_type, A_ne, A_row, A_col, A_ptr, options=None)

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
          dictionary of control options (see ``qp.initialize``).

   .. function:: qp.solve_qp(n, m, f, g, H_ne, H_val, A_ne, A_val, c_l, c_u, x_l, x_u, x, y, z)

      Find a solution to the quadratic program involving the quadratic
      objective function $q(x)$, using the solver chosen by
      ``qp.initialize``.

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
          ``qp.load``. It may be None if H_ne = 0, as for the 'identity',
          'zero' and 'none' storage schemes.
      A_ne : int
          holds the number of entries in the constraint Jacobian $A$.
      A_val : ndarray(A_ne)
          holds the values of the nonzeros in the constraint Jacobian
          $A$ in the same order as specified in the sparsity pattern in 
          ``qp.load``.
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
      x_stat : ndarray(n)
          holds the return status for each variable. The i-th component will be
          negative if the $i$-th variable lies on its lower bound, 
          positive if it lies on its upper bound, and zero if it lies
          between bounds.
      c_stat : ndarray(m)
          holds the return status for each constraint. The i-th component will 
          be negative if the value of the $i$-th constraint $(Ax)_i$ lies on 
          its lower bound, positive if it lies on its upper bound, and 
          zero if it lies between bounds.

   .. function:: [optional] qp.information()

      Provide optional output information

      **Returns:**

      inform : dict
         dictionary containing output information:
          status : int
            return status.  Possible values are:

            * **0**

              The run was successful.

            * **2**

              A solution has been found, but only to reduced accuracy
              (only for the external solvers Clarabel and SCS).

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

            * **-26**

              The requested solver is unknown, or is not available.

            * **-61**

              Scaling the problem with SCALE failed.

            * **-62**

              Presolving the problem with PRESOLVE failed; its return
              status is given in inform['presolve_inform']['status'].

            * **-63, -64, -65, -66, -67 or -83**

              The solver QPA, QPB, QPC, CQP, DQP or CDQP failed; its
              return status is given in the corresponding component of
              inform, for example inform['cqp_inform']['status'] for CQP.

            * **other values**

              An external solver failed, and its return status is
              returned.

          alloc_status : int
             the status of the last attempted allocation/deallocation.
          bad_alloc : str
             the name of the array for which an allocation/deallocation
             error occurred.
          obj : float
             the value of the objective function at the best estimate of
             the solution determined by ``qp.solve_qp``.
          primal_infeasibility : float
             the value of the primal infeasibility.
          dual_infeasibility : float
             the value of the dual infeasibility.
          complementary_slackness : float
             the value of the complementary slackness.
          iter : int
             the total number of iterations performed by the solver.
          time : dict
             dictionary containing timing information:
               total : float
                  the total CPU time spent in the package.
               presolve : float
                  the CPU time spent presolving the problem.
               scale : float
                  the CPU time spent scaling the problem.
               solve : float
                  the CPU time spent in the solver.
               clock_total : float
                  the total clock time spent in the package.
               clock_presolve : float
                  the clock time spent presolving the problem.
               clock_scale : float
                  the clock time spent scaling the problem.
               clock_solve : float
                  the clock time spent in the solver.
          presolve_inform : dict
             inform parameters for PRESOLVE (see ``presolve.information``).
          qpa_inform : dict
             inform parameters for QPA (see ``qpa.information``).
          qpb_inform : dict
             inform parameters for QPB (see ``qpb.information``).
          cqp_inform : dict
             inform parameters for CQP (see ``cqp.information``).
          dqp_inform : dict
             inform parameters for DQP (see ``dqp.information``).

   .. function:: qp.terminate()

     Deallocate all internal private storage.

example code
------------

.. include:: ../../src/qp/Python/test_qp.py
   :code: python

This example code is available in $GALAHAD/src/qp/Python/test_qp.py .
