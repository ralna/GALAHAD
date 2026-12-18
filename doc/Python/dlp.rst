DLP
===

.. module:: galahad.dlp

.. include:: dlp_intro.rst

.. include:: dlp_storage.rst

functions
---------

   .. function:: dlp.initialize()

      Set default option values and initialize private data

      **Returns:**

      options : dict
        dictionary containing default control options. These are the
        options for the package DQP (see ``dqp.initialize``), except
        that options['stop_abs_p'] and options['stop_rel_p'] are
        $\epsilon^{1/2}$, where $\epsilon$ is the machine precision,
        and that the default names of the SIF and QPLIB files that may
        be generated, options['sif_file_name'] and
        options['qplib_file_name'], are 'DLPPROB.SIF' and 'DLPPROB.qplib'.

   .. function:: dlp.load(n, m, A_type, A_ne, A_row, A_col, A_ptr, options=None)

      Import problem data into internal storage prior to solution.

      **Parameters:**

      n : int
          holds the number of variables.
      m : int
          holds the number of constraints.
      A_type : string
          specifies the unsymmetric storage scheme used for the constraints
          Jacobian $A$.
          It should be one of 'coordinate', 'sparse_by_rows',
          'sparse_by_columns', 'dense', 'dense_by_rows' or 'dense_by_columns';
          lower or upper case variants are allowed.
      A_ne : int
          holds the number of entries in $A$ in the sparse co-ordinate storage
          scheme. It need not be set for any of the other schemes.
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
          dictionary of control options (see ``dlp.initialize``).

   .. function:: dlp.solve_lp(n, m, f, g, A_ne, A_val, c_l, c_u, x_l, x_u, x, y, z)

      Find a solution to the linear program involving the
      linear objective function $q(x)$.

      **Parameters:**

      n : int
          holds the number of variables.
      m : int
          holds the number of constraints.
      f : float
          holds the constant term $f$ in the objective function.
      g : ndarray(n)
          holds the values of the linear term $g$ in the objective function.
      A_ne : int
          holds the number of entries in the constraint Jacobian $A$.
      A_val : ndarray(A_ne)
          holds the values of the nonzeros in the constraint Jacobian
          $A$ in the same order as specified in the sparsity pattern in
          ``dlp.load``.
      c_l : ndarray(m)
          holds the values of the lower bounds $c_l$ on the constraints.
          The lower bound on any component of $A x$ that is unbounded from
          below should be set no larger than minus ``options.infinity``.
      c_u : ndarray(m)
          holds the values of the upper bounds $c_u$ on the constraints.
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
          holds the values of the constraints $c(x) = Ax$.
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

   .. function:: [optional] dlp.information()

      Provide optional output information

      **Returns:**

      inform : dict
         dictionary containing output information. This has the same
         components as that for the package DQP (see ``dqp.information``).

   .. function:: dlp.terminate()

     Deallocate all internal private storage.

example code
------------

.. include:: ../../src/dlp/Python/test_dlp.py
   :code: python

This example code is available in $GALAHAD/src/dlp/Python/test_dlp.py .
