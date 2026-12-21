# test_lp.jl
# Simple code to test the Julia interface to LP

using GALAHAD
using Test
using Printf
using Accessors
using Quadmath

# Solve the linear program
#
#   minimize g^T x + f subject to c_l <= A x <= c_u and x_l <= x <= x_u,
#
# with n = 3, m = 2, g = (1,2,0), f = 1, A = (b 1 0), c_l = (1,2),
#                                           (0 a 1)
# c_u = (2,2), x_l = (-1,-inf,-inf) and x_u = (1,inf,2), with each of the
# solvers that the C interface supports. Each problem is imported once for
# each storage scheme, and solved twice, the first time with a = 1 and
# b = 2, for which the optimal value is 3/2, and the second with a = 3 and
# b = 4, for which it is 5/4. A status of -26 (unknown solver) or -29
# (unavailable option), from LP or the solver it calls, means that a
# required linear solver is missing, and the solve is skipped

skip_status(status) = status == -26 || status == -29

function test_lp(::Type{T}, ::Type{INT}; sls::String="sytr", dls::String="potr") where {T,INT}
  # Derived types
  data = Ref{Ptr{Cvoid}}()
  control = Ref{lp_control_type{T,INT}}()
  inform = Ref{lp_inform_type{T,INT}}()

  # Set problem data
  n = INT(3)  # dimension
  m = INT(2)  # number of general constraints
  g = T[1.0, 2.0, 0.0]  # linear term in the objective
  f = one(T)  # constant term in the objective
  f_opt = (1.5, 1.25)  # optimal objective values
  A_ne = INT(4)  # number of entries in A
  A_row = INT[1, 1, 2, 2]  # row indices
  A_col = INT[1, 2, 2, 3]  # column indices
  A_ptr = INT[1, 3, 5]  # row pointers
  A_row_c = INT[1, 1, 2, 2]  # row indices by columns
  A_ptr_c = INT[1, 2, 4, 5]  # column pointers
  A_dense_ne = INT(6)  # number of entries of A when dense
  # values by rows, by columns, dense by rows and dense by columns, for
  # each solve
  A_val = (T[2.0, 1.0, 1.0, 1.0], T[4.0, 1.0, 3.0, 1.0])
  A_val_c = (T[2.0, 1.0, 1.0, 1.0], T[4.0, 1.0, 3.0, 1.0])
  A_dense = (T[2.0, 1.0, 0.0, 0.0, 1.0, 1.0], T[4.0, 1.0, 0.0, 0.0, 3.0, 1.0])
  A_dense_c = (T[2.0, 0.0, 1.0, 1.0, 0.0, 1.0], T[4.0, 0.0, 1.0, 3.0, 0.0, 1.0])
  c_l = T[1.0, 2.0]  # constraint lower bound
  c_u = T[2.0, 2.0]  # constraint upper bound
  x_l = T[-1.0, -Inf, -Inf]  # variable lower bound
  x_u = T[1.0, Inf, 2.0]  # variable upper bound

  # Set output storage
  x = zeros(T, n) # primal variables
  c = zeros(T, m) # constraint values
  y = zeros(T, m) # Lagrange multipliers
  z = zeros(T, n) # dual variables
  x_stat = zeros(INT, n) # variable status
  c_stat = zeros(INT, m) # constraint status
  solvers = ("default", "lpa", "lpb", "dlp")
  types = ("coordinate", "sparse_by_rows", "sparse_by_columns", "dense",
           "dense_by_columns")
  status = Ref{INT}()
  tol = sqrt(sqrt(eps(T)))
  failures = 0

  @printf(" Fortran sparse matrix indexing\n\n")
  @printf(" basic tests of lp storage formats\n\n")

  for r in 1:4
    for d in 1:5
      # Initialize LP with the chosen solver
      lp_initialize(T, INT, solvers[r], data, control, status)
      if status[] != 0
        @printf(" %s: lp_initialize exit status = %1i FAILED\n",
                solvers[r], status[])
        failures += 1
        lp_terminate(T, INT, data, control, inform)
        continue
      end

      # Set user-defined control options
      @reset control[].f_indexing = true # Fortran sparse matrix indexing

      # Linear solvers
      @reset control[].lpb_control.fdc_control.use_sls = true
      @reset control[].lpb_control.fdc_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].lpb_control.sbls_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].lpb_control.sbls_control.definite_linear_solver = galahad_linear_solver(dls)
      @reset control[].dlp_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].dlp_control.definite_linear_solver = galahad_linear_solver(dls)
      @reset control[].dlp_control.fdc_control.use_sls = true
      @reset control[].dlp_control.fdc_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].dlp_control.sbls_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].dlp_control.sbls_control.definite_linear_solver = galahad_linear_solver(dls)

      # import the problem structure
      if d == 1 # sparse co-ordinate storage
        lp_import(T, INT, control, data, status, n, m,
                  types[d], A_ne, A_row, A_col, C_NULL)
      elseif d == 2 # sparse by rows
        lp_import(T, INT, control, data, status, n, m,
                  types[d], A_ne, C_NULL, A_col, A_ptr)
      elseif d == 3 # sparse by columns
        lp_import(T, INT, control, data, status, n, m,
                  types[d], A_ne, A_row_c, C_NULL, A_ptr_c)
      else # dense by rows or columns
        lp_import(T, INT, control, data, status, n, m,
                  types[d], A_dense_ne, C_NULL, C_NULL, C_NULL)
      end
      if status[] != 0
        @printf(" %s %s: lp_import exit status = %1i FAILED\n",
                types[d], solvers[r], status[])
        failures += 1
        lp_terminate(T, INT, data, control, inform)
        continue
      end

      # solve the problem twice, with different values, reusing the
      # imported structure
      for solve in 1:2
        # possibly reset the control parameters before the re-solve
        if solve == 2
          lp_reset_control(T, INT, control, data, status)
          if status[] != 0
            @printf(" %s %s: lp_reset_control exit status = %1i FAILED\n",
                    types[d], solvers[r], status[])
            failures += 1
          end
        end

        # Start from 0
        fill!(x, zero(T))
        fill!(y, zero(T))
        fill!(z, zero(T))
        if d <= 2
          lp_solve_lp(T, INT, data, status, n, m, g, f,
                      A_ne, A_val[solve], c_l, c_u, x_l, x_u,
                      x, c, y, z, x_stat, c_stat)
        elseif d == 3
          lp_solve_lp(T, INT, data, status, n, m, g, f,
                      A_ne, A_val_c[solve], c_l, c_u, x_l, x_u,
                      x, c, y, z, x_stat, c_stat)
        elseif d == 4
          lp_solve_lp(T, INT, data, status, n, m, g, f,
                      A_dense_ne, A_dense[solve], c_l, c_u, x_l, x_u,
                      x, c, y, z, x_stat, c_stat)
        else
          lp_solve_lp(T, INT, data, status, n, m, g, f,
                      A_dense_ne, A_dense_c[solve], c_l, c_u, x_l, x_u,
                      x, c, y, z, x_stat, c_stat)
        end
        lp_information(T, INT, data, inform, status)

        if inform[].status != 0 && (skip_status(inform[].status) ||
                                    skip_status(inform[].lpa_inform.status) ||
                                    skip_status(inform[].lpb_inform.status) ||
                                    skip_status(inform[].dlp_inform.status))
          @printf(" %s %s solve %1i: status %1i skipped\n",
                  types[d], solvers[r], solve, inform[].status)
        elseif inform[].status == 0 &&
               abs(inform[].obj - f_opt[solve]) <= tol * f_opt[solve]
          @printf(" %s %s solve %1i: optimal objective value = %5.2f\n",
                  types[d], solvers[r], solve, inform[].obj)
        else
          @printf(" %s %s solve %1i: LP_solve exit status = %1i, objective value = %.4e FAILED\n",
                  types[d], solvers[r], solve, inform[].status, inform[].obj)
          failures += 1
        end
      end

      # Delete internal workspace
      lp_terminate(T, INT, data, control, inform)
    end
  end

  @printf("\n tests complete\n")
  return failures
end

for (T, INT, libgalahad) in ((Float32 , Int32, GALAHAD.libgalahad_single      ),
                             (Float32 , Int64, GALAHAD.libgalahad_single_64   ),
                             (Float64 , Int32, GALAHAD.libgalahad_double      ),
                             (Float64 , Int64, GALAHAD.libgalahad_double_64   ),
                             (Float128, Int32, GALAHAD.libgalahad_quadruple   ),
                             (Float128, Int64, GALAHAD.libgalahad_quadruple_64))
  if isfile(libgalahad)
    @testset "LP -- $T -- $INT" begin
      @test test_lp(T, INT) == 0
    end
  end
end
