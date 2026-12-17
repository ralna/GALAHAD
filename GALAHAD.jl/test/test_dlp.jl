# test_dlp.jl
# Simple code to test the Julia interface to DLP

using GALAHAD
using Test
using Printf
using Accessors
using Quadmath

# Solve the linear program
#
#   minimize g^T x + f subject to c_l <= A x <= c_u and x_l <= x <= x_u,
#
# with n = 3, m = 2, g = (0,2,0), f = 1, A = (2 1 0), c_l = (1,2),
#                                           (0 1 1)
# c_u = (2,2), x_l = (-1,-inf,-inf) and x_u = (1,inf,2), whose optimal
# value is 1. The problem is imported once for each storage scheme, and
# solved twice, the second time with g = (1,2,0), for which the optimal
# value is 3/2. DLP uses the control and inform structures of DQP

function test_dlp(::Type{T}, ::Type{INT}; sls::String="sytr", dls::String="potr") where {T,INT}
  # Derived types
  data = Ref{Ptr{Cvoid}}()
  control = Ref{dqp_control_type{T,INT}}()
  inform = Ref{dqp_inform_type{T,INT}}()

  # Set problem data
  n = INT(3)  # dimension
  m = INT(2)  # number of general constraints
  f = one(T)  # constant term in the objective
  g_solve = (T[0.0, 2.0, 0.0], T[1.0, 2.0, 0.0])  # linear terms
  f_opt = (1.0, 1.5)  # optimal objective values
  A_ne = INT(4)  # number of entries in A
  A_row = INT[1, 1, 2, 2]  # row indices
  A_col = INT[1, 2, 2, 3]  # column indices
  A_ptr = INT[1, 3, 5]  # row pointers
  A_val = T[2.0, 1.0, 1.0, 1.0]  # values by rows
  A_row_c = INT[1, 1, 2, 2]  # row indices by columns
  A_ptr_c = INT[1, 2, 4, 5]  # column pointers
  A_val_c = T[2.0, 1.0, 1.0, 1.0]  # values by columns
  A_dense_ne = INT(6)  # number of entries of A when dense
  A_dense = T[2.0, 1.0, 0.0, 0.0, 1.0, 1.0]  # dense by rows
  A_dense_c = T[2.0, 0.0, 1.0, 1.0, 0.0, 1.0]  # dense by columns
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
  types = ("coordinate", "sparse_by_rows", "sparse_by_columns", "dense",
           "dense_by_columns")
  st = ("C", "R", "SC", "D", "DC")
  status = Ref{INT}()
  tol = sqrt(sqrt(eps(T)))
  failures = 0

  @printf(" Fortran sparse matrix indexing\n\n")
  @printf(" basic tests of lp storage formats\n\n")

  for d in 1:5
    # Initialize DLP
    dlp_initialize(T, INT, data, control, status)

    # Linear solvers
    @reset control[].symmetric_linear_solver = galahad_linear_solver(sls)
    @reset control[].definite_linear_solver = galahad_linear_solver(dls)
    @reset control[].fdc_control.use_sls = true
    @reset control[].fdc_control.symmetric_linear_solver = galahad_linear_solver(sls)
    @reset control[].sbls_control.symmetric_linear_solver = galahad_linear_solver(sls)
    @reset control[].sbls_control.definite_linear_solver = galahad_linear_solver(dls)

    # import the problem structure
    if d == 1 # sparse co-ordinate storage
      dlp_import(T, INT, control, data, status, n, m,
                 types[d], A_ne, A_row, A_col, C_NULL)
    elseif d == 2 # sparse by rows
      dlp_import(T, INT, control, data, status, n, m,
                 types[d], A_ne, C_NULL, A_col, A_ptr)
    elseif d == 3 # sparse by columns
      dlp_import(T, INT, control, data, status, n, m,
                 types[d], A_ne, A_row_c, C_NULL, A_ptr_c)
    else # dense by rows or columns
      dlp_import(T, INT, control, data, status, n, m,
                 types[d], A_dense_ne, C_NULL, C_NULL, C_NULL)
    end
    if status[] != 0
      @printf("%2s: DLP_import exit status = %1i FAILED\n", st[d], status[])
      failures += 1
      dlp_terminate(T, INT, data, control, inform)
      continue
    end

    # solve the problem twice, the second time with a different g
    for solve in 1:2
      g = g_solve[solve]
      # Start from 0
      fill!(x, zero(T))
      fill!(y, zero(T))
      fill!(z, zero(T))
      if d <= 2
        dlp_solve_lp(T, INT, data, status, n, m, g, f,
                     A_ne, A_val, c_l, c_u, x_l, x_u,
                     x, c, y, z, x_stat, c_stat)
      elseif d == 3
        dlp_solve_lp(T, INT, data, status, n, m, g, f,
                     A_ne, A_val_c, c_l, c_u, x_l, x_u,
                     x, c, y, z, x_stat, c_stat)
      elseif d == 4
        dlp_solve_lp(T, INT, data, status, n, m, g, f,
                     A_dense_ne, A_dense, c_l, c_u, x_l, x_u,
                     x, c, y, z, x_stat, c_stat)
      else
        dlp_solve_lp(T, INT, data, status, n, m, g, f,
                     A_dense_ne, A_dense_c, c_l, c_u, x_l, x_u,
                     x, c, y, z, x_stat, c_stat)
      end
      dlp_information(T, INT, data, inform, status)

      if inform[].status == 0 && abs(inform[].obj - f_opt[solve]) <= tol
        @printf("%2s solve %1i:%6i iterations. Optimal objective value = %5.2f status = %1i\n",
                st[d], solve, inform[].iter, inform[].obj, inform[].status)
      else
        @printf("%2s solve %1i: DLP_solve exit status = %1i, objective value = %.4e FAILED\n",
                st[d], solve, inform[].status, inform[].obj)
        failures += 1
      end
    end

    # Delete internal workspace
    dlp_terminate(T, INT, data, control, inform)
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
    @testset "DLP -- $T -- $INT" begin
      @test test_dlp(T, INT) == 0
    end
  end
end
