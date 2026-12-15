# test_qp.jl
# Simple code to test the Julia interface to QP

using GALAHAD
using Test
using Printf
using Accessors
using Quadmath

# Solve the problem
#
#   minimize 1/2 x^T H x + g^T x + f
#
# subject to c_l <= A x <= c_u and x_l <= x <= x_u, where
#
#       (1 0 0)             (2 1 0)
#   H = (0 2 1)   and   A = (0 a 1),
#       (0 1 h)
#
# with each of the solvers that the C interface supports. Each problem is
# imported once and solved twice, the first time with a = 1 and h = 3 and
# the second with a = 3 and h = 4, so that values given in the wrong order
# would show. The objective values for every solver and every sparse and
# dense storage scheme must agree with those found by the first solver
# with co-ordinate storage; the diagonal, scaled-identity, identity and
# zero Hessian schemes define different problems, and must simply succeed.
# A status of -26 (unknown solver) or -29 (unavailable option), from QP or
# the solver it calls, means that a required linear solver is missing, and
# the solve is skipped. DQP needs a strictly convex Hessian, and so is not
# used with the zero Hessian

skip_status(status) = status == -26 || status == -29

function test_qp(::Type{T}, ::Type{INT}; sls::String="sytr", dls::String="potr") where {T,INT}
  # Derived types
  data = Ref{Ptr{Cvoid}}()
  control = Ref{qp_control_type{T,INT}}()
  inform = Ref{qp_inform_type{T,INT}}()

  # Set problem data
  n = INT(3)  # dimension
  m = INT(2)  # number of general constraints
  H_ne = INT(4)  # Hesssian elements, NB lower triangle
  H_row = INT[1, 2, 3, 3]  # row indices
  H_col = INT[1, 2, 2, 3]  # column indices
  H_ptr = INT[1, 2, 3, 5]  # row pointers
  H_row_c = INT[1, 3, 2, 3]  # row indices, by columns
  H_ptr_c = INT[1, 2, 4, 5]  # column pointers
  H_perm = [1, 3, 2, 4]  # co-ordinate entry for each by columns
  H_coord = T[1.0 2.0 1.0 3.0;  # values for each solve
              1.0 2.0 1.0 4.0]
  H_diag = T[1.0 2.0 3.0;
             1.0 2.0 4.0]
  H_v = zeros(T, 6)
  g = T[0.0, 2.0, 0.0]  # linear term in the objective
  f = one(T)  # constant term in the objective
  A_ne = INT(4)  # Jacobian elements
  A_row = INT[1, 1, 2, 2]  # row indices
  A_col = INT[1, 2, 2, 3]  # column indices
  A_ptr = INT[1, 3, 5]  # row pointers
  A_row_c = INT[1, 2, 1, 2]  # row indices, by columns
  A_ptr_c = INT[1, 2, 4, 5]  # column pointers
  A_perm = [1, 3, 2, 4]  # co-ordinate entry for each by columns
  A_coord = T[2.0 1.0 1.0 1.0;  # values for each solve
              2.0 1.0 3.0 1.0]
  A_v = zeros(T, 6)
  c_l = T[1.0, 2.0]  # constraint lower bound
  c_u = T[2.0, 2.0]  # constraint upper bound
  x_l = T[-1.0, -Inf, -Inf]  # variable lower bound
  x_u = T[1.0, Inf, 2.0]  # variable upper bound
  solvers = ("default", "qpa", "qpb", "cqp", "dqp")

  # Set output storage
  x = zeros(T, n)  # primal variables
  y = zeros(T, m)  # Lagrange multipliers
  z = zeros(T, n)  # dual variables
  c = zeros(T, m)  # constraint values
  x_stat = zeros(INT, n)  # variable status
  c_stat = zeros(INT, m)  # constraint status
  status = Ref{INT}()
  ref = zeros(Float64, 2)  # co-ordinate objectives
  have_ref = falses(2)
  types = ("coordinate", "sparse_by_rows", "Sparse_By_Columns", "dense",
           "DENSE_BY_COLUMNS", "diagonal", "scaled_identity", "identity",
           "zero")
  tol = sqrt(sqrt(Float64(eps(T))))
  failures = 0

  @printf(" Fortran sparse matrix indexing\n\n")
  @printf(" basic tests of qp storage formats\n\n")

  for r in 1:5
    for k in 1:9
      # DQP requires a strictly convex Hessian, so cannot solve the
      # problem with the zero Hessian (a linear program)
      if r == 5 && k == 9
        @printf(" %s %s: not applicable, skipped\n", types[k], solvers[r])
        continue
      end

      # Initialize QP with the chosen solver
      qp_initialize(T, INT, solvers[r], data, control, status)
      if status[] != 0
        @printf(" %s: qp_initialize exit status = %d FAILED\n",
                solvers[r], status[])
        failures += 1
        qp_terminate(T, INT, data, control, inform)
        continue
      end

      # Linear solvers
      @reset control[].qpa_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].qpb_control.fdc_control.use_sls = true
      @reset control[].qpb_control.fdc_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].qpb_control.sbls_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].qpb_control.sbls_control.definite_linear_solver = galahad_linear_solver(dls)
      @reset control[].qpb_control.lsqp_control.fdc_control.use_sls = true
      @reset control[].qpb_control.lsqp_control.fdc_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].qpb_control.lsqp_control.sbls_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].qpb_control.lsqp_control.sbls_control.definite_linear_solver = galahad_linear_solver(dls)
      @reset control[].cqp_control.fdc_control.use_sls = true
      @reset control[].cqp_control.fdc_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].cqp_control.sbls_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].cqp_control.sbls_control.definite_linear_solver = galahad_linear_solver(dls)
      @reset control[].dqp_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].dqp_control.definite_linear_solver = galahad_linear_solver(dls)
      @reset control[].dqp_control.fdc_control.use_sls = true
      @reset control[].dqp_control.fdc_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].dqp_control.sbls_control.symmetric_linear_solver = galahad_linear_solver(sls)
      @reset control[].dqp_control.sbls_control.definite_linear_solver = galahad_linear_solver(dls)

      # import the problem structure
      if k == 1  # sparse co-ordinate storage
        qp_import(T, INT, control, data, status, n, m,
                    types[k], H_ne, H_row, H_col, C_NULL,
                    types[k], A_ne, A_row, A_col, C_NULL)
      elseif k == 2  # sparse by rows
        qp_import(T, INT, control, data, status, n, m,
                    types[k], H_ne, C_NULL, H_col, H_ptr,
                    types[k], A_ne, C_NULL, A_col, A_ptr)
      elseif k == 3  # sparse by columns
        qp_import(T, INT, control, data, status, n, m,
                    types[k], H_ne, H_row_c, C_NULL, H_ptr_c,
                    types[k], A_ne, A_row_c, C_NULL, A_ptr_c)
      elseif k == 4 || k == 5  # dense by rows or by columns
        qp_import(T, INT, control, data, status, n, m,
                    types[k], H_ne, C_NULL, C_NULL, C_NULL,
                    types[k], A_ne, C_NULL, C_NULL, C_NULL)
      else  # diagonal, scaled identity, identity or zero
        qp_import(T, INT, control, data, status, n, m,
                    types[k], H_ne, C_NULL, C_NULL, C_NULL,
                    "sparse_by_rows", A_ne, C_NULL, A_col, A_ptr)
      end
      if status[] != 0
        @printf(" %s %s: qp_import exit status = %d FAILED\n",
                types[k], solvers[r], status[])
        failures += 1
        qp_terminate(T, INT, data, control, inform)
        continue
      end

      # solve the problem twice, with different values, reusing
      # the imported structure
      for pass in 1:2
        # set the values in the storage format
        fill!(A_v, zero(T))
        fill!(H_v, zero(T))
        for l in 1:4
          ia = A_row[l] - 1
          ja = A_col[l] - 1
          if k == 1 || k == 2 || k > 5
            A_v[l] = A_coord[pass, l]
          elseif k == 3
            A_v[l] = A_coord[pass, A_perm[l]]
          elseif k == 4
            A_v[n * ia + ja + 1] = A_coord[pass, l]
          else
            A_v[m * ja + ia + 1] = A_coord[pass, l]
          end
          ih = H_row[l] - 1
          jh = H_col[l] - 1
          if k == 1 || k == 2
            H_v[l] = H_coord[pass, l]
          elseif k == 3
            H_v[l] = H_coord[pass, H_perm[l]]
          elseif k == 4
            H_v[div(ih * (ih + 1), 2) + jh + 1] = H_coord[pass, l]
          elseif k == 5
            H_v[n * jh - div(jh * (jh - 1), 2) + ih - jh + 1] = H_coord[pass, l]
          end
        end
        hv_ne = INT(0)
        if k < 4
          hv_ne = H_ne
        elseif k < 6
          hv_ne = INT(div(n * (n + 1), 2))
        elseif k == 6
          H_v[1:n] .= H_diag[pass, :]
          hv_ne = n
        elseif k == 7
          H_v[1] = T(2)
          hv_ne = INT(1)
        end
        av_ne = (k == 4 || k == 5) ? m * n : A_ne

        # possibly reset the control parameters before the re-solve
        if pass == 2
          qp_reset_control(T, INT, control, data, status)
          if status[] != 0
            @printf(" %s %s: qp_reset_control exit status = %d FAILED\n",
                    types[k], solvers[r], status[])
            failures += 1
          end
        end

        # solve the problem
        fill!(x, zero(T))
        fill!(y, zero(T))
        fill!(z, zero(T))
        qp_solve_qp(T, INT, data, status, n, m, hv_ne, H_v, g, f,
                      av_ne, A_v, c_l, c_u, x_l, x_u, x, c, y, z,
                      x_stat, c_stat)
        qp_information(T, INT, data, inform, status)

        if inform[].status != 0 &&
           (skip_status(inform[].status) ||
            skip_status(inform[].qpa_inform.status) ||
            skip_status(inform[].qpb_inform.status) ||
            skip_status(inform[].cqp_inform.status) ||
            skip_status(inform[].dqp_inform.status))
          @printf(" %s %s solve %d: status %d skipped\n",
                  types[k], solvers[r], pass, inform[].status)
        elseif inform[].status != 0
          @printf(" %s %s solve %d: QP_solve exit status = %d FAILED\n",
                  types[k], solvers[r], pass, inform[].status)
          failures += 1
        else
          @printf(" %s %s solve %d: optimal objective value = %.2f\n",
                  types[k], solvers[r], pass, inform[].obj)
          if k == 1 && !have_ref[pass]
            ref[pass] = Float64(inform[].obj)
            have_ref[pass] = true
          elseif k < 6
            d = Float64(inform[].obj) - ref[pass]
            s = max(abs(ref[pass]), 1.0)
            if abs(d) > tol * s
              @printf(" %s %s solve %d: objective differs from reference value FAILED\n",
                      types[k], solvers[r], pass)
              failures += 1
            end
          end
        end
      end

      # Delete internal workspace
      qp_terminate(T, INT, data, control, inform)
    end
  end
  if failures > 0
    @printf("\n %d tests FAILED\n", failures)
  else
    @printf("\n tests complete\n")
  end
  return failures
end

for (T, INT, libgalahad) in ((Float32 , Int32, GALAHAD.libgalahad_single      ),
                             (Float32 , Int64, GALAHAD.libgalahad_single_64   ),
                             (Float64 , Int32, GALAHAD.libgalahad_double      ),
                             (Float64 , Int64, GALAHAD.libgalahad_double_64   ),
                             (Float128, Int32, GALAHAD.libgalahad_quadruple   ),
                             (Float128, Int64, GALAHAD.libgalahad_quadruple_64))
  if isfile(libgalahad)
    @testset "QP -- $T -- $INT" begin
      @test test_qp(T, INT) == 0
    end
  end
end
