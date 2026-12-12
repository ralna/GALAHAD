# test_slblt.jl
# Simple code to test the Julia interface to SLBLT

using GALAHAD
using Test
using Printf
using Accessors
using Quadmath

function test_slblt(::Type{T}, ::Type{INT}) where {T,INT}
  # Derived types
  control = Ref{slblt_control_type{T,INT}}()
  inform = Ref{slblt_inform_type{T,INT}}()

  # Initialize derived types
  akeep = Ref{Ptr{Cvoid}}(C_NULL)
  fkeep = Ref{Ptr{Cvoid}}(C_NULL) # Important that these are C_NULL to start with

  slblt_default_control(T, INT, control)
  @reset control[].array_base = INT(1)  # Fortran sparse matrix indexing
  @reset control[].nodend_control.print_level = INT(0)

  @printf(" Fortran sparse matrix indexing\n\n")

  # Data for matrix:
  # ( 2  1         )
  # ( 1  4  1    1 )
  # (    1  3  2   )
  # (       2 -1   )
  # (    1       2 )
  posdef = false
  n = INT(5)
  ptr = Int64[1, 3, 6, 8, 9, 10]
  row = INT[1, 2, 2, 3, 5, 3, 4, 4, 5]
  val = T[2.0, 1.0, 4.0, 1.0, 1.0, 3.0, 2.0, -1.0, 2.0]

  # The right-hand side with solution (1.0, 2.0, 3.0, 4.0, 5.0)
  x = T[4.0, 17.0, 19.0, 2.0, 12.0]

  # perform analysis and factorization with data checking
  check = true
  slblt_analyse(T, INT, check, n, C_NULL, ptr, row, C_NULL, akeep, control, inform)
  if inform[].status < 0
    slblt_free(T, INT, akeep, fkeep)
    error("[SLBLT] The analysis failed!")
  end
  slblt_factor(T, INT, posdef, C_NULL, C_NULL, val, C_NULL, akeep[], fkeep, control,
                     inform)
  if inform[].status < 0
    slblt_free(T, INT, akeep, fkeep)
    error("[SLBLT] The factorization failed!")
  end

  # solve
  slblt_solve1(T, INT, INT(0), x, akeep[], fkeep[], control, inform)
  if inform[].status < 0
    slblt_free(T, INT, akeep, fkeep)
    error("[SLBLT] The solve failed!")
  end

  @printf("The computed solution is:")
  for i in 1:n
    @printf(" %9.2e", x[i])
  end
  @printf("\n")

  # Determine and print the pivot order
  piv_order = zeros(INT, 5)
  slblt_enquire_indef(T, INT, akeep[], fkeep[], control, inform, piv_order, C_NULL)
  @printf("Pivot order:")
  for i in 1:n
    @printf(" %3d", piv_order[i])
  end
  @printf("\n")

  # Delete internal workspace
  flag = slblt_free(T, INT, akeep, fkeep)
  (flag != 0) && error("[SLBLT] Error while calling slblt_free.")

  return 0
end

function test_slblt_high_level(::Type{T}, ::Type{INT}) where {T,INT}
  # Derived types
  data = Ref{Ptr{Cvoid}}()
  control = Ref{slblt_control_type{T,INT}}()
  inform = Ref{slblt_inform_type{T,INT}}()

  # Set problem data
  n = INT(5)  # dimension of A
  ne = INT(7)  # number of entries of A
  dense_ne = INT(15)  # number of elements of A as a dense matrix
  row = INT[1, 2, 2, 3, 3, 4, 5]  # row indices
  col = INT[1, 1, 5, 2, 3, 3, 5]  # column indices
  ptr = INT[1, 2, 4, 6, 7, 8]  # row pointers
  rowc = INT[1, 2, 3, 5, 3, 4, 5]  # row indices by columns
  ptrc = INT[1, 3, 5, 7, 7, 8]  # column pointers
  val = T[2.0, 3.0, 6.0, 4.0, 1.0, 5.0, 1.0]  # values by rows
  valc = T[2.0, 3.0, 4.0, 6.0, 1.0, 5.0, 1.0]  # values by columns
  dense = T[2.0, 3.0, 0.0, 0.0, 4.0, 1.0, 0.0,
            0.0, 5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 1.0]
  diag = T[1.0, 2.0, 3.0, 4.0, 5.0]
  rhs = T[8.0, 45.0, 31.0, 15.0, 17.0]
  sol = T[1.0, 2.0, 3.0, 4.0, 5.0]
  status = Ref{INT}()
  x = zeros(T, n)
  good_x = eps(T)^(1 / 3)
  failures = 0

  @printf("\n high-level interface tests\n\n")
  @printf(" storage            solve  partial\n")
  for d in 1:5
    slblt_initialize(T, INT, data, control, status)
    @reset control[].print_level = INT(-1)
    @reset control[].nodend_control.print_level = INT(0)
    if d == 1
      @printf(" coordinate       ")
      slblt_analyse_matrix(T, INT, control, data, status, n,
                           "coordinate", ne, row, col, C_NULL)
      slblt_factorize_matrix(T, INT, data, status, ne, val)
    elseif d == 2
      @printf(" sparse by rows   ")
      slblt_analyse_matrix(T, INT, control, data, status, n,
                           "sparse_by_rows", ne, C_NULL, col, ptr)
      slblt_factorize_matrix(T, INT, data, status, ne, val)
    elseif d == 3
      @printf(" sparse by cols   ")
      slblt_analyse_matrix(T, INT, control, data, status, n,
                           "sparse_by_columns", ne, rowc, C_NULL, ptrc)
      slblt_factorize_matrix(T, INT, data, status, ne, valc)
    elseif d == 4
      @printf(" dense            ")
      slblt_analyse_matrix(T, INT, control, data, status, n,
                           "dense", ne, C_NULL, C_NULL, C_NULL)
      slblt_factorize_matrix(T, INT, data, status, dense_ne, dense)
    else
      @printf(" diagonal, posdef ")
      @reset control[].posdef = true
      slblt_analyse_matrix(T, INT, control, data, status, n,
                           "diagonal", ne, C_NULL, C_NULL, C_NULL)
      slblt_factorize_matrix(T, INT, data, status, n, diag)
    end

    # solve the system
    x .= (d == 5) ? diag .* sol : rhs
    slblt_solve_system(T, INT, data, status, n, x)
    if status[] >= 0 && maximum(abs.(x - sol)) < good_x
      @printf("     ok ")
    else
      @printf("   fail ")
      failures += 1
    end

    # obtain the solution by partial solves
    if d == 5
      x .= diag .* sol
      slblt_partial_solve_system(T, INT, "S", data, status, n, x)
      slblt_partial_solve_system(T, INT, "U", data, status, n, x)
    else
      x .= rhs
      slblt_partial_solve_system(T, INT, "L", data, status, n, x)
      slblt_partial_solve_system(T, INT, "D", data, status, n, x)
      slblt_partial_solve_system(T, INT, "U", data, status, n, x)
    end
    if status[] >= 0 && maximum(abs.(x - sol)) < good_x
      @printf("      ok\n")
    else
      @printf("    fail\n")
      failures += 1
    end
    slblt_information(T, INT, data, inform, status)
    slblt_terminate(T, INT, data, control, inform)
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
    @testset "SLBLT -- $T -- $INT" begin
      @test test_slblt(T, INT) == 0
      @test test_slblt_high_level(T, INT) == 0
    end
  end
end
