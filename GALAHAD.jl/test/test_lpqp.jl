# test_lpqp.jl
# Simple code to test the Julia interface to LPQP
#
# LPQP has no functions in its C interface: it only provides the structures
# lpqp_control_type and lpqp_inform_type, which are components of the
# structures l1qp_control_type and l1qp_inform_type of L1QP. Check that the
# default values set by l1qp_initialize can be read and changed through them.

using GALAHAD
using Test
using Accessors
using Quadmath

function test_lpqp(::Type{T}, ::Type{INT}) where {T,INT}
  data = Ref{Ptr{Cvoid}}()
  control = Ref{l1qp_control_type{T,INT}}()
  inform = Ref{l1qp_inform_type{T,INT}}()

  status = Ref{INT}()
  l1qp_initialize(T, INT, data, control, status)
  lpqp_control = control[].lpqp_control
  (lpqp_control isa lpqp_control_type{T,INT}) || return 1
  (lpqp_control.infinity > 0) || return 2
  @reset control[].lpqp_control.print_level = INT(1)
  (control[].lpqp_control.print_level == 1) || return 3
  l1qp_information(T, INT, data, inform, status)
  (inform[].lpqp_inform isa lpqp_inform_type{T,INT}) || return 4
  l1qp_terminate(T, INT, data, control, inform)

  return 0
end

for (T, INT, libgalahad) in ((Float32 , Int32, GALAHAD.libgalahad_single      ),
                             (Float32 , Int64, GALAHAD.libgalahad_single_64   ),
                             (Float64 , Int32, GALAHAD.libgalahad_double      ),
                             (Float64 , Int64, GALAHAD.libgalahad_double_64   ),
                             (Float128, Int32, GALAHAD.libgalahad_quadruple   ),
                             (Float128, Int64, GALAHAD.libgalahad_quadruple_64))
  if isfile(libgalahad)
    @testset "LPQP -- $T -- $INT" begin
      @test test_lpqp(T, INT) == 0
    end
  end
end
