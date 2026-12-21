export lp_control_type

struct lp_control_type{T,INT}
  f_indexing::Bool
  error::INT
  out::INT
  print_level::INT
  scale::INT
  sif_file_device::INT
  infinity::T
  presolve::Bool
  space_critical::Bool
  deallocate_error_fatal::Bool
  generate_sif_file::Bool
  sif_file_name::NTuple{31,Cchar}
  prefix::NTuple{31,Cchar}
  presolve_control::presolve_control_type{T,INT}
  lpa_control::lpa_control_type{T,INT}
  lpb_control::lpb_control_type{T,INT}
  dlp_control::dqp_control_type{T,INT}
end

export lp_time_type

struct lp_time_type{T}
  total::T
  presolve::T
  scale::T
  solve::T
  clock_total::T
  clock_presolve::T
  clock_scale::T
  clock_solve::T
end

export lp_inform_type

struct lp_inform_type{T,INT}
  status::INT
  alloc_status::INT
  bad_alloc::NTuple{81,Cchar}
  obj::T
  primal_infeasibility::T
  dual_infeasibility::T
  complementary_slackness::T
  iter::INT
  time::lp_time_type{T}
  presolve_inform::presolve_inform_type{INT}
  lpa_inform::lpa_inform_type{T,INT}
  lpb_inform::lpb_inform_type{T,INT}
  dlp_inform::dqp_inform_type{T,INT}
end

export lp_initialize

function lp_initialize(::Type{Float32}, ::Type{Int32}, solver, data, control,
                       status)
  @ccall libgalahad_single.lp_initialize_s(solver::Ptr{Cchar},
                                           data::Ptr{Ptr{Cvoid}},
                                           control::Ptr{lp_control_type{Float32,
                                                                        Int32}},
                                           status::Ptr{Int32})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function lp_initialize(::Type{Float32}, ::Type{Int64}, solver, data, control,
                       status)
  @ccall libgalahad_single_64.lp_initialize_s_64(solver::Ptr{Cchar},
                                                 data::Ptr{Ptr{Cvoid}},
                                                 control::Ptr{lp_control_type{Float32,
                                                                              Int64}},
                                                 status::Ptr{Int64})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function lp_initialize(::Type{Float64}, ::Type{Int32}, solver, data, control,
                       status)
  @ccall libgalahad_double.lp_initialize(solver::Ptr{Cchar},
                                         data::Ptr{Ptr{Cvoid}},
                                         control::Ptr{lp_control_type{Float64,
                                                                      Int32}},
                                         status::Ptr{Int32})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function lp_initialize(::Type{Float64}, ::Type{Int64}, solver, data, control,
                       status)
  @ccall libgalahad_double_64.lp_initialize_64(solver::Ptr{Cchar},
                                               data::Ptr{Ptr{Cvoid}},
                                               control::Ptr{lp_control_type{Float64,
                                                                            Int64}},
                                               status::Ptr{Int64})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function lp_initialize(::Type{Float128}, ::Type{Int32}, solver, data, control,
                       status)
  @ccall libgalahad_quadruple.lp_initialize_q(solver::Ptr{Cchar},
                                              data::Ptr{Ptr{Cvoid}},
                                              control::Ptr{lp_control_type{Float128,
                                                                           Int32}},
                                              status::Ptr{Int32})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function lp_initialize(::Type{Float128}, ::Type{Int64}, solver, data, control,
                       status)
  @ccall libgalahad_quadruple_64.lp_initialize_q_64(solver::Ptr{Cchar},
                                                    data::Ptr{Ptr{Cvoid}},
                                                    control::Ptr{lp_control_type{Float128,
                                                                                 Int64}},
                                                    status::Ptr{Int64})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

export lp_read_specfile

function lp_read_specfile(::Type{Float32}, ::Type{Int32}, control, specfile)
  @ccall libgalahad_single.lp_read_specfile_s(control::Ptr{lp_control_type{Float32,
                                                                           Int32}},
                                              specfile::Ptr{Cchar})::Cvoid
end

function lp_read_specfile(::Type{Float32}, ::Type{Int64}, control, specfile)
  @ccall libgalahad_single_64.lp_read_specfile_s_64(control::Ptr{lp_control_type{Float32,
                                                                                 Int64}},
                                                    specfile::Ptr{Cchar})::Cvoid
end

function lp_read_specfile(::Type{Float64}, ::Type{Int32}, control, specfile)
  @ccall libgalahad_double.lp_read_specfile(control::Ptr{lp_control_type{Float64,
                                                                         Int32}},
                                            specfile::Ptr{Cchar})::Cvoid
end

function lp_read_specfile(::Type{Float64}, ::Type{Int64}, control, specfile)
  @ccall libgalahad_double_64.lp_read_specfile_64(control::Ptr{lp_control_type{Float64,
                                                                               Int64}},
                                                  specfile::Ptr{Cchar})::Cvoid
end

function lp_read_specfile(::Type{Float128}, ::Type{Int32}, control, specfile)
  @ccall libgalahad_quadruple.lp_read_specfile_q(control::Ptr{lp_control_type{Float128,
                                                                              Int32}},
                                                 specfile::Ptr{Cchar})::Cvoid
end

function lp_read_specfile(::Type{Float128}, ::Type{Int64}, control, specfile)
  @ccall libgalahad_quadruple_64.lp_read_specfile_q_64(control::Ptr{lp_control_type{Float128,
                                                                                    Int64}},
                                                       specfile::Ptr{Cchar})::Cvoid
end

export lp_import

function lp_import(::Type{Float32}, ::Type{Int32}, control, data, status, n, m,
                   A_type, A_ne, A_row, A_col, A_ptr)
  @ccall libgalahad_single.lp_import_s(control::Ptr{lp_control_type{Float32,
                                                                    Int32}},
                                       data::Ptr{Ptr{Cvoid}},
                                       status::Ptr{Int32}, n::Int32, m::Int32,
                                       A_type::Ptr{Cchar}, A_ne::Int32,
                                       A_row::Ptr{Int32}, A_col::Ptr{Int32},
                                       A_ptr::Ptr{Int32})::Cvoid
end

function lp_import(::Type{Float32}, ::Type{Int64}, control, data, status, n, m,
                   A_type, A_ne, A_row, A_col, A_ptr)
  @ccall libgalahad_single_64.lp_import_s_64(control::Ptr{lp_control_type{Float32,
                                                                          Int64}},
                                             data::Ptr{Ptr{Cvoid}},
                                             status::Ptr{Int64}, n::Int64,
                                             m::Int64, A_type::Ptr{Cchar},
                                             A_ne::Int64, A_row::Ptr{Int64},
                                             A_col::Ptr{Int64},
                                             A_ptr::Ptr{Int64})::Cvoid
end

function lp_import(::Type{Float64}, ::Type{Int32}, control, data, status, n, m,
                   A_type, A_ne, A_row, A_col, A_ptr)
  @ccall libgalahad_double.lp_import(control::Ptr{lp_control_type{Float64,
                                                                  Int32}},
                                     data::Ptr{Ptr{Cvoid}}, status::Ptr{Int32},
                                     n::Int32, m::Int32, A_type::Ptr{Cchar},
                                     A_ne::Int32, A_row::Ptr{Int32},
                                     A_col::Ptr{Int32},
                                     A_ptr::Ptr{Int32})::Cvoid
end

function lp_import(::Type{Float64}, ::Type{Int64}, control, data, status, n, m,
                   A_type, A_ne, A_row, A_col, A_ptr)
  @ccall libgalahad_double_64.lp_import_64(control::Ptr{lp_control_type{Float64,
                                                                        Int64}},
                                           data::Ptr{Ptr{Cvoid}},
                                           status::Ptr{Int64}, n::Int64,
                                           m::Int64, A_type::Ptr{Cchar},
                                           A_ne::Int64, A_row::Ptr{Int64},
                                           A_col::Ptr{Int64},
                                           A_ptr::Ptr{Int64})::Cvoid
end

function lp_import(::Type{Float128}, ::Type{Int32}, control, data, status, n, m,
                   A_type, A_ne, A_row, A_col, A_ptr)
  @ccall libgalahad_quadruple.lp_import_q(control::Ptr{lp_control_type{Float128,
                                                                       Int32}},
                                          data::Ptr{Ptr{Cvoid}},
                                          status::Ptr{Int32}, n::Int32,
                                          m::Int32, A_type::Ptr{Cchar},
                                          A_ne::Int32, A_row::Ptr{Int32},
                                          A_col::Ptr{Int32},
                                          A_ptr::Ptr{Int32})::Cvoid
end

function lp_import(::Type{Float128}, ::Type{Int64}, control, data, status, n, m,
                   A_type, A_ne, A_row, A_col, A_ptr)
  @ccall libgalahad_quadruple_64.lp_import_q_64(control::Ptr{lp_control_type{Float128,
                                                                             Int64}},
                                                data::Ptr{Ptr{Cvoid}},
                                                status::Ptr{Int64}, n::Int64,
                                                m::Int64, A_type::Ptr{Cchar},
                                                A_ne::Int64, A_row::Ptr{Int64},
                                                A_col::Ptr{Int64},
                                                A_ptr::Ptr{Int64})::Cvoid
end

export lp_reset_control

function lp_reset_control(::Type{Float32}, ::Type{Int32}, control, data, status)
  @ccall libgalahad_single.lp_reset_control_s(control::Ptr{lp_control_type{Float32,
                                                                           Int32}},
                                              data::Ptr{Ptr{Cvoid}},
                                              status::Ptr{Int32})::Cvoid
end

function lp_reset_control(::Type{Float32}, ::Type{Int64}, control, data, status)
  @ccall libgalahad_single_64.lp_reset_control_s_64(control::Ptr{lp_control_type{Float32,
                                                                                 Int64}},
                                                    data::Ptr{Ptr{Cvoid}},
                                                    status::Ptr{Int64})::Cvoid
end

function lp_reset_control(::Type{Float64}, ::Type{Int32}, control, data, status)
  @ccall libgalahad_double.lp_reset_control(control::Ptr{lp_control_type{Float64,
                                                                         Int32}},
                                            data::Ptr{Ptr{Cvoid}},
                                            status::Ptr{Int32})::Cvoid
end

function lp_reset_control(::Type{Float64}, ::Type{Int64}, control, data, status)
  @ccall libgalahad_double_64.lp_reset_control_64(control::Ptr{lp_control_type{Float64,
                                                                               Int64}},
                                                  data::Ptr{Ptr{Cvoid}},
                                                  status::Ptr{Int64})::Cvoid
end

function lp_reset_control(::Type{Float128}, ::Type{Int32}, control, data,
                          status)
  @ccall libgalahad_quadruple.lp_reset_control_q(control::Ptr{lp_control_type{Float128,
                                                                              Int32}},
                                                 data::Ptr{Ptr{Cvoid}},
                                                 status::Ptr{Int32})::Cvoid
end

function lp_reset_control(::Type{Float128}, ::Type{Int64}, control, data,
                          status)
  @ccall libgalahad_quadruple_64.lp_reset_control_q_64(control::Ptr{lp_control_type{Float128,
                                                                                    Int64}},
                                                       data::Ptr{Ptr{Cvoid}},
                                                       status::Ptr{Int64})::Cvoid
end

export lp_solve_lp

function lp_solve_lp(::Type{Float32}, ::Type{Int32}, data, status, n, m, g, f,
                     a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z, x_stat,
                     c_stat)
  @ccall libgalahad_single.lp_solve_lp_s(data::Ptr{Ptr{Cvoid}},
                                         status::Ptr{Int32}, n::Int32, m::Int32,
                                         g::Ptr{Float32}, f::Float32,
                                         a_ne::Int32, A_val::Ptr{Float32},
                                         c_l::Ptr{Float32}, c_u::Ptr{Float32},
                                         x_l::Ptr{Float32}, x_u::Ptr{Float32},
                                         x::Ptr{Float32}, c::Ptr{Float32},
                                         y::Ptr{Float32}, z::Ptr{Float32},
                                         x_stat::Ptr{Int32},
                                         c_stat::Ptr{Int32})::Cvoid
end

function lp_solve_lp(::Type{Float32}, ::Type{Int64}, data, status, n, m, g, f,
                     a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z, x_stat,
                     c_stat)
  @ccall libgalahad_single_64.lp_solve_lp_s_64(data::Ptr{Ptr{Cvoid}},
                                               status::Ptr{Int64}, n::Int64,
                                               m::Int64, g::Ptr{Float32},
                                               f::Float32, a_ne::Int64,
                                               A_val::Ptr{Float32},
                                               c_l::Ptr{Float32},
                                               c_u::Ptr{Float32},
                                               x_l::Ptr{Float32},
                                               x_u::Ptr{Float32},
                                               x::Ptr{Float32}, c::Ptr{Float32},
                                               y::Ptr{Float32}, z::Ptr{Float32},
                                               x_stat::Ptr{Int64},
                                               c_stat::Ptr{Int64})::Cvoid
end

function lp_solve_lp(::Type{Float64}, ::Type{Int32}, data, status, n, m, g, f,
                     a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z, x_stat,
                     c_stat)
  @ccall libgalahad_double.lp_solve_lp(data::Ptr{Ptr{Cvoid}},
                                       status::Ptr{Int32}, n::Int32, m::Int32,
                                       g::Ptr{Float64}, f::Float64, a_ne::Int32,
                                       A_val::Ptr{Float64}, c_l::Ptr{Float64},
                                       c_u::Ptr{Float64}, x_l::Ptr{Float64},
                                       x_u::Ptr{Float64}, x::Ptr{Float64},
                                       c::Ptr{Float64}, y::Ptr{Float64},
                                       z::Ptr{Float64}, x_stat::Ptr{Int32},
                                       c_stat::Ptr{Int32})::Cvoid
end

function lp_solve_lp(::Type{Float64}, ::Type{Int64}, data, status, n, m, g, f,
                     a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z, x_stat,
                     c_stat)
  @ccall libgalahad_double_64.lp_solve_lp_64(data::Ptr{Ptr{Cvoid}},
                                             status::Ptr{Int64}, n::Int64,
                                             m::Int64, g::Ptr{Float64},
                                             f::Float64, a_ne::Int64,
                                             A_val::Ptr{Float64},
                                             c_l::Ptr{Float64},
                                             c_u::Ptr{Float64},
                                             x_l::Ptr{Float64},
                                             x_u::Ptr{Float64}, x::Ptr{Float64},
                                             c::Ptr{Float64}, y::Ptr{Float64},
                                             z::Ptr{Float64},
                                             x_stat::Ptr{Int64},
                                             c_stat::Ptr{Int64})::Cvoid
end

function lp_solve_lp(::Type{Float128}, ::Type{Int32}, data, status, n, m, g, f,
                     a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z, x_stat,
                     c_stat)
  @ccall libgalahad_quadruple.lp_solve_lp_q(data::Ptr{Ptr{Cvoid}},
                                            status::Ptr{Int32}, n::Int32,
                                            m::Int32, g::Ptr{Float128},
                                            f::Cfloat128, a_ne::Int32,
                                            A_val::Ptr{Float128},
                                            c_l::Ptr{Float128},
                                            c_u::Ptr{Float128},
                                            x_l::Ptr{Float128},
                                            x_u::Ptr{Float128},
                                            x::Ptr{Float128}, c::Ptr{Float128},
                                            y::Ptr{Float128}, z::Ptr{Float128},
                                            x_stat::Ptr{Int32},
                                            c_stat::Ptr{Int32})::Cvoid
end

function lp_solve_lp(::Type{Float128}, ::Type{Int64}, data, status, n, m, g, f,
                     a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z, x_stat,
                     c_stat)
  @ccall libgalahad_quadruple_64.lp_solve_lp_q_64(data::Ptr{Ptr{Cvoid}},
                                                  status::Ptr{Int64}, n::Int64,
                                                  m::Int64, g::Ptr{Float128},
                                                  f::Cfloat128, a_ne::Int64,
                                                  A_val::Ptr{Float128},
                                                  c_l::Ptr{Float128},
                                                  c_u::Ptr{Float128},
                                                  x_l::Ptr{Float128},
                                                  x_u::Ptr{Float128},
                                                  x::Ptr{Float128},
                                                  c::Ptr{Float128},
                                                  y::Ptr{Float128},
                                                  z::Ptr{Float128},
                                                  x_stat::Ptr{Int64},
                                                  c_stat::Ptr{Int64})::Cvoid
end

export lp_information

function lp_information(::Type{Float32}, ::Type{Int32}, data, inform, status)
  @ccall libgalahad_single.lp_information_s(data::Ptr{Ptr{Cvoid}},
                                            inform::Ptr{lp_inform_type{Float32,
                                                                       Int32}},
                                            status::Ptr{Int32})::Cvoid
end

function lp_information(::Type{Float32}, ::Type{Int64}, data, inform, status)
  @ccall libgalahad_single_64.lp_information_s_64(data::Ptr{Ptr{Cvoid}},
                                                  inform::Ptr{lp_inform_type{Float32,
                                                                             Int64}},
                                                  status::Ptr{Int64})::Cvoid
end

function lp_information(::Type{Float64}, ::Type{Int32}, data, inform, status)
  @ccall libgalahad_double.lp_information(data::Ptr{Ptr{Cvoid}},
                                          inform::Ptr{lp_inform_type{Float64,
                                                                     Int32}},
                                          status::Ptr{Int32})::Cvoid
end

function lp_information(::Type{Float64}, ::Type{Int64}, data, inform, status)
  @ccall libgalahad_double_64.lp_information_64(data::Ptr{Ptr{Cvoid}},
                                                inform::Ptr{lp_inform_type{Float64,
                                                                           Int64}},
                                                status::Ptr{Int64})::Cvoid
end

function lp_information(::Type{Float128}, ::Type{Int32}, data, inform, status)
  @ccall libgalahad_quadruple.lp_information_q(data::Ptr{Ptr{Cvoid}},
                                               inform::Ptr{lp_inform_type{Float128,
                                                                          Int32}},
                                               status::Ptr{Int32})::Cvoid
end

function lp_information(::Type{Float128}, ::Type{Int64}, data, inform, status)
  @ccall libgalahad_quadruple_64.lp_information_q_64(data::Ptr{Ptr{Cvoid}},
                                                     inform::Ptr{lp_inform_type{Float128,
                                                                                Int64}},
                                                     status::Ptr{Int64})::Cvoid
end

export lp_terminate

function lp_terminate(::Type{Float32}, ::Type{Int32}, data, control, inform)
  @ccall libgalahad_single.lp_terminate_s(data::Ptr{Ptr{Cvoid}},
                                          control::Ptr{lp_control_type{Float32,
                                                                       Int32}},
                                          inform::Ptr{lp_inform_type{Float32,
                                                                     Int32}})::Cvoid
end

function lp_terminate(::Type{Float32}, ::Type{Int64}, data, control, inform)
  @ccall libgalahad_single_64.lp_terminate_s_64(data::Ptr{Ptr{Cvoid}},
                                                control::Ptr{lp_control_type{Float32,
                                                                             Int64}},
                                                inform::Ptr{lp_inform_type{Float32,
                                                                           Int64}})::Cvoid
end

function lp_terminate(::Type{Float64}, ::Type{Int32}, data, control, inform)
  @ccall libgalahad_double.lp_terminate(data::Ptr{Ptr{Cvoid}},
                                        control::Ptr{lp_control_type{Float64,
                                                                     Int32}},
                                        inform::Ptr{lp_inform_type{Float64,
                                                                   Int32}})::Cvoid
end

function lp_terminate(::Type{Float64}, ::Type{Int64}, data, control, inform)
  @ccall libgalahad_double_64.lp_terminate_64(data::Ptr{Ptr{Cvoid}},
                                              control::Ptr{lp_control_type{Float64,
                                                                           Int64}},
                                              inform::Ptr{lp_inform_type{Float64,
                                                                         Int64}})::Cvoid
end

function lp_terminate(::Type{Float128}, ::Type{Int32}, data, control, inform)
  @ccall libgalahad_quadruple.lp_terminate_q(data::Ptr{Ptr{Cvoid}},
                                             control::Ptr{lp_control_type{Float128,
                                                                          Int32}},
                                             inform::Ptr{lp_inform_type{Float128,
                                                                        Int32}})::Cvoid
end

function lp_terminate(::Type{Float128}, ::Type{Int64}, data, control, inform)
  @ccall libgalahad_quadruple_64.lp_terminate_q_64(data::Ptr{Ptr{Cvoid}},
                                                   control::Ptr{lp_control_type{Float128,
                                                                                Int64}},
                                                   inform::Ptr{lp_inform_type{Float128,
                                                                              Int64}})::Cvoid
end
