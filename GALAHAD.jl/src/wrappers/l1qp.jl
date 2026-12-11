export l1qp_control_type

struct l1qp_control_type{T,INT}
  f_indexing::Bool
  error::INT
  out::INT
  print_level::INT
  restore_problem::INT
  sif_file_device::INT
  qplib_file_device::INT
  converted_sif_file_device::INT
  converted_qplib_file_device::INT
  infinity::T
  stop_abs_p::T
  stop_rel_p::T
  stop_abs_d::T
  stop_rel_d::T
  stop_abs_c::T
  stop_rel_c::T
  identical_bounds_tol::T
  rho::T
  cpu_time_limit::T
  clock_time_limit::T
  treat_zero_bounds_as_general::Bool
  crossover::Bool
  refine::Bool
  space_critical::Bool
  deallocate_error_fatal::Bool
  generate_sif_file::Bool
  generate_qplib_file::Bool
  generate_converted_sif_file::Bool
  generate_converted_qplib_file::Bool
  sif_file_name::NTuple{31,Cchar}
  qplib_file_name::NTuple{31,Cchar}
  converted_sif_file_name::NTuple{31,Cchar}
  converted_qplib_file_name::NTuple{31,Cchar}
  prefix::NTuple{31,Cchar}
  lpqp_control::lpqp_control_type{T,INT}
  cqp_control::cqp_control_type{T,INT}
  cro_control::cro_control_type{T,INT}
  dlp_control::dqp_control_type{T,INT}
  dqp_control::dqp_control_type{T,INT}
end

export l1qp_time_type

struct l1qp_time_type{T}
  total::T
  preprocess::T
  find_dependent::T
  analyse::T
  factorize::T
  solve::T
  clock_total::T
  clock_preprocess::T
  clock_find_dependent::T
  clock_analyse::T
  clock_factorize::T
  clock_solve::T
end

export l1qp_inform_type

struct l1qp_inform_type{T,INT}
  status::INT
  alloc_status::INT
  bad_alloc::NTuple{81,Cchar}
  factorization_status::INT
  factorization_integer::Int64
  factorization_real::Int64
  threads::INT
  obj::T
  primal_infeasibility::T
  dual_infeasibility::T
  complementary_slackness::T
  feasible::Bool
  time::l1qp_time_type{T}
  lpqp_inform::lpqp_inform_type{T,INT}
  cqp_inform::cqp_inform_type{T,INT}
  dqp_inform::dqp_inform_type{T,INT}
  cro_inform::cro_inform_type{T,INT}
  rpd_inform::rpd_inform_type{INT}
end

export l1qp_initialize

function l1qp_initialize(::Type{Float32}, ::Type{Int32}, data, control, status)
  @ccall libgalahad_single.l1qp_initialize_s(data::Ptr{Ptr{Cvoid}},
                                             control::Ptr{l1qp_control_type{Float32,
                                                                            Int32}},
                                             status::Ptr{Int32})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function l1qp_initialize(::Type{Float32}, ::Type{Int64}, data, control, status)
  @ccall libgalahad_single_64.l1qp_initialize_s_64(data::Ptr{Ptr{Cvoid}},
                                                   control::Ptr{l1qp_control_type{Float32,
                                                                                  Int64}},
                                                   status::Ptr{Int64})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function l1qp_initialize(::Type{Float64}, ::Type{Int32}, data, control, status)
  @ccall libgalahad_double.l1qp_initialize(data::Ptr{Ptr{Cvoid}},
                                           control::Ptr{l1qp_control_type{Float64,
                                                                          Int32}},
                                           status::Ptr{Int32})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function l1qp_initialize(::Type{Float64}, ::Type{Int64}, data, control, status)
  @ccall libgalahad_double_64.l1qp_initialize_64(data::Ptr{Ptr{Cvoid}},
                                                 control::Ptr{l1qp_control_type{Float64,
                                                                                Int64}},
                                                 status::Ptr{Int64})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function l1qp_initialize(::Type{Float128}, ::Type{Int32}, data, control, status)
  @ccall libgalahad_quadruple.l1qp_initialize_q(data::Ptr{Ptr{Cvoid}},
                                                control::Ptr{l1qp_control_type{Float128,
                                                                               Int32}},
                                                status::Ptr{Int32})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

function l1qp_initialize(::Type{Float128}, ::Type{Int64}, data, control, status)
  @ccall libgalahad_quadruple_64.l1qp_initialize_q_64(data::Ptr{Ptr{Cvoid}},
                                                      control::Ptr{l1qp_control_type{Float128,
                                                                                     Int64}},
                                                      status::Ptr{Int64})::Cvoid
  new_control = @set control[].f_indexing = true
  control[] = new_control[]
  return Cvoid
end

export l1qp_read_specfile

function l1qp_read_specfile(::Type{Float32}, ::Type{Int32}, control, specfile)
  @ccall libgalahad_single.l1qp_read_specfile_s(control::Ptr{l1qp_control_type{Float32,
                                                                               Int32}},
                                                specfile::Ptr{Cchar})::Cvoid
end

function l1qp_read_specfile(::Type{Float32}, ::Type{Int64}, control, specfile)
  @ccall libgalahad_single_64.l1qp_read_specfile_s_64(control::Ptr{l1qp_control_type{Float32,
                                                                                     Int64}},
                                                      specfile::Ptr{Cchar})::Cvoid
end

function l1qp_read_specfile(::Type{Float64}, ::Type{Int32}, control, specfile)
  @ccall libgalahad_double.l1qp_read_specfile(control::Ptr{l1qp_control_type{Float64,
                                                                             Int32}},
                                              specfile::Ptr{Cchar})::Cvoid
end

function l1qp_read_specfile(::Type{Float64}, ::Type{Int64}, control, specfile)
  @ccall libgalahad_double_64.l1qp_read_specfile_64(control::Ptr{l1qp_control_type{Float64,
                                                                                   Int64}},
                                                    specfile::Ptr{Cchar})::Cvoid
end

function l1qp_read_specfile(::Type{Float128}, ::Type{Int32}, control, specfile)
  @ccall libgalahad_quadruple.l1qp_read_specfile_q(control::Ptr{l1qp_control_type{Float128,
                                                                                  Int32}},
                                                   specfile::Ptr{Cchar})::Cvoid
end

function l1qp_read_specfile(::Type{Float128}, ::Type{Int64}, control, specfile)
  @ccall libgalahad_quadruple_64.l1qp_read_specfile_q_64(control::Ptr{l1qp_control_type{Float128,
                                                                                        Int64}},
                                                         specfile::Ptr{Cchar})::Cvoid
end

export l1qp_import

function l1qp_import(::Type{Float32}, ::Type{Int32}, control, data, status, n,
                     m, H_type, H_ne, H_row, H_col, H_ptr, A_type, A_ne, A_row,
                     A_col, A_ptr)
  @ccall libgalahad_single.l1qp_import_s(control::Ptr{l1qp_control_type{Float32,
                                                                        Int32}},
                                         data::Ptr{Ptr{Cvoid}},
                                         status::Ptr{Int32}, n::Int32, m::Int32,
                                         H_type::Ptr{Cchar}, H_ne::Int32,
                                         H_row::Ptr{Int32}, H_col::Ptr{Int32},
                                         H_ptr::Ptr{Int32}, A_type::Ptr{Cchar},
                                         A_ne::Int32, A_row::Ptr{Int32},
                                         A_col::Ptr{Int32},
                                         A_ptr::Ptr{Int32})::Cvoid
end

function l1qp_import(::Type{Float32}, ::Type{Int64}, control, data, status, n,
                     m, H_type, H_ne, H_row, H_col, H_ptr, A_type, A_ne, A_row,
                     A_col, A_ptr)
  @ccall libgalahad_single_64.l1qp_import_s_64(control::Ptr{l1qp_control_type{Float32,
                                                                              Int64}},
                                               data::Ptr{Ptr{Cvoid}},
                                               status::Ptr{Int64}, n::Int64,
                                               m::Int64, H_type::Ptr{Cchar},
                                               H_ne::Int64, H_row::Ptr{Int64},
                                               H_col::Ptr{Int64},
                                               H_ptr::Ptr{Int64},
                                               A_type::Ptr{Cchar}, A_ne::Int64,
                                               A_row::Ptr{Int64},
                                               A_col::Ptr{Int64},
                                               A_ptr::Ptr{Int64})::Cvoid
end

function l1qp_import(::Type{Float64}, ::Type{Int32}, control, data, status, n,
                     m, H_type, H_ne, H_row, H_col, H_ptr, A_type, A_ne, A_row,
                     A_col, A_ptr)
  @ccall libgalahad_double.l1qp_import(control::Ptr{l1qp_control_type{Float64,
                                                                      Int32}},
                                       data::Ptr{Ptr{Cvoid}},
                                       status::Ptr{Int32}, n::Int32, m::Int32,
                                       H_type::Ptr{Cchar}, H_ne::Int32,
                                       H_row::Ptr{Int32}, H_col::Ptr{Int32},
                                       H_ptr::Ptr{Int32}, A_type::Ptr{Cchar},
                                       A_ne::Int32, A_row::Ptr{Int32},
                                       A_col::Ptr{Int32},
                                       A_ptr::Ptr{Int32})::Cvoid
end

function l1qp_import(::Type{Float64}, ::Type{Int64}, control, data, status, n,
                     m, H_type, H_ne, H_row, H_col, H_ptr, A_type, A_ne, A_row,
                     A_col, A_ptr)
  @ccall libgalahad_double_64.l1qp_import_64(control::Ptr{l1qp_control_type{Float64,
                                                                            Int64}},
                                             data::Ptr{Ptr{Cvoid}},
                                             status::Ptr{Int64}, n::Int64,
                                             m::Int64, H_type::Ptr{Cchar},
                                             H_ne::Int64, H_row::Ptr{Int64},
                                             H_col::Ptr{Int64},
                                             H_ptr::Ptr{Int64},
                                             A_type::Ptr{Cchar}, A_ne::Int64,
                                             A_row::Ptr{Int64},
                                             A_col::Ptr{Int64},
                                             A_ptr::Ptr{Int64})::Cvoid
end

function l1qp_import(::Type{Float128}, ::Type{Int32}, control, data, status, n,
                     m, H_type, H_ne, H_row, H_col, H_ptr, A_type, A_ne, A_row,
                     A_col, A_ptr)
  @ccall libgalahad_quadruple.l1qp_import_q(control::Ptr{l1qp_control_type{Float128,
                                                                           Int32}},
                                            data::Ptr{Ptr{Cvoid}},
                                            status::Ptr{Int32}, n::Int32,
                                            m::Int32, H_type::Ptr{Cchar},
                                            H_ne::Int32, H_row::Ptr{Int32},
                                            H_col::Ptr{Int32},
                                            H_ptr::Ptr{Int32},
                                            A_type::Ptr{Cchar}, A_ne::Int32,
                                            A_row::Ptr{Int32},
                                            A_col::Ptr{Int32},
                                            A_ptr::Ptr{Int32})::Cvoid
end

function l1qp_import(::Type{Float128}, ::Type{Int64}, control, data, status, n,
                     m, H_type, H_ne, H_row, H_col, H_ptr, A_type, A_ne, A_row,
                     A_col, A_ptr)
  @ccall libgalahad_quadruple_64.l1qp_import_q_64(control::Ptr{l1qp_control_type{Float128,
                                                                                 Int64}},
                                                  data::Ptr{Ptr{Cvoid}},
                                                  status::Ptr{Int64}, n::Int64,
                                                  m::Int64, H_type::Ptr{Cchar},
                                                  H_ne::Int64,
                                                  H_row::Ptr{Int64},
                                                  H_col::Ptr{Int64},
                                                  H_ptr::Ptr{Int64},
                                                  A_type::Ptr{Cchar},
                                                  A_ne::Int64,
                                                  A_row::Ptr{Int64},
                                                  A_col::Ptr{Int64},
                                                  A_ptr::Ptr{Int64})::Cvoid
end

export l1qp_reset_control

function l1qp_reset_control(::Type{Float32}, ::Type{Int32}, control, data,
                            status)
  @ccall libgalahad_single.l1qp_reset_control_s(control::Ptr{l1qp_control_type{Float32,
                                                                               Int32}},
                                                data::Ptr{Ptr{Cvoid}},
                                                status::Ptr{Int32})::Cvoid
end

function l1qp_reset_control(::Type{Float32}, ::Type{Int64}, control, data,
                            status)
  @ccall libgalahad_single_64.l1qp_reset_control_s_64(control::Ptr{l1qp_control_type{Float32,
                                                                                     Int64}},
                                                      data::Ptr{Ptr{Cvoid}},
                                                      status::Ptr{Int64})::Cvoid
end

function l1qp_reset_control(::Type{Float64}, ::Type{Int32}, control, data,
                            status)
  @ccall libgalahad_double.l1qp_reset_control(control::Ptr{l1qp_control_type{Float64,
                                                                             Int32}},
                                              data::Ptr{Ptr{Cvoid}},
                                              status::Ptr{Int32})::Cvoid
end

function l1qp_reset_control(::Type{Float64}, ::Type{Int64}, control, data,
                            status)
  @ccall libgalahad_double_64.l1qp_reset_control_64(control::Ptr{l1qp_control_type{Float64,
                                                                                   Int64}},
                                                    data::Ptr{Ptr{Cvoid}},
                                                    status::Ptr{Int64})::Cvoid
end

function l1qp_reset_control(::Type{Float128}, ::Type{Int32}, control, data,
                            status)
  @ccall libgalahad_quadruple.l1qp_reset_control_q(control::Ptr{l1qp_control_type{Float128,
                                                                                  Int32}},
                                                   data::Ptr{Ptr{Cvoid}},
                                                   status::Ptr{Int32})::Cvoid
end

function l1qp_reset_control(::Type{Float128}, ::Type{Int64}, control, data,
                            status)
  @ccall libgalahad_quadruple_64.l1qp_reset_control_q_64(control::Ptr{l1qp_control_type{Float128,
                                                                                        Int64}},
                                                         data::Ptr{Ptr{Cvoid}},
                                                         status::Ptr{Int64})::Cvoid
end

export l1qp_solve_qp

function l1qp_solve_qp(::Type{Float32}, ::Type{Int32}, data, status, n, m, h_ne,
                       H_val, g, f, a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z,
                       x_stat, c_stat)
  @ccall libgalahad_single.l1qp_solve_qp_s(data::Ptr{Ptr{Cvoid}},
                                           status::Ptr{Int32}, n::Int32,
                                           m::Int32, h_ne::Int32,
                                           H_val::Ptr{Float32}, g::Ptr{Float32},
                                           f::Float32, a_ne::Int32,
                                           A_val::Ptr{Float32},
                                           c_l::Ptr{Float32}, c_u::Ptr{Float32},
                                           x_l::Ptr{Float32}, x_u::Ptr{Float32},
                                           x::Ptr{Float32}, c::Ptr{Float32},
                                           y::Ptr{Float32}, z::Ptr{Float32},
                                           x_stat::Ptr{Int32},
                                           c_stat::Ptr{Int32})::Cvoid
end

function l1qp_solve_qp(::Type{Float32}, ::Type{Int64}, data, status, n, m, h_ne,
                       H_val, g, f, a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z,
                       x_stat, c_stat)
  @ccall libgalahad_single_64.l1qp_solve_qp_s_64(data::Ptr{Ptr{Cvoid}},
                                                 status::Ptr{Int64}, n::Int64,
                                                 m::Int64, h_ne::Int64,
                                                 H_val::Ptr{Float32},
                                                 g::Ptr{Float32}, f::Float32,
                                                 a_ne::Int64,
                                                 A_val::Ptr{Float32},
                                                 c_l::Ptr{Float32},
                                                 c_u::Ptr{Float32},
                                                 x_l::Ptr{Float32},
                                                 x_u::Ptr{Float32},
                                                 x::Ptr{Float32},
                                                 c::Ptr{Float32},
                                                 y::Ptr{Float32},
                                                 z::Ptr{Float32},
                                                 x_stat::Ptr{Int64},
                                                 c_stat::Ptr{Int64})::Cvoid
end

function l1qp_solve_qp(::Type{Float64}, ::Type{Int32}, data, status, n, m, h_ne,
                       H_val, g, f, a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z,
                       x_stat, c_stat)
  @ccall libgalahad_double.l1qp_solve_qp(data::Ptr{Ptr{Cvoid}},
                                         status::Ptr{Int32}, n::Int32, m::Int32,
                                         h_ne::Int32, H_val::Ptr{Float64},
                                         g::Ptr{Float64}, f::Float64,
                                         a_ne::Int32, A_val::Ptr{Float64},
                                         c_l::Ptr{Float64}, c_u::Ptr{Float64},
                                         x_l::Ptr{Float64}, x_u::Ptr{Float64},
                                         x::Ptr{Float64}, c::Ptr{Float64},
                                         y::Ptr{Float64}, z::Ptr{Float64},
                                         x_stat::Ptr{Int32},
                                         c_stat::Ptr{Int32})::Cvoid
end

function l1qp_solve_qp(::Type{Float64}, ::Type{Int64}, data, status, n, m, h_ne,
                       H_val, g, f, a_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z,
                       x_stat, c_stat)
  @ccall libgalahad_double_64.l1qp_solve_qp_64(data::Ptr{Ptr{Cvoid}},
                                               status::Ptr{Int64}, n::Int64,
                                               m::Int64, h_ne::Int64,
                                               H_val::Ptr{Float64},
                                               g::Ptr{Float64}, f::Float64,
                                               a_ne::Int64, A_val::Ptr{Float64},
                                               c_l::Ptr{Float64},
                                               c_u::Ptr{Float64},
                                               x_l::Ptr{Float64},
                                               x_u::Ptr{Float64},
                                               x::Ptr{Float64}, c::Ptr{Float64},
                                               y::Ptr{Float64}, z::Ptr{Float64},
                                               x_stat::Ptr{Int64},
                                               c_stat::Ptr{Int64})::Cvoid
end

function l1qp_solve_qp(::Type{Float128}, ::Type{Int32}, data, status, n, m,
                       h_ne, H_val, g, f, a_ne, A_val, c_l, c_u, x_l, x_u, x, c,
                       y, z, x_stat, c_stat)
  @ccall libgalahad_quadruple.l1qp_solve_qp_q(data::Ptr{Ptr{Cvoid}},
                                              status::Ptr{Int32}, n::Int32,
                                              m::Int32, h_ne::Int32,
                                              H_val::Ptr{Float128},
                                              g::Ptr{Float128}, f::Cfloat128,
                                              a_ne::Int32, A_val::Ptr{Float128},
                                              c_l::Ptr{Float128},
                                              c_u::Ptr{Float128},
                                              x_l::Ptr{Float128},
                                              x_u::Ptr{Float128},
                                              x::Ptr{Float128},
                                              c::Ptr{Float128},
                                              y::Ptr{Float128},
                                              z::Ptr{Float128},
                                              x_stat::Ptr{Int32},
                                              c_stat::Ptr{Int32})::Cvoid
end

function l1qp_solve_qp(::Type{Float128}, ::Type{Int64}, data, status, n, m,
                       h_ne, H_val, g, f, a_ne, A_val, c_l, c_u, x_l, x_u, x, c,
                       y, z, x_stat, c_stat)
  @ccall libgalahad_quadruple_64.l1qp_solve_qp_q_64(data::Ptr{Ptr{Cvoid}},
                                                    status::Ptr{Int64},
                                                    n::Int64, m::Int64,
                                                    h_ne::Int64,
                                                    H_val::Ptr{Float128},
                                                    g::Ptr{Float128},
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

export l1qp_information

function l1qp_information(::Type{Float32}, ::Type{Int32}, data, inform, status)
  @ccall libgalahad_single.l1qp_information_s(data::Ptr{Ptr{Cvoid}},
                                              inform::Ptr{l1qp_inform_type{Float32,
                                                                           Int32}},
                                              status::Ptr{Int32})::Cvoid
end

function l1qp_information(::Type{Float32}, ::Type{Int64}, data, inform, status)
  @ccall libgalahad_single_64.l1qp_information_s_64(data::Ptr{Ptr{Cvoid}},
                                                    inform::Ptr{l1qp_inform_type{Float32,
                                                                                 Int64}},
                                                    status::Ptr{Int64})::Cvoid
end

function l1qp_information(::Type{Float64}, ::Type{Int32}, data, inform, status)
  @ccall libgalahad_double.l1qp_information(data::Ptr{Ptr{Cvoid}},
                                            inform::Ptr{l1qp_inform_type{Float64,
                                                                         Int32}},
                                            status::Ptr{Int32})::Cvoid
end

function l1qp_information(::Type{Float64}, ::Type{Int64}, data, inform, status)
  @ccall libgalahad_double_64.l1qp_information_64(data::Ptr{Ptr{Cvoid}},
                                                  inform::Ptr{l1qp_inform_type{Float64,
                                                                               Int64}},
                                                  status::Ptr{Int64})::Cvoid
end

function l1qp_information(::Type{Float128}, ::Type{Int32}, data, inform, status)
  @ccall libgalahad_quadruple.l1qp_information_q(data::Ptr{Ptr{Cvoid}},
                                                 inform::Ptr{l1qp_inform_type{Float128,
                                                                              Int32}},
                                                 status::Ptr{Int32})::Cvoid
end

function l1qp_information(::Type{Float128}, ::Type{Int64}, data, inform, status)
  @ccall libgalahad_quadruple_64.l1qp_information_q_64(data::Ptr{Ptr{Cvoid}},
                                                       inform::Ptr{l1qp_inform_type{Float128,
                                                                                    Int64}},
                                                       status::Ptr{Int64})::Cvoid
end

export l1qp_terminate

function l1qp_terminate(::Type{Float32}, ::Type{Int32}, data, control, inform)
  @ccall libgalahad_single.l1qp_terminate_s(data::Ptr{Ptr{Cvoid}},
                                            control::Ptr{l1qp_control_type{Float32,
                                                                           Int32}},
                                            inform::Ptr{l1qp_inform_type{Float32,
                                                                         Int32}})::Cvoid
end

function l1qp_terminate(::Type{Float32}, ::Type{Int64}, data, control, inform)
  @ccall libgalahad_single_64.l1qp_terminate_s_64(data::Ptr{Ptr{Cvoid}},
                                                  control::Ptr{l1qp_control_type{Float32,
                                                                                 Int64}},
                                                  inform::Ptr{l1qp_inform_type{Float32,
                                                                               Int64}})::Cvoid
end

function l1qp_terminate(::Type{Float64}, ::Type{Int32}, data, control, inform)
  @ccall libgalahad_double.l1qp_terminate(data::Ptr{Ptr{Cvoid}},
                                          control::Ptr{l1qp_control_type{Float64,
                                                                         Int32}},
                                          inform::Ptr{l1qp_inform_type{Float64,
                                                                       Int32}})::Cvoid
end

function l1qp_terminate(::Type{Float64}, ::Type{Int64}, data, control, inform)
  @ccall libgalahad_double_64.l1qp_terminate_64(data::Ptr{Ptr{Cvoid}},
                                                control::Ptr{l1qp_control_type{Float64,
                                                                               Int64}},
                                                inform::Ptr{l1qp_inform_type{Float64,
                                                                             Int64}})::Cvoid
end

function l1qp_terminate(::Type{Float128}, ::Type{Int32}, data, control, inform)
  @ccall libgalahad_quadruple.l1qp_terminate_q(data::Ptr{Ptr{Cvoid}},
                                               control::Ptr{l1qp_control_type{Float128,
                                                                              Int32}},
                                               inform::Ptr{l1qp_inform_type{Float128,
                                                                            Int32}})::Cvoid
end

function l1qp_terminate(::Type{Float128}, ::Type{Int64}, data, control, inform)
  @ccall libgalahad_quadruple_64.l1qp_terminate_q_64(data::Ptr{Ptr{Cvoid}},
                                                     control::Ptr{l1qp_control_type{Float128,
                                                                                    Int64}},
                                                     inform::Ptr{l1qp_inform_type{Float128,
                                                                                  Int64}})::Cvoid
end

function run_sif(::Val{:l1qp}, ::Val{:single}, path_libsif::String,
                 path_outsdif::String)
  cmd = setup_env_lbt(`$(GALAHAD_jll.runl1qp_sif_single()) $path_libsif $path_outsdif`)
  run(cmd)
  return nothing
end

function run_sif(::Val{:l1qp}, ::Val{:double}, path_libsif::String,
                 path_outsdif::String)
  cmd = setup_env_lbt(`$(GALAHAD_jll.runl1qp_sif_double()) $path_libsif $path_outsdif`)
  run(cmd)
  return nothing
end
