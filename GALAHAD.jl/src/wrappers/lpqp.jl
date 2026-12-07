export lpqp_control_type

struct lpqp_control_type{T,INT}
  error::INT
  out::INT
  print_level::INT
  infinity::T
  space_critical::Bool
  deallocate_error_fatal::Bool
  h_output_format::NTuple{31,Cchar}
  a_output_format::NTuple{31,Cchar}
  prefix::NTuple{31,Cchar}
end

export lpqp_inform_type

struct lpqp_inform_type{T,INT}
  status::INT
  alloc_status::INT
  bad_alloc::NTuple{81,Cchar}
  time::T
  clock_time::T
end

function run_sif(::Val{:lpqp}, ::Val{:single}, path_libsif::String,
                 path_outsdif::String)
  cmd = setup_env_lbt(`$(GALAHAD_jll.runlpqp_sif_single()) $path_libsif $path_outsdif`)
  run(cmd)
  return nothing
end

function run_sif(::Val{:lpqp}, ::Val{:double}, path_libsif::String,
                 path_outsdif::String)
  cmd = setup_env_lbt(`$(GALAHAD_jll.runlpqp_sif_double()) $path_libsif $path_outsdif`)
  run(cmd)
  return nothing
end
