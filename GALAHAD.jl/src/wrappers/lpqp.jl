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
