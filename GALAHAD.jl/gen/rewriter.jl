# Note: "hsl" is handled explicitly.
packages = ("arc", "bgo", "blls", "bllsb", "bnls", "bqp", "bqpb", "bsc",
            "clls", "convert", "cqp", "cro", "dgo", "dlp", "dps", "dqp",
            "eqp", "expo", "fdc", "fit", "glrt", "gls", "gltr", "hash",
            "ir", "l1qp", "l2rt", "lhs", "llsr", "llst", "lms", "lp", "lpa", "lpb",
            "lpqp", "lsqp", "lsrt", "lstr", "nls", "nodend", "nrek", "presolve",
            "psls", "qp", "qpa", "qpb", "roots", "rpd", "rqs", "sbls", "scu",
            "sec", "sha", "sils", "slls", "sllsb", "sls", "snls", "slblt",
            "ssls", "trb", "trek", "trs", "tru", "ugo", "uls", "version", "wcp")

callbacks = ("galahad_f", "galahad_g", "galahad_h", "galahad_prec", "galahad_hprod",
             "galahad_shprod", "galahad_constant_prec", "galahad_r", "galahad_jr",
             "galahad_hr", "galahad_jrprod", "galahad_hrprod", "galahad_shrprod",
             "galahad_jr_prod", "galahad_jr_scol", "galahad_jr_sprod", "galahad_jr_prods",
             "galahad_fc", "galahad_gj", "galahad_hl", "galahad_fgh")

types = ("control", "time", "inform", "history", "subproblem_control",
         "subproblem_inform", "ainfo", "finfo", "sinfo")

nonparametric_structures_int = ("arc_time_type", "bgo_time_type", "blls_time_type",
                                "bllsb_time_type", "bnls_time_type", "bqp_time_type",
                                "bqpb_time_type", "clls_time_type",
                                "convert_time_type", "cqp_time_type", "cro_time_type",
                                "dgo_time_type", "dps_time_type", "dqp_time_type",
                                "eqp_time_type", "fdc_time_type", "l1qp_time_type",
                                "llsr_time_type",
                                "llsr_history_type", "llst_time_type", "llst_history_type",
                                "lms_time_type", "lp_time_type", "lpa_time_type", "lpb_time_type",
                                "lsqp_time_type", "nls_time_type", "psls_time_type",
                                "qp_time_type", "qpa_time_type", "qpb_time_type", "rqs_time_type",
                                "rqs_history_type", "sbls_time_type", "scu_control_type",
                                "slls_time_type", "sllsb_time_type", "sls_time_type",
                                "snls_time_type", "trb_time_type", "trek_time_type",
                                "nrek_time_type", "trs_time_type", "trs_history_type",
                                "tru_time_type", "ugo_time_type", "wcp_time_type",
                                "nodend_time_type", "expo_time_type", "ssls_time_type")

nonparametric_structures_float = ("bqp_time_type", "bsc_control_type", "convert_control_type",
                                  "fit_control_type","fit_inform_type", "gls_sinfo_type",
                                  "hash_control_type", "hash_inform_type", "lhs_control_type",
                                  "lhs_inform_type", "lms_control_type", "ma48_sinfo",
                                  "mc64_control", "mc64_info", "mc68_control", "mc68_info",
                                  "nodend_control_type", "presolve_inform_type",
                                  "roots_inform_type", "rpd_control_type", "rpd_inform_type",
                                  "scu_control_type", "scu_inform_type", "sec_inform_type",
                                  "sha_control_type")

# Structures that don't have a field with rpc_ but have an inner structure with rpc_ as a field.
special_structures_float = ("convert_inform_type", "cro_inform_type", "lms_inform_type",
                            "ugo_inform_type", "uls_inform_type", "nodend_inform_type",
                            "slblt_inform_type", "ssls_inform_type", "ssls_control_type")

hsl_structures = ("ma48_control", "ma48_ainfo", "ma48_finfo", "ma48_sinfo", "ma57_control",
                  "ma57_ainfo", "ma57_finfo", "ma57_sinfo", "ma77_control", "ma77_info",
                  "ma86_control", "ma86_info", "ma87_control", "ma87_info", "ma97_control",
                  "ma97_info", "mc64_control", "mc64_info", "mc68_control", "mc68_info",
                  "mi20_control", "mi20_solve_control", "mi20_info", "mi28_control", "mi28_info")

function rewrite!(path::String, name::String, optimized::Bool)
  structures = (name == "version") ? "" : "# Structures for $name\n"
  text = read(path, String)
  if optimized
    text = replace(text, "hsl_longc_" => "Int64")
    text = replace(text, "longc_" => "Int64")
    text = replace(text, "real_sp_" => "Float32")
    text = replace(text, "\n    " => "\n  ")

    # GALAHAD
    for type in types
      for package in packages
        type_name = "$(package)_$(type)_type"
        if (type_name ∉ nonparametric_structures_float) && (type_name ∈ nonparametric_structures_int)
          text = replace(text, "::$(type_name)" => "::$(type_name){T}")
          text = replace(text, ", $(type_name)}" => ", $(type_name){T}}")
        end
        if (type_name ∈ nonparametric_structures_float) && (type_name ∉ nonparametric_structures_int)
          text = replace(text, "::$(type_name)" => "::$(type_name){INT}")
          text = replace(text, ", $(type_name)}" => ", $(type_name){INT}}")
        end
        if (type_name ∉ nonparametric_structures_float) && (type_name ∉ nonparametric_structures_int)
          text = replace(text, "::$(type_name)" => "::$(type_name){T,INT}")
          text = replace(text, ", $(type_name)}" => ", $(type_name){T,INT}}")
        end
      end
    end

    # HSL
    for type in ("control", "solve_control", "info", "ainfo", "finfo", "sinfo")
      text = replace(text, "$(type)_d" => "$(type)")
      text = replace(text, "$(type)_i" => "$(type)")
      for hsl in ("ma48", "ma57", "ma77", "ma86", "ma87", "ma97", "mc64", "mc68", "mi20", "mi28")
        type_name = "$(hsl)_$(type)"
        if (type_name ∉ nonparametric_structures_float) && (type_name ∈ nonparametric_structures_int)
          text = replace(text, "::$(type_name)" => "::$(type_name){T}")
        end
        if (type_name ∈ nonparametric_structures_float) && (type_name ∉ nonparametric_structures_int)
          text = replace(text, "::$(type_name)" => "::$(type_name){INT}")
        end
        if (type_name ∉ nonparametric_structures_float) && (type_name ∉ nonparametric_structures_int)
          text = replace(text, "::$(type_name)" => "::$(type_name){T,INT}")
        end
      end
    end

    blocks = split(text, "end\n")
    text = ""

    for variant in ("common", "single", "double", "quadruple")
      global galahad_mp[variant][name] = "// C interface for $(uppercase(name))"
    end
    for (index, code) in enumerate(blocks)
      if contains(code, "function")
        fname = split(split(code, "function ")[2], "(")[1]

        # Set the option for 1-based indexing by default
        both_indexing_packages = ("ugo", "sils", "sha", "sec", "scu", "roots", "lstr", "lsrt", "lms", "lhs",
                                  "l2rt", "ir", "hash", "gltr", "gls", "glrt", "fit", "convert")
        if endswith(fname, "initialize") && (name == "slblt")
          # SLBLT selects the indexing with array_base (0 or 1) rather than f_indexing
          end_routine = "  new_control = @set control[].array_base = one(control[].array_base)\n  control[] = new_control[]\n  return Cvoid\nend\n"
        elseif endswith(fname, "initialize") && !(name in both_indexing_packages)
          end_routine = "  new_control = @set control[].f_indexing = true\n  control[] = new_control[]\n  return Cvoid\nend\n"
        else
          end_routine = "end\n"
        end

        # Int32
        routine_single_int32 = code * end_routine
        routine_double_int32 = code * end_routine
        routine_quadruple_int32 = code * end_routine

        routine_single_int32 = replace(routine_single_int32, "function $fname(" => "function $fname(::Type{Float32}, ::Type{Int32}, ")
        routine_double_int32 = replace(routine_double_int32, "function $fname(" => "function $fname(::Type{Float64}, ::Type{Int32}, ")
        routine_quadruple_int32 = replace(routine_quadruple_int32, "function $fname(" => "function $fname(::Type{Float128}, ::Type{Int32}, ")

        routine_single_int32 = replace(routine_single_int32, "libgalahad_double" => "libgalahad_single")
        routine_quadruple_int32 = replace(routine_quadruple_int32, "libgalahad_double" => "libgalahad_quadruple")

        routine_single_int32 = replace(routine_single_int32, "libgalahad_single.$fname(" => "libgalahad_single.$(fname)_s(")
        routine_quadruple_int32 = replace(routine_quadruple_int32, "libgalahad_quadruple.$fname(" => "libgalahad_quadruple.$(fname)_q(")

        routine_single_int32 = replace(routine_single_int32, "ipc_" => "Int32")
        routine_double_int32 = replace(routine_double_int32, "ipc_" => "Int32")
        routine_quadruple_int32 = replace(routine_quadruple_int32, "ipc_" => "Int32")

        routine_single_int32 = replace(routine_single_int32, "rpc_" => "Float32")
        routine_double_int32 = replace(routine_double_int32, "rpc_" => "Float64")
        routine_quadruple_int32 = replace(routine_quadruple_int32, "rpc_" => "Float128")

        # Float128 should be passed by value as a Cfloat128
        routine_quadruple_int32 = replace(routine_quadruple_int32, "::Float128" => "::Cfloat128")

        for type in types
          for package in packages
            type_name = "$(package)_$(type)_type"
            if (type_name ∉ nonparametric_structures_float) && (type_name ∈ nonparametric_structures_int)
              routine_single_int32 = replace(routine_single_int32, type_name => "$(type_name){Float32}")
              routine_double_int32 = replace(routine_double_int32, type_name => "$(type_name){Float64}")
              routine_quadruple_int32 = replace(routine_quadruple_int32, type_name => "$(type_name){Float128}")

              routine_single_int32 = replace(routine_single_int32, "{Float32}{Float32}" => "{Float32}")
              routine_double_int32 = replace(routine_double_int32, "{Float64}{Float64}" => "{Float64}")
              routine_quadruple_int32 = replace(routine_quadruple_int32, "{Float128}{Float128}" => "{Float128}")
            end
            if (type_name ∈ nonparametric_structures_float) && (type_name ∉ nonparametric_structures_int)
              routine_single_int32 = replace(routine_single_int32, type_name => "$(type_name){Int32}")
              routine_double_int32 = replace(routine_double_int32, type_name => "$(type_name){Int32}")
              routine_quadruple_int32 = replace(routine_quadruple_int32, type_name => "$(type_name){Int32}")

              routine_single_int32 = replace(routine_single_int32, "{Int32}{Int32}" => "{Int32}")
              routine_double_int32 = replace(routine_double_int32, "{Int32}{Int32}" => "{Int32}")
              routine_quadruple_int32 = replace(routine_quadruple_int32, "{Int32}{Int32}" => "{Int32}")
            end
            if (type_name ∉ nonparametric_structures_float) && (type_name ∉ nonparametric_structures_int)
              routine_single_int32 = replace(routine_single_int32, type_name => "$(type_name){Float32,Int32}")
              routine_double_int32 = replace(routine_double_int32, type_name => "$(type_name){Float64,Int32}")
              routine_quadruple_int32 = replace(routine_quadruple_int32, type_name => "$(type_name){Float128,Int32}")

              routine_single_int32 = replace(routine_single_int32, "{Float32,Int32}{Float32,Int32}" => "{Float32,Int32}")
              routine_double_int32 = replace(routine_double_int32, "{Float64,Int32}{Float64,Int32}" => "{Float64,Int32}")
              routine_quadruple_int32 = replace(routine_quadruple_int32, "{Float128,Int32}{Float128,Int32}" => "{Float128,Int32}")
            end
          end
        end

        # Int64
        routine_single_int64 = routine_single_int32
        routine_double_int64 = routine_double_int32
        routine_quadruple_int64 = routine_quadruple_int32

        routine_single_int64 = replace(routine_single_int64, "libgalahad_single" => "libgalahad_single_64")
        routine_double_int64 = replace(routine_double_int64, "libgalahad_double" => "libgalahad_double_64")
        routine_quadruple_int64 = replace(routine_quadruple_int64, "libgalahad_quadruple" => "libgalahad_quadruple_64")

        routine_single_int64 = replace(routine_single_int64, "libgalahad_single_64.$(fname)_s(" => "libgalahad_single_64.$(fname)_s_64(")
        routine_double_int64 = replace(routine_double_int64, "libgalahad_double_64.$(fname)(" => "libgalahad_double_64.$(fname)_64(")
        routine_quadruple_int64 = replace(routine_quadruple_int64, "libgalahad_quadruple_64.$(fname)_q(" => "libgalahad_quadruple_64.$(fname)_q_64(")

        routine_single_int64 = replace(routine_single_int64, "Int32" => "Int64")
        routine_double_int64 = replace(routine_double_int64, "Int32" => "Int64")
        routine_quadruple_int64 = replace(routine_quadruple_int64, "Int32" => "Int64")

        if (name ≠ "hsl")
          text = text * "\n" * "export " * fname * "\n" * routine_single_int32 * "\n" * routine_single_int64 * "\n" *
                                                          routine_double_int32 * "\n" * routine_double_int64 * "\n" *
                                                          routine_quadruple_int32 * "\n" * routine_quadruple_int64

          if name == "version"
            global galahad_mp["common"][name] = galahad_mp["common"][name] * "\n" * prototype(routine_double_int32, "") * "\n" * prototype(routine_double_int64, "_64")
          else
            global galahad_mp["single"][name] = galahad_mp["single"][name] * "\n" * prototype(routine_single_int32, "_s") * "\n" * prototype(routine_single_int64, "_s_64")
            global galahad_mp["double"][name] = galahad_mp["double"][name] * "\n" * prototype(routine_double_int32, "") * "\n" * prototype(routine_double_int64, "_64")
            global galahad_mp["quadruple"][name] = galahad_mp["quadruple"][name] * "\n" * prototype(routine_quadruple_int32, "_q") * "\n" * prototype(routine_quadruple_int64, "_q_64")
          end
        end
      elseif contains(code, "struct ")
        structure = code * "end\n"
        structure_name = split(split(code, "struct ")[2], "\n")[1]
        contains(structure, "rpc_") && (structure_name ∈ nonparametric_structures_float) && error("$structure_name should not be in nonparametric_structures_float.")
        !contains(structure, "rpc_") && (structure_name ∉ nonparametric_structures_float) && (structure_name ∉ special_structures_float) && error("$structure_name should be in nonparametric_structures_float.")
        contains(structure, "ipc_") && (structure_name ∈ nonparametric_structures_int) && error("$structure_name should not be in nonparametric_structures_int.")
        !contains(structure, "ipc_") && (structure_name ∉ nonparametric_structures_int) && error("$structure_name should be in nonparametric_structures_int.")
        structure = replace(structure, "rpc_" => "T")
        structure = replace(structure, "ipc_" => "INT")

        local variant_INT
        local variant_T
        if (structure_name ∉ nonparametric_structures_float) && (structure_name ∉ nonparametric_structures_int)
          structure = replace(structure, Regex("\\b$(structure_name)\\b") => structure_name * "{T,INT}")
          structures = structures * "Ref{$(structure_name){Float32,Int32}}()[]\n"
          structures = structures * "Ref{$(structure_name){Float32,Int64}}()[]\n"
          structures = structures * "Ref{$(structure_name){Float64,Int32}}()[]\n"
          structures = structures * "Ref{$(structure_name){Float64,Int64}}()[]\n"
          structures = structures * "Ref{$(structure_name){Float128,Int32}}()[]\n"
          structures = structures * "Ref{$(structure_name){Float128,Int64}}()[]\n"
          global galahad_mp["single"][name] = galahad_mp["single"][name] * "\n" * galahad_c(structure, "single", true, true)
          global galahad_mp["double"][name] = galahad_mp["double"][name] * "\n" * galahad_c(structure, "double", true, true)
          global galahad_mp["quadruple"][name] = galahad_mp["quadruple"][name] * "\n" * galahad_c(structure, "quadruple", true, true)
          variant_INT = true
          variant_T = true
        elseif (structure_name ∈ nonparametric_structures_float) && (structure_name ∉ nonparametric_structures_int)
          structure = replace(structure, Regex("\\b$(structure_name)\\b") => structure_name * "{INT}")
          structures = structures * "Ref{$(structure_name){Int32}}()[]\n"
          structures = structures * "Ref{$(structure_name){Int64}}()[]\n"
          global galahad_mp["common"][name] = galahad_mp["common"][name] * "\n" * galahad_c(structure, "common", true, false)
        elseif (structure_name ∉ nonparametric_structures_float) && (structure_name ∈ nonparametric_structures_int)
          structure = replace(structure, Regex("\\b$(structure_name)\\b") => structure_name * "{T}")
          structures = structures * "Ref{$(structure_name){Float32}}()[]\n"
          structures = structures * "Ref{$(structure_name){Float64}}()[]\n"
          structures = structures * "Ref{$(structure_name){Float128}}()[]\n"
          global galahad_mp["single"][name] = galahad_mp["single"][name] * "\n" * galahad_c(structure, "single", false, true)
          global galahad_mp["double"][name] = galahad_mp["double"][name] * "\n" * galahad_c(structure, "double", false, true)
          global galahad_mp["quadruple"][name] = galahad_mp["quadruple"][name] * "\n" * galahad_c(structure, "quadruple", false, true)
        else
          structures = structures * "Ref{$(structure_name)}()[]\n"
          global galahad_mp["common"][name] = galahad_mp["common"][name] * "\n" * galahad_c(structure, "common", false, false)
          variant_INT = false
          variant_T = false
        end
        if index == 1
          text = text * "export " * structure_name * "\n\n" * structure
        else
          text = text * "\n" * "export " * structure_name * "\n" * structure
        end
      else
        text = text * code
      end
    end

    isfile("../test/test_structures.jl") || write("../test/test_structures.jl", "using GALAHAD\nusing Quadmath\n\n")
    test = read("../test/test_structures.jl", String)
    structures = structures * "\n"
    structures = replace(structures, "Ref{wcp_inform_type{Float128,Int64}}()[]\n" => "Ref{wcp_inform_type{Float128,Int64}}()[]")
    content = test * structures
    content = replace(content, "\n\n\n" => "\n\n")
    write("../test/test_structures.jl", content)
  end

  # Callbacks
  for callback in callbacks
    text = replace(text, "::Ptr{$(callback)}" => "::Ptr{Cvoid}")
  end

  write(path, text)
end
