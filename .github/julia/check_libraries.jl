# Check that the GALAHAD libraries (single, double and quadruple precision,
# each with 32- and 64-bit integers) do not clash when they are loaded
# together: no Fortran module may be built into two of them, and no symbol
# may be exported by two of them, unless it is listed below as shared.
# Run it from the top of the source tree after building builddir_int32 and
# builddir_int64 with meson (see the Consistency workflow).
using Test

const root = joinpath(@__DIR__, "..", "..")

# (library, integer size), with the library name as meson builds it
const libraries = [("libgalahad_single", 32), ("libgalahad_double", 32),
                   ("libgalahad_quadruple", 32), ("libgalahad_single_64", 64),
                   ("libgalahad_double_64", 64), ("libgalahad_quadruple_64", 64)]

library_dir(lib, int) = joinpath(root, "builddir_int$int", "$lib.so.p")

# the .mod files that meson writes for a library
exported_modules(lib, int) = filter(endswith(".mod"), readdir(library_dir(lib, int)))

# the symbols that meson lists as exported by a library
function exported_symbols(lib, int)
  lines = split(read(joinpath(library_dir(lib, int), "$lib.so.symbols"), String), '\n', keepempty=false)[2:end]
  return [split(line, " ", keepempty=false)[1] for line in lines]
end

# Fortran modules that may be built into several libraries
shared_modules = ["galahad_blas_interface",
                  "galahad_lapack_interface",
                  "galahad_clock",
                  "galahad_string",
                  "galahad_symbols",
                  "galahad_tools",
                  "galahad_copyright",
                  "galahad_hash",
                  "galahad_common_ciface",
                  "galahad_hash_ciface",
                  "galahad_version",
                  "galahad_version_64",
                  "galahad_version_ciface",
                  "galahad_version_ciface_64",
                  "gal_hsl_kinds",
                  "gal_hsl_kinds_64",
                  "gal_hsl_kb22_long_integer",
                  "gal_hsl_mc68_integer",
                  "gal_hsl_mc78_integer",
                  "gal_hsl_of01_integer",
                  "gal_hsl_zb01_integer",
                  "gal_hsl_mc68_integer_ciface",
                  "gal_hsl_mc68_integer_64_ciface",
                  "galahad_kinds",
                  "galahad_kinds_64",
                  "mkl_pardiso",
                  "mkl_pardiso_private",
                  "lancelot_hsl_routines",
                  "galahad_spmf_enums",
                  "galahad_pastixf_enums",
                  "galahad_pastixf_interfaces",
                  "galahad_spmf_interfaces",
                  "galahad_topology",
                  "galahad_topology_64",
                  # stand-ins for the Fortran interfaces of
                  # OSQP and QPALM (src/dum), compiled when
                  # these packages are not available; their
                  # names are fixed by the packages' authors
                  "osqp",
                  "qpalm_fiface",
                  ]

shared_module(mod) = any(x -> (x * ".mod") == mod || (x * "_64.mod") == mod, shared_modules)

# Symbols that may be exported by several libraries
shared_symbol_modules = ["hash_MOD", "string_MOD", "string_64_MOD", "clock_MOD", "copyright_MOD", "symbols_MOD", "tools_MOD",
                         "common_ciface_MOD", "hash_ciface_MOD", "hash_64_MOD", "hash_ciface_64_MOD", "hsl_kb22_long_integer_MOD",
                         "hsl_mc68_integer_ciface_MOD", "hsl_mc68_integer_MOD", "hsl_mc78_integer_MOD", "hsl_mc78_integer_64_MOD", "hsl_zb01_integer_MOD",
                         "hsl_of01_integer_MOD", "hsl_of01_integer_64_MOD", "mkl_pardiso_private_MOD", "pastixf_enums_MOD", "pastixf_interfaces_MOD", "spmf_enums_MOD",
                         "pastixf_enums_64_MOD", "mkl_pardiso_private_64_MOD", "spmf_enums_64_MOD",
                         "tools_64_MOD", "galahad_symbols_64_MOD", "hsl_mc68_integer_64_ciface_MOD", "hsl_kb22_long_integer_64_MOD",
                         "common_ciface_64_MOD", "clock_64_MOD", "hsl_mc68_integer_64_MOD", "hsl_zb01_integer_64_MOD", "copyright_64_MOD",
                         "version_64_MOD", "galahad_topology_MOD", "galahad_topology_64_MOD",
                         "galahad_version_MOD", "galahad_spmf_interfaces_MOD",
                         "galahad_spmf_interfaces_64_MOD",  "galahad_pastixf_interfaces_MOD", "galahad_pastixf_interfaces_64_MOD",
                         "galahad_kinds_MOD", "galahad_kinds_64_MOD", "gal_hsl_kinds_MOD", "gal_hsl_kinds_64_MOD"]

metis_adapters = ["galahad_nodend4_adapter", "galahad_nodend51_adapter", "galahad_nodend52_adapter"]

metis_symbols = ["PrintBackTrace", "errexit", "getpathname", "iAllocMatrix", "iFreeMatrix", "iSetMatrix", "iargmax", "iargmax_n",
                 "iargmin", "iarray2csr", "iaxpy", "icopy", "idot", "iincset", "ikvAllocMatrix", "ikvFreeMatrix", "ikvSetMatrix",
                 "ikvcopy", "ikvmalloc", "ikvrealloc", "ikvset", "ikvsmalloc", "ikvsortd", "ikvsorti", "ikvsortii", "imalloc",
                 "imax", "imin", "inorm2", "ipqCheckHeap", "ipqCreate", "ipqDelete", "ipqDestroy", "ipqFree", "ipqGetTop", "ipqInit",
                 "ipqInsert", "ipqLength", "ipqReset", "ipqSeeKey", "ipqSeeTopKey", "ipqSeeTopVal", "ipqUpdate", "irandArrayPermuteFine",
                 "irandArrayPermute", "irandInRange", "irand", "irealloc", "iscale", "iset", "ismalloc", "isortd", "isorti", "isrand",
                 "isum", "rAllocMatrix", "rFreeMatrix", "rSetMatrix", "rargmax", "rargmax_n", "rargmin", "raxpy", "rcopy", "rdot",
                 "rincset", "rkvAllocMatrix", "rkvFreeMatrix", "rkvSetMatrix", "rkvcopy", "rkvmalloc", "rkvrealloc", "rkvset", "rkvsmalloc",
                 "rkvsortd", "rkvsorti", "rmalloc", "rmax", "rmin", "rnorm2", "rpqCheckHeap", "rpqCreate", "rpqDelete", "rpqDestroy",
                 "rpqFree", "rpqGetTop", "rpqInit", "rpqInsert", "rpqLength", "rpqReset", "rpqSeeKey", "rpqSeeTopKey", "rpqSeeTopVal",
                 "rpqUpdate", "rrealloc", "rscale", "rset", "rsmalloc", "rsortd", "rsorti", "rsum", "uvwsorti"]

# Names fixed by the authors of the optional external packages, exported by
# the stand-ins compiled when a package is not available (src/dum: BPMPD,
# BQPD, HiGHS, NAG, SCS) and by the common blocks through which GALAHAD sets
# the parameters of BPMPD (src/external/bpmpd) and BQPD
external_symbols = ["bpmpdx_", "ascal_", "compl_", "drop_", "factor_", "initv_",
                    "itref_", "numer_", "param_", "predc_", "predp_", "pretol_",
                    "regul_", "setden_", "sprnod_", "toler_",
                    "bqpd_", "epsc_", "gdotx_", "iprintc_", "noutc_",
                    "refactorc_", "repc_", "wsc_",
                    "e04npf_", "e04nqf_", "e04nrf_", "e04nsf_", "e04ntf_",
                    "e04nuf_", "x04aaf_",
                    "scs", "scs_finish", "scs_init", "scs_set_default_settings",
                    "scs_solve", "scs_update", "scs_version"]

# and by the stand-ins for the Fortran interface modules of OSQP and QPALM
external_module_prefixes = ["__osqp_MOD_", "__qpalm_fiface_MOD_"]

unknown_symbols = ["errexit", "getpathname", "gkfooo", "main", "PrintBackTrace",
                   "Test_ND", "VerifyND", "xerbla2_"]

function shared_symbol(symbol, int1, int2)
  flag1 = startswith(symbol, "galahad_") && endswith(symbol, "_") && (int1 == int2 == 32)
  flag2 = startswith(symbol, "galahad_") && endswith(symbol, "64_") && (int1 == int2 == 64)
  flag3 = startswith(symbol, "cutest_") && endswith(symbol, "_")
  flag4 = mapreduce(x -> contains(symbol, x), |, shared_symbol_modules) && (int1 == int2)
  flag5 = startswith(symbol, "gk_") || startswith(symbol, "galmetis__") || startswith(symbol, "libmetis__")
  flag6 = mapreduce(x -> startswith(symbol, x), |, ["galahad_pardiso", "galahad_pastix", "galahad_spm", "galahad_metis", "galahad_mpi", "galahad_wsmp", "galahad_mkl_pardiso", "galahad_ws"])
  flag7 = mapreduce(x -> symbol == x, |, ["fun_", "grad_", "hprod_", "jprod_", "hess_"]) || mapreduce(x -> startswith(symbol, x), |, ["elfun", "group", "range"])
  flag8 = mapreduce(x -> symbol == x, |, ["version_galahad", "METIS_Free", "METIS_NodeND", "METIS_SetDefaultOptions", "gal_kb07ai_"]) && (int1 == int2 == 32)
  flag9 = mapreduce(x -> symbol == x, |, ["version_galahad_64", "METIS_Free_64", "METIS_NodeND_64", "METIS_SetDefaultOptions_64", "gal_kb07ai_64_"]) && (int1 == int2 == 64)
  flag10 = mapreduce(x -> symbol == x, |, ["CoarsenGraphNlevels", "ComputeBFSOrdering", "Greedy_KWayEdgeCutOptimize", "Greedy_KWayEdgeStats", "GrowBisectionNode2"])
  flag11 = mapreduce(x -> symbol == x, |, unknown_symbols)
  flag12 = mapreduce(x -> symbol == x || symbol == x * "_64", |, metis_adapters)
  flag13 = mapreduce(x -> symbol == x * "_51" || symbol == x * "_51_64" || symbol == x * "_52" || symbol == x * "_52_64", |, metis_symbols)
  flag14 = mapreduce(x -> symbol == x, |, external_symbols) || startswith(symbol, "Highs_") || startswith(symbol, "Clp_") || startswith(symbol, "galahad_soplex_") || startswith(symbol, "galahad_piqp_") || startswith(symbol, "galahad_smf_")
  flag15 = mapreduce(x -> startswith(symbol, x), |, external_module_prefixes)
  return flag1 || flag2 || flag3 || flag4 || flag5 || flag6 || flag7 || flag8 ||
         flag9 || flag10 || flag11 || flag12 || flag13 || flag14 || flag15
end

# Print the items found in both libraries of a pair that are not shared
function report(kind, items, name)
  println("---------------------------------------------------------------------------------------------------------------------------")
  println("The following $kind are in both the libraries $name:")
  foreach(println, items)
  println("---------------------------------------------------------------------------------------------------------------------------")
  println()
  return length(items)
end

n_modules = 0
n_symbols = 0
for i in 1:length(libraries), j in i+1:length(libraries)
  (lib1, int1), (lib2, int2) = libraries[i], libraries[j]
  name = "$lib1.so and $lib2.so"
  modules = filter(!shared_module, intersect(exported_modules(lib1, int1), exported_modules(lib2, int2)))
  symbols = filter(x -> !shared_symbol(x, int1, int2), intersect(exported_symbols(lib1, int1), exported_symbols(lib2, int2)))
  global n_modules += report("modules", modules, name)
  global n_symbols += report("symbols", symbols, name)
end

@testset "GALAHAD libraries" begin
  @test n_modules == 0
  @test n_symbols == 0
end
