export galahad_linear_solver, run_sif, run_qplib

function galahad_linear_solver(solver::String)
  nchar = length(solver)
  (nchar > 30) && error("The solver can't have more than 30 characters.")

  result = zeros(Cchar, 31)
  for i in 1:nchar
    result[i] = Cchar(solver[i])
  end
  for i in nchar+1:30
    result[i] = Cchar(' ')
  end

  return ntuple(i -> result[i], 31)
end

function setup_env_lbt(command::Cmd)
  config = LinearAlgebra.BLAS.lbt_get_config()
  lbt_default_libs = get(ENV, "LBT_DEFAULT_LIBS", join([lib.libname for lib in config.loaded_libs], ";"))
  command = addenv(command, "LBT_DEFAULT_LIBS" => lbt_default_libs)
  return command
end

# Command of the GALAHAD executable `name`, from GALAHAD_jll or from a custom installation
function galahad_executable(name::String)
  if GALAHAD_INSTALLATION == "YGGDRASIL"
    isdefined(GALAHAD_jll, Symbol(name)) || error("The executable $name is not provided by GALAHAD_jll.")
    return getproperty(GALAHAD_jll, Symbol(name))()
  else
    path = joinpath(galahad_bindir, name * exeext)
    isfile(path) || error("The executable $path does not exist.")
    return `$path`
  end
end

"""
    run_sif(solver::Symbol, precision::Symbol, path_libsif::String, path_outsdif::String; int64::Bool=false)

Solve the decoded SIF problem whose shared library is `path_libsif` and whose data file
is `path_outsdif` with the GALAHAD package `solver`, by calling the executable
`run_sif_<precision>` (`run_sif_<precision>_64` if `int64` is `true`).

If `CUTEst.jl` is installed, you can also provide the path to the `SIF` file, and decoding
and compilation will be handled automatically for the user (32-bit integers only):

    run_sif(solver::Symbol, precision::Symbol, path_sif::String)

The options of the driver and of the solver are read from the specfile `RUN<SOLVER>.SPC`
of the current directory, if it exists (for example `RUNTRU.SPC` for `:tru`); its files,
such as the solution file, are written in the current directory.
The problems solved by `:lancelot` and `:lancelot_steering` must be decoded for LANCELOT
(`sifdecoder -p 0`), which the version taking a `SIF` file does.

The supported solvers are: `:arc`, `:bgo`, `:blls`, `:bllsb`, `:bnls`,
`:bqp`, `:bqpb`, `:cdqp`, `:clls`, `:cqp`, `:demo`, `:dgo`, `:dlp`,
`:dps`, `:dqp`, `:eqp`, `:expo`, `:fdh`, `:filtrane`, `:glrt`, `:gltr`, `:l1qp`,
`:l2rt`, `:lancelot`, `:lancelot_steering`, `:lls`, `:lpa`, `:lpb`, `:lpqp`, `:lqr`,
`:lqt`, `:lsrt`, `:lstr`, `:miqr`, `:nls`, `:nodend`, `:nrek`, `:presolve`,
`:qp`, `:qpa`, `:qpb`, `:qpc`, `:rqs`, `:sbls`, `:sha`, `:sils`, `:slls`, `:sllsb`,
`:sls`, `:snls`, `:ssls`, `:trb`, `:trek`, `:trs`, `:tru`, `:ugo`, `:warm`, and `:wcp`.

The supported precisions are: `:single`, `:double` and `:quadruple`.
"""
function run_sif end

function run_sif(solver::Symbol, precision::Symbol, path_libsif::String, path_outsdif::String;
                 int64::Bool=false)
  exe = galahad_executable("run_sif_$precision" * (int64 ? "_64" : ""))
  run(setup_env_lbt(`$exe $solver $path_libsif $path_outsdif`))
  return nothing
end

"""
    run_qplib(solver::Symbol, precision::Symbol, path_qplib::String; int64::Bool=false)

Solve the problem stored in the QPLIB file `path_qplib` with the GALAHAD package `solver`,
by calling the executable `run_qplib_<precision>` (`run_qplib_<precision>_64` if `int64`
is `true`).

The options of the driver and of the solver are read from the specfile `RUN<SOLVER>.SPC`
of the current directory, if it exists (for example `RUNCQP.SPC` for `:cqp`); its files,
such as the solution file, are written in the current directory.

The supported solvers are: `:bqp`, `:bqpb`, `:cdqp`, `:cqp`, `:dlp`, `:dqp`, `:l1qp`,
`:lpa`, `:lpb`, `:qp`, `:qpa`, `:qpb`, and `:qpc`.

The supported precisions are: `:single`, `:double` and `:quadruple`.
"""
function run_qplib(solver::Symbol, precision::Symbol, path_qplib::String; int64::Bool=false)
  exe = galahad_executable("run_qplib_$precision" * (int64 ? "_64" : ""))
  run(setup_env_lbt(`$exe $solver $path_qplib`))
  return nothing
end
