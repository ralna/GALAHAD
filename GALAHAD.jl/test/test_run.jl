# Tests of the generic executables run_qplib_<precision> and run_sif_<precision>
# through run_qplib and run_sif. They are only available with a custom
# installation of GALAHAD built with -Dbinaries=true (JULIA_GALAHAD_LIBRARY_PATH),
# and run_sif_<precision> needs CUTEst as well.
#
# Each driver reads its options from the specfile RUN<SOLVER>.SPC of the current
# directory. The tests ask it to write the solution in GALAHAD_TEST.SOL, and
# check that this file was written.

using Test
using CUTEst

const solution_file = "GALAHAD_TEST.SOL"

function write_specfile(section::String)
  open("$section.SPC", "w") do io
    println(io, "BEGIN $section SPECIFICATIONS")
    println(io, "  write-solution                            YES")
    println(io, "  solution-file-name                        $solution_file")
    println(io, "END $section SPECIFICATIONS")
  end
  return nothing
end

# Run solver in a new directory, with the specfile section if it is not empty.
# A solver that is not available, such as SILS without HSL, stops with status
# -26 (GALAHAD_unavailable_option) and writes no solution, which is accepted
# as in the meson tests
function run_with_specfile(f::Function, section::String)
  cd(mktempdir()) do
    isempty(section) || write_specfile(section)
    open("output.txt", "w") do io
      redirect_stdout(f, io)
    end
    output = read("output.txt", String)
    print(output)
    isempty(section) && return true
    isfile(solution_file) && filesize(solution_file) > 0 && return true
    return occursin(r"^\s*-26\s"m, output)
  end
end

# [solver, problem, specfile section]
const qplib_tests = [(:bqp, "BQPBAND", "RUNBQP"), (:bqpb, "BQPBAND", "RUNBQPB"),
                     (:cdqp, "QPBAND", "RUNCDQP"), (:cqp, "QPBAND", "RUNCQP"),
                     (:dlp, "LPBAND", "RUNDLP"), (:dqp, "QPBAND", "RUNDQP"),
                     (:l1qp, "QPBAND", "RUNL1QP"), (:lp, "LPBAND", "RUNLP"),
                     (:lpa, "LPBAND", ""), (:lpb, "LPBAND", "RUNLPB"),
                     (:qp, "QPBAND", "RUNQP"),
                     (:qpa, "QPBAND", "RUNQPA"), (:qpb, "QPBAND", "RUNQPB"),
                     (:qpc, "QPBAND", "RUNQPC")]

# An empty section means that the driver writes no solution file
const sif_tests = [(:arc, "ALLINITU", "RUNARC"), (:bgo, "CAMEL6", "RUNBGO"),
                   (:blls, "CLUSTER", "RUNBLLS"), (:bllsb, "AQP", "RUNBLLSB"),
                   (:bnls, "MGH09", "RUNBNLS"), (:bqp, "BQPBAND", "RUNBQP"),
                   (:bqpb, "BQPBAND", "RUNBQPB"), (:cdqp, "QPBAND", "RUNCDQP"),
                   (:clls, "AQP", "RUNCLLS"), (:cqp, "QPBAND", "RUNCQP"),
                   (:demo, "ALLINITU", ""), (:dgo, "CAMEL6", "RUNDGO"),
                   (:dlp, "LPBAND", "RUNDLP"), (:dps, "ALLINITU", ""),
                   (:dqp, "QPBAND", "RUNDQP"), (:eqp, "AQP", "RUNEQP"),
                   (:expo, "CLUSTER", "RUNEXPO"), (:fdh, "ALLINITU", "RUNFDH"),
                   (:filtrane, "CLUSTER", "RUNFILTRANE"), (:glrt, "ALLINITU", ""),
                   (:gltr, "ALLINITU", ""), (:l1qp, "QPBAND", "RUNL1QP"),
                   (:l2rt, "ALLINITU", "RUNL2RT"), (:lancelot, "ALLINITC", "RUNLANCELOT"),
                   (:lancelot_steering, "ALLINITC", "RUNLANCELOT"),
                   (:lls, "AQP", "RUNLLS"), (:lp, "LPBAND", "RUNLP"),
                   (:lpa, "LPBAND", ""),
                   (:lpb, "LPBAND", "RUNLPB"), (:lpqp, "AQP", ""),
                   (:lsrt, "ALLINITU", "RUNLSRT"),
                   (:lstr, "ALLINITU", "RUNLSTR"), (:miqr, "AQP", "RUNMIQR"),
                   (:nls, "MGH09", "RUNNLS"), (:nodend, "QPBAND", ""),
                   (:nrek, "ALLINITU", ""), (:presolve, "QPBAND", ""),
                   (:qp, "QPBAND", "RUNQP"), (:qpa, "QPBAND", "RUNQPA"),
                   (:qpb, "QPBAND", "RUNQPB"), (:qpc, "QPBAND", "RUNQPC"),
                   (:rqs, "ALLINITU", ""), (:sbls, "AQP", "RUNSBLS"),
                   (:sha, "ALLINITU", "RUNSHA"), (:sils, "AQP", "RUNSILS"),
                   (:slls, "AQP", "RUNSLLS"), (:sllsb, "AQP", "RUNSLLSB"),
                   (:sls, "AQP", "RUNSLS"), (:snls, "MGH09", "RUNSNLS"),
                   (:ssls, "AQP", "RUNSSLS"), (:trb, "ALLINIT", "RUNTRB"),
                   (:trek, "ALLINITU", ""), (:trs, "ALLINITU", ""),
                   (:tru, "ALLINITU", "RUNTRU"), (:ugo, "ALLINITU", "RUNUGO"),
                   (:wcp, "QPBAND", "RUNWCP")]

has_executable(name) = GALAHAD.GALAHAD_INSTALLATION == "CUSTOM" &&
                       isfile(joinpath(GALAHAD.galahad_bindir, name * GALAHAD.exeext))

@testset "run_qplib" begin
  examples = joinpath(ENV["GALAHAD"], "examples")
  for precision in (:single, :double, :quadruple), int64 in (false, true)
    has_executable("run_qplib_$(precision)" * (int64 ? "_64" : "")) || continue
    @testset "$solver -- $precision -- int64=$int64" for (solver, problem, section) in qplib_tests
      qplib = joinpath(examples, "$problem.qplib")
      @test run_with_specfile(section) do
        run_qplib(solver, precision, qplib; int64)
      end
    end
  end
end

# The SIF problems are decoded and compiled by CUTEst.jl, with 32-bit integers
@testset "run_sif" begin
  examples = joinpath(ENV["GALAHAD"], "examples")
  for precision in (:single, :double)
    has_executable("run_sif_$(precision)") || continue
    libsif_folder = mktempdir()
    @testset "$solver -- $precision" for (solver, problem, section) in sif_tests
      sif = joinpath(examples, "$problem.SIF")
      @test run_with_specfile(section) do
        run_sif(solver, precision, sif; libsif_folder)
      end
    end
  end
end
