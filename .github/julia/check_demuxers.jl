# Check that the generic drivers src/run/run_sif.F90 and src/run/run_qplib.F90
# know every GALAHAD package with a SIF or QPLIB interface.
#
# A package takes part in the meson build if its directory is reached by the
# (uncommented) subdir() calls from the root meson.build. For each such package,
# a driver src/<package>/run<name>_sif.F90 must be registered in its meson.build
# with "galahad_sif_packages += ['<name>']", and a driver
# src/<package>/run<name>_qplib.F90 with
# "galahad_qplib_packages += [['<name>', files('run<name>_qplib.F90')]]".
#
# Every registered name must then have a "CASE ( '<name>' )" in the generic
# driver and an entry in its array packages, which it prints when it is given
# an unknown name. It must also have a test in galahad_sif_tests or
# galahad_qplib_tests (root meson.build) and in sif_tests or qplib_tests
# (GALAHAD.jl/test/test_run.jl). Conversely, each of these lists may only hold
# registered names.

using Test

const root = normpath(joinpath(@__DIR__, "..", ".."))

uncomment(line) = strip(split(line, '#'; limit=2)[1])

# Directories reached by the active subdir() calls, starting from the root
function active_directories(dir::String=root, dirs::Vector{String}=String[])
  path = joinpath(dir, "meson.build")
  isfile(path) || return dirs
  dir == root || push!(dirs, dir)
  for line in eachline(path)
    for m in eachmatch(r"subdir\(\s*'([^']+)'\s*\)", uncomment(line))
      active_directories(normpath(joinpath(dir, m.captures[1])), dirs)
    end
  end
  return dirs
end

# The text of the meson.build of a directory, without comments
meson_code(dir) = join(uncomment.(readlines(joinpath(dir, "meson.build"))), "\n")

# The "CASE ( 'name' )" labels of a generic driver
function cases(file::String)
  code = read(joinpath(root, "src", "run", file), String)
  return Set(m.captures[1] for m in eachmatch(r"CASE\s*\(\s*'([a-z0-9_]+)'\s*\)", code))
end

sif_packages = Set{String}()
qplib_packages = Set{String}()
unregistered = String[]

for dir in active_directories()
  code = meson_code(dir)
  sif = Set{String}()
  for m in eachmatch(r"galahad_sif_packages\s*\+=\s*\[([^\]]*)\]", code)
    union!(sif, m2.captures[1] for m2 in eachmatch(r"'([a-z0-9_]+)'", m.captures[1]))
  end
  qplib = Set(m.captures[1] for m in eachmatch(r"galahad_qplib_packages\s*\+=\s*\[\s*\[\s*'([a-z0-9_]+)'", code))
  for file in readdir(dir)
    m = match(r"^run([a-z0-9_]+)_sif\.F90$", file)
    if m !== nothing && !(m.captures[1] in sif)
      push!(unregistered, "$(relpath(joinpath(dir, file), root)) is not registered in galahad_sif_packages")
    end
    m = match(r"^run([a-z0-9_]+)_qplib\.F90$", file)
    if m !== nothing && !(m.captures[1] in qplib)
      push!(unregistered, "$(relpath(joinpath(dir, file), root)) is not registered in galahad_qplib_packages")
    end
  end
  union!(sif_packages, sif)
  union!(qplib_packages, qplib)
end

sif_cases = cases("run_sif.F90")
qplib_cases = cases("run_qplib.F90")

# The names in the array "packages = [ CHARACTER ( LEN = n ) :: ... ]" of a
# generic driver
function listed(file::String)
  code = read(joinpath(root, "src", "run", file), String)
  m = match(r"::\s*packages\s*=\s*\[(.*?)\]"s, code)
  m === nothing && return Set{String}()
  return Set(m2.captures[1] for m2 in eachmatch(r"'([a-z0-9_]+)'", m.captures[1]))
end
sif_listed = listed("run_sif.F90")
qplib_listed = listed("run_qplib.F90")

# The packages tested by galahad_sif_tests and galahad_qplib_tests
function tested(list::String)
  code = meson_code(root)
  m = match(Regex(list * raw"\s*=\s*\[(.*?)\]\s*\n\s*\n", "s"), code * "\n\n")
  m === nothing && return Set{String}()
  return Set(m2.captures[1] for m2 in eachmatch(r"\[\s*'([a-z0-9_]+)'", m.captures[1]))
end
sif_tested = tested("galahad_sif_tests")
qplib_tested = tested("galahad_qplib_tests")

# The packages tested by sif_tests and qplib_tests in the Julia tests
function julia_tested(list::String)
  code = read(joinpath(root, "GALAHAD.jl", "test", "test_run.jl"), String)
  m = match(Regex("const " * list * raw"\s*=\s*\[(.*?)\]\s*\n\s*\n", "s"), code * "\n\n")
  m === nothing && return Set{String}()
  return Set(m2.captures[1] for m2 in eachmatch(r"\(\s*:([a-z0-9_]+)\s*,", m.captures[1]))
end
sif_julia = julia_tested("sif_tests")
qplib_julia = julia_tested("qplib_tests")

foreach(println, unregistered)
for name in sort(collect(setdiff(sif_packages, sif_cases)))
  println("The SIF package $name has no CASE in src/run/run_sif.F90")
end
for name in sort(collect(setdiff(sif_cases, sif_packages)))
  println("The CASE $name of src/run/run_sif.F90 is not a registered SIF package")
end
for name in sort(collect(setdiff(qplib_packages, qplib_cases)))
  println("The QPLIB package $name has no CASE in src/run/run_qplib.F90")
end
for name in sort(collect(setdiff(qplib_cases, qplib_packages)))
  println("The CASE $name of src/run/run_qplib.F90 is not a registered QPLIB package")
end

for (file, list, labels) in (("run_sif.F90", sif_listed, sif_cases),
                              ("run_qplib.F90", qplib_listed, qplib_cases))
  for name in sort(collect(setdiff(labels, list)))
    println("The CASE $name of src/run/$file is missing from its array packages")
  end
  for name in sort(collect(setdiff(list, labels)))
    println("The name $name of the array packages of src/run/$file has no CASE")
  end
end

for name in sort(collect(setdiff(sif_packages, sif_tested)))
  println("The SIF package $name has no test in galahad_sif_tests")
end
for name in sort(collect(setdiff(sif_tested, sif_packages)))
  println("The test $name of galahad_sif_tests is not a registered SIF package")
end
for name in sort(collect(setdiff(qplib_packages, qplib_tested)))
  println("The QPLIB package $name has no test in galahad_qplib_tests")
end
for name in sort(collect(setdiff(qplib_tested, qplib_packages)))
  println("The test $name of galahad_qplib_tests is not a registered QPLIB package")
end

for (kind, registered, list) in (("SIF", sif_packages, sif_julia),
                                 ("QPLIB", qplib_packages, qplib_julia))
  for name in sort(collect(setdiff(registered, list)))
    println("The $kind package $name has no test in GALAHAD.jl/test/test_run.jl")
  end
  for name in sort(collect(setdiff(list, registered)))
    println("The $kind test $name of GALAHAD.jl/test/test_run.jl is not a registered package")
  end
end

println("$(length(sif_packages)) SIF packages and $(length(qplib_packages)) QPLIB packages registered.")

@testset "Demuxers" begin
  @test isempty(unregistered)
  @test sif_packages == sif_cases
  @test qplib_packages == qplib_cases
  @test sif_listed == sif_cases
  @test qplib_listed == qplib_cases
  @test sif_packages == sif_tested
  @test qplib_packages == qplib_tested
  @test sif_packages == sif_julia
  @test qplib_packages == qplib_julia
end
