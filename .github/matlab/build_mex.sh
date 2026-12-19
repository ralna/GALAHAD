#!/bin/bash
# Build the GALAHAD Matlab interfaces in src/matlab as mex files, against a
# real Matlab and the double-precision library of a meson build.
#
# usage: build_mex.sh <meson build directory> <output directory>
#
# The build directory must hold libgalahad_double (shared), built with the
# Fortran compiler $FC (default gfortran) that mex is told to use here.
#
# The files of src/matlab are of two kinds:
#  - the modules galahad_matlab.F90, galahad_transfer_matlab.F90 and
#    galahad_<package>_matlab_types.F90, which are compiled into the static
#    library libgalahad_matlab.a. They depend on each other, so they are
#    compiled repeatedly until no more succeed (as in
#    .github/matlab_stub/compile_matlab.sh);
#  - the gateways galahad_<package>.F90 (those with a mexFunction), each
#    built by mex into galahad_<package>.<mexext> in the output directory.
#
# Every gateway is attempted; the script fails if any of them, or any of the
# modules, could not be built.

set -u
if [ $# -ne 2 ]; then
  echo "usage: $0 <meson build directory> <output directory>" ; exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
galahad=$(cd "$here/../.." && pwd)
build=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
FC=${FC:-gfortran}

matlabroot=$(dirname "$(dirname "$(readlink -f "$(command -v mex)")")")
modules=$build/libgalahad_double.so.p
work=$out/build
rm -rf "$work" ; mkdir -p "$work"

# flags shared by the modules and the gateways, as for the make build
# (src/matlab/makemaster)
fflags="-cpp -fPIC -O2 -fopenmp -ffree-line-length-none"
fflags="$fflags -fallow-argument-mismatch -fallow-invalid-boz"
incs="-I$matlabroot/extern/include -I$galahad/include -I$modules -I$work"

# 1. the helper modules. They include Matlab's fintrf.h, so they are
#    compiled with the API macros that mex -largeArrayDims uses for the
#    gateways; otherwise fintrf.h selects a different API version for them,
#    and mex refuses to link the two ("incompatible options -R2017b and
#    -R2018a")

api="-DMX_COMPAT_64 -DMATLAB_DEFAULT_RELEASE=R2017b -DUSE_MEX_CMD"

todo=$(grep -L mexFunction "$galahad"/src/matlab/*.F90)
nmod=$(echo "$todo" | wc -w)
while true; do
  left=""
  for f in $todo; do
    name=$(basename "$f" .F90)
    # shellcheck disable=SC2086
    if ! "$FC" $fflags $api $incs -J"$work" -c "$f" -o "$work/$name.o" \
           > "$work/$name.log" 2>&1 ; then
      left="$left $f"
    fi
  done
  [ "$left" = "$todo" ] || [ -z "$left" ] && break
  todo=$left
done
if [ -n "$left" ]; then
  for f in $left; do
    name=$(basename "$f" .F90)
    echo "==== module $name failed to compile:"
    grep -E -B4 "Error" "$work/$name.log" | head -20
  done
  exit 1
fi
ar rcs "$work/libgalahad_matlab.a" "$work"/*.o
echo "compiled the $nmod Matlab interface modules into libgalahad_matlab.a"

# 2. the gateways. The gateways declare what they exchange with Matlab
#    with explicit kinds (INTEGER * 4, mwSize, mwPointer) and expect default
#    integers and logicals to be those of the modules and of the library.
#    Recent releases of mex add -fdefault-integer-8 to every compilation,
#    after any FFLAGS given here, so mex is given a compiler that drops it

wrapper=$work/fc_for_mex
cat > "$wrapper" <<EOF2
#!/bin/bash
args=()
for a in "\$@"; do
  [ "\$a" = -fdefault-integer-8 ] || args+=("\$a")
done
exec $FC "\${args[@]}"
EOF2
chmod +x "$wrapper"

failed=""
ngate=0
# shellcheck disable=SC2013
for f in $(grep -l mexFunction "$galahad"/src/matlab/*.F90); do
  name=$(basename "$f" .F90)
  ngate=$((ngate + 1))
  # shellcheck disable=SC2086
  if mex -v -largeArrayDims FC="$wrapper" \
         FFLAGS="$fflags" \
         LDFLAGS="\$LDFLAGS -fopenmp -Wl,-rpath,$build" \
         $incs "$f" -output "$name" -outdir "$out" \
         "$work/libgalahad_matlab.a" -L"$build" -lgalahad_double \
         > "$work/$name.mex.log" 2>&1 ; then
    echo "built $name"
  else
    echo "==== $name failed to build:"
    grep -E -B4 -A2 "Error|error" "$work/$name.mex.log" | head -30
    if [ -z "$failed" ]; then
      echo "---- end of the mex log, for the first failure:"
      grep -v "Nonexistent include" "$work/$name.mex.log" | tail -25
    fi
    failed="$failed $name"
  fi
done

if [ -n "$failed" ]; then
  echo "$(echo "$failed" | wc -w) of $ngate gateways failed:$failed"
  exit 1
fi
echo "all $ngate Matlab gateways built"
