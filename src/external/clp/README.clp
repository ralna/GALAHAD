The package CLP (the COIN-OR linear programming solver)

  https://github.com/coin-or/Clp

is not included as part of GALAHAD, but may be called
optionally from GALAHAD's ubersolver LP and QP packages
(set control%solver = 'clp'). CLP is a double-precision
code with 32-bit integers, so data is converted when
called from the single- or quadruple-precision or
64-bit integer versions of GALAHAD.

GALAHAD relies on an environment variable, and if CLP
has not been installed, this is set by default as

  CLP = -lgalahad_clp

This allows GALAHAD to function, but any attempt
to use CLP will result in an error return code.

If you wish to use CLP ...

1. Install the package. On Debian/Ubuntu systems

    sudo apt install coinor-libclp-dev

   suffices. Otherwise, build it from source, for example
   with the coinbrew script

    wget https://raw.githubusercontent.com/coin-or/coinbrew/master/coinbrew
    chmod u+x coinbrew
    ./coinbrew fetch Clp@master
    ./coinbrew build Clp --prefix=$CLP_INSTALL

2. For meson builds, CLP is found automatically if it lies
   on the system library path. Otherwise use

    meson setup builddir -Dlibclp_path=$CLP_INSTALL/lib

   (and, if necessary, -Dlibclp=<name> if the library is not
   called libClp).

3. For the legacy makefiles, call GALAHAD with the environment
   variable

      CLP = -lClp -lCoinUtils

   preceded, for a non-system installation, by

      -L$(CLP_INSTALL)/lib -Wl,-R$(CLP_INSTALL)/lib

Nick Gould
For GALAHAD productions
December 21st 2026
