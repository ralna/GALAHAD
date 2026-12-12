% GALAHAD_SLBLT -
%
%  Given a symmetric n by n matrix A and an n-vector b or an n by r
%  matrix B, solve the system A x = b or the system AX=B using the
%  multifrontal package SLBLT. The matrix A need not be definite, but
%  if it is known to be positive definite, control.posdef may be set
%  true, and a Cholesky factorization will be used. Advantage is taken
%  of sparse A. Options are provided to factorize a matrix A without
%  solving the system, and to solve systems using previously-determined
%  factors.
%
%  Simple usage -
%
%  to solve a system Ax=b or AX=B
%   [ x, inform ] = galahad_slblt( A, b, control )
%
%  Sophisticated usage -
%
%  to initialize data and control structures prior to factorization
%   [ control ] = galahad_slblt( 'initial' )
%
%  to factorize A
%   [ inform ] = galahad_slblt( 'factor', A, control )
%
%  to solve Ax=b or AX=B using existing factors
%   [ x, inform ] = galahad_slblt( 'solve', b )
%
%  to remove data structures after solution
%   [ inform ] = galahad_slblt( 'final' )
%
%  Usual Input -
%    A: the symmetric matrix A
%    b: a column vector b or matrix of right-hand sides B
%
%  Optional Input -
%    control, a structure containing control parameters.
%      The components are of the form control.value, where
%      value is the name of the corresponding component of
%      the derived type SLBLT_control_type as described in the
%      manual for the fortran 90 package GALAHAD_SLBLT.
%      In particular, control.posdef should be set true if A is
%      known to be positive definite.
%      See: http://galahad.rl.ac.uk/galahad-www/doc/slblt.pdf
%
%  Usual Output -
%   x: the vector of solutions to Ax=b or matrix of solutions to AX=B
%
%  Optional Output -
%    control: see above. Returned values are the defaults
%    inform: a structure containing information parameters
%      The components are of the form inform.value, where
%      value is the name of the corresponding component of
%      the derived type SLBLT_inform_type as described
%      in the manual for the fortran 90 package GALAHAD_SLBLT.
%      See: http://galahad.rl.ac.uk/galahad-www/doc/slblt.pdf
%
% This version copyright Nick Gould for GALAHAD productions 12/December/2026
