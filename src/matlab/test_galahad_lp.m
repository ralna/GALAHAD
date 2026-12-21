% test galahad_lp
% Nick Gould for GALAHAD productions 21/December/2026

clear A SA control inform

% minimize f + g' x subject to c_l <= A x <= c_u and x_l <= x <= x_u,
% whose unique solution is x = ( 1/2, 0, 2 ), with optimal value 3/2

f = 1.0 ;
g = [ 1.0, 2.0, 0.0 ] ;
A = [ 2.0, 1.0, 0.0 ; 0.0, 1.0, 1.0 ] ;
c_l = [ 1.0, 2.0 ] ;
c_u = [ 2.0, 2.0 ] ;
x_l = [ -1.0, -inf, -inf ] ;
x_u = [ 1.0, inf, 2.0 ] ;
SA = sparse(A) ;

% solve with the dlp solver, given as the last argument

[ control ] = galahad_lp( 'initial', 'dlp' ) ;
%control.print_level = 1 ;

fprintf('solve sparse example with dlp \n')
[ x, inform, aux ] = galahad_lp( g, f, SA, c_l, c_u, x_l, x_u, control, ...
                                 'dlp' ) ;
disp( sprintf( '%s %13.6e %s %2.0f', ...
  ' - lp: optimal f =', inform.obj, '- status =', inform.status ) )

% solve with the default solver (lpb)

[ control ] = galahad_lp( 'initial' ) ;

fprintf('solve dense example \n')
[ x, inform, aux ] = galahad_lp( g, f, A, c_l, c_u, x_l, x_u, control ) ;
disp( sprintf( '%s %13.6e %s %2.0f', ...
  ' - lp: optimal f =', inform.obj, '- status =', inform.status ) )

fprintf('solve sparse example \n')
[ x, inform, aux ] = galahad_lp( g, f, SA, c_l, c_u, x_l, x_u, control ) ;
disp( sprintf( '%s %13.6e %s %2.0f', ...
  ' - lp: optimal f =', inform.obj, '- status =', inform.status ) )
