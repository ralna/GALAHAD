% test galahad_slblt
% Nick Gould for GALAHAD productions 12/December/2026

clear A SA b x control inform

n = 10 ;
b(1:n,1)= 1.0 ;
b(n,1)=2.9;
A(1:n,1:n) = 0.0 ;
for i = 1:n
 A(i,i) = i-(n/2) ;
end
A(1:n,1) = 1.0 ;
A(1,1:n) = 1.0 ;

[ control ] = galahad_slblt( 'initial' ) ;
control.print_level = 0;

fprintf('solve dense example \n')
[ x, inform ] = galahad_slblt( A, b, control ) ;
disp( sprintf( '%s %13.6e %s %2.0f', ...
  ' - slblt: ||Ax-b|| =', norm(A*x - b), '- status =', inform.status ) )

fprintf('solve sparse example \n')
SA = sparse(A) ;
[ x, inform ] = galahad_slblt( SA, b, control ) ;
disp( sprintf( '%s %13.6e %s %2.0f', ...
  ' - slblt: ||Ax-b|| =', norm(A*x - b), '- status =', inform.status ) )

fprintf('sophisticated calls \n')
[ control ] = galahad_slblt( 'initial' ) ;
[ inform ] = galahad_slblt( 'factor', A, control ) ;
[ x, inform ] = galahad_slblt( 'solve', b ) ;
disp( sprintf( '%s %13.6e %s %2.0f', ...
  ' - slblt: ||Ax-b|| =', norm(A*x - b), '- status =', inform.status ) )
[ inform ] = galahad_slblt( 'final' ) ;

fprintf('positive-definite example \n')
P = A' * A + eye(n) ;
[ control ] = galahad_slblt( 'initial' ) ;
control.posdef = true ;
[ x, inform ] = galahad_slblt( P, b, control ) ;
disp( sprintf( '%s %13.6e %s %2.0f', ...
  ' - slblt: ||Px-b|| =', norm(P*x - b), '- status =', inform.status ) )
