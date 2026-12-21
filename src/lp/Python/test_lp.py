from galahad import lp
import numpy as np
np.set_printoptions(precision=4,suppress=True,floatmode='fixed')
print("\n** python test: lp")

# solve the problem
#
#   minimize g^T x + f
#
# subject to c_l <= A x <= c_u and x_l <= x <= x_u, where
#
#       ( b 1 0 )
#   A = ( 0 a 1 ),  g = ( 1, 2, 0 ), f = 1,  c_l = ( 1, 2 ), c_u = ( 2, 2 ),
#
# x_l = ( -1, -infinity, -infinity ) and x_u = ( 1, infinity, 2 ), with each
# of the GALAHAD solvers that the Python interface provides options for, and
# every sparse and dense storage scheme. Each problem is loaded once and
# solved twice, the first time with a = 1 and b = 2, for which the optimal
# value is 3/2, and the second with a = 3 and b = 4, for which it is 5/4. A
# status of -26 (unknown solver) or -29 (unavailable option), from LP or the
# solver it calls, means that a required linear solver is missing, and the
# solve is skipped

# set parameters
n = 3
m = 2
infinity = float("inf")
tol = np.finfo(float).eps ** 0.25
f_star = [1.5, 1.25]

#  describe objective function

f = 1.0
g = np.array([1.0,2.0,0.0])

#  describe constraints, with the values of A for each solve

A_ne = 4
A_row = np.array([0,0,1,1])
A_col = np.array([0,1,1,2])
A_ptr = np.array([0,2,4])
A_val = [np.array([2.0,1.0,1.0,1.0]), np.array([4.0,1.0,3.0,1.0])]
A_row_c = np.array([0,1,0,1])
A_ptr_c = np.array([0,1,3,4])
A_val_c = [np.array([2.0,1.0,1.0,1.0]), np.array([4.0,3.0,1.0,1.0])]
A_dense = [np.array([2.0,1.0,0.0,0.0,1.0,1.0]),
           np.array([4.0,1.0,0.0,0.0,3.0,1.0])]
A_dense_c = [np.array([2.0,0.0,1.0,1.0,0.0,1.0]),
             np.array([4.0,0.0,1.0,3.0,0.0,1.0])]
c_l = np.array([1.0,2.0])
c_u = np.array([2.0,2.0])
x_l = np.array([-1.0,-infinity,-infinity])
x_u = np.array([1.0,infinity,2.0])

# storage schemes: name, A_type, A_ne, A_row, A_col, A_ptr, A_val

schemes = [
  ['coordinate', 'coordinate', A_ne, A_row, A_col, None, A_val],
  ['sparse by rows', 'sparse_by_rows', A_ne, None, A_col, A_ptr, A_val],
  ['sparse by columns', 'sparse_by_columns', A_ne, A_row_c, None, A_ptr_c,
   A_val_c],
  ['dense', 'dense', 6, None, None, None, A_dense],
  ['dense by columns', 'dense_by_columns', 6, None, None, None, A_dense_c]]

solvers = ['default', 'lpa', 'lpb', 'dlp']

def use_lapack(options):
  # use the LAPACK solver sytr for every symmetric and definite linear
  # system, rather than the defaults, which may not be available
  for key, value in options.items():
    if isinstance(value, dict):
      use_lapack(value)
    elif key in ('symmetric_linear_solver', 'definite_linear_solver'):
      options[key] = 'sytr'

def skipped(inform):
  # LP, or the solver it calls, could not find a linear solver
  return any(i['status'] in (-26, -29) for i in
             [inform] + [inform[s + '_inform'] for s in solvers[1:]])

failures = 0
for solver in solvers:
  for scheme in schemes:
    name, A_type, A_ne_s, A_row_s, A_col_s, A_ptr_s, A_val_s = scheme

    # allocate internal data and set default options for the chosen solver
    options = lp.initialize(solver)

    # set some non-default options
    use_lapack(options)
    options['print_level'] = 0
    #print("options:", options)

    # load data (and optionally non-default options)
    lp.load(n, m, A_type, A_ne_s, A_row_s, A_col_s, A_ptr_s, options)

    # solve the problem twice, with different values of A, reusing the
    # loaded structure
    objs = []
    skip = False
    for solve in range(2):

      #  provide starting values (not crucial)

      x = np.array([0.0,0.0,0.0])
      y = np.array([0.0,0.0])
      z = np.array([0.0,0.0,0.0])

      # find optimum of lp
      x, c, y, z, x_stat, c_stat \
        = lp.solve_lp(n, m, f, g, A_ne_s, A_val_s[solve],
                      c_l, c_u, x_l, x_u, x, y, z)

      # get information
      inform = lp.information()
      if inform['status'] != 0 and skipped(inform):
        skip = True
        break
      objs.append(inform['obj'])
      if inform['status'] != 0:
        print(" %s %s solve %d: status = %d FAILED" \
              % (solver, name, solve + 1, inform['status']))
        failures += 1

    # deallocate internal data

    lp.terminate()

    if skip:
      print(" %s %s: status %d skipped" % (solver, name, inform['status']))
      continue
    print(" %s %s: f = %.4f, %.4f" % (solver, name, objs[0], objs[1]))
    if solver == 'default' and name == 'coordinate':
      print(" x:",x)
      print(" c:",c)
      print(" y:",y)
      print(" z:",z)
      print(" x_stat:",x_stat)
      print(" c_stat:",c_stat)
    for solve, obj in enumerate(objs):
      if abs(obj - f_star[solve]) > tol * f_star[solve]:
        print(" %s %s solve %d: f = %.6f differs from %.6f FAILED" \
              % (solver, name, solve + 1, obj, f_star[solve]))
        failures += 1

# an unknown solver is rejected when the package is initialized

try:
  lp.initialize('unknown')
  print(" unknown solver: not rejected FAILED")
  failures += 1
except ValueError:
  print(" unknown solver: rejected")

print('** lp failures:', failures)
if failures > 0:
  raise SystemExit("lp: %d failures" % failures)
