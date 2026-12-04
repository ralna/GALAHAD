from galahad import cqp
import numpy as np
np.set_printoptions(precision=4,suppress=True,floatmode='fixed')
print("\n** python test: cqp")

# set parameters
n = 3
m = 2
infinity = float("inf")

#  describe objective function

f = 1.0
g = np.array([0.0,2.0,0.0])
H_type = 'coordinate'
H_ne = 4
H_row = np.array([0,1,2,2])
H_col = np.array([0,1,1,2])
H_ptr = None
H_val = np.array([1.0,2.0,1.0,3.0])

#  describe constraints

A_type = 'coordinate'
A_ne = 4
A_row = np.array([0,0,1,1])
A_col = np.array([0,1,1,2])
A_ptr = None
A_val = np.array([2.0,1.0,1.0,1.0])
c_l = np.array([1.0,2.0])
c_u = np.array([2.0,2.0])
x_l = np.array([-1.0,-infinity,-infinity])
x_u = np.array([1.0,infinity,2.0])

# allocate internal data and set default options
options = cqp.initialize()

# set some non-default options
options['print_level'] = 0
options['fdc_options']['symmetric_linear_solver'] = 'sytr'
options['sbls_options']['symmetric_linear_solver'] = 'sytr'
options['sbls_options']['definite_linear_solver'] = 'potr'
options['sbls_pounce_options']['symmetric_linear_solver'] = 'sytr'
options['sbls_pounce_options']['definite_linear_solver'] = 'potr'
#print("options:", options)

# load data (and optionally non-default options)
cqp.load(n, m, H_type, H_ne, H_row, H_col, H_ptr,
         A_type, A_ne, A_row, A_col, A_ptr, options)

#  provide starting values (not crucial)

x = np.array([0.0,0.0,0.0])
y = np.array([0.0,0.0])
z = np.array([0.0,0.0,0.0])

# find optimum of qp
print("\n 1st problem: solve qp")
x, c, y, z, x_stat, c_stat \
  = cqp.solve_qp(n, m, f, g, H_ne, H_val, A_ne, A_val,
                 c_l, c_u, x_l, x_u, x, y, z)
print(" x:",x)
print(" c:",c)
print(" y:",y)
print(" z:",z)
print(" x_stat:",x_stat)
print(" c_stat:",c_stat)

# get information
inform = cqp.information()
print(" f: %.4f" % inform['obj'])
obj_coordinate = inform['obj']

# deallocate internal data

cqp.terminate()

#  solve the same qp with H and A stored by columns (A_ptr has n+1 entries)

H_row_c = np.array([0,2,1,2])
H_ptr_c = np.array([0,1,3,4])
H_val_c = np.array([1.0,1.0,2.0,3.0])
A_row_c = np.array([0,1,0,1])
A_ptr_c = np.array([0,1,3,4])
A_val_c = np.array([2.0,1.0,1.0,1.0])
cqp.initialize()
cqp.load(n, m, 'Sparse_By_Columns', H_ne, H_row_c, None, H_ptr_c,
         'sparse_by_columns', A_ne, A_row_c, None, A_ptr_c, options)
x = np.array([0.0,0.0,0.0])
y = np.array([0.0,0.0])
z = np.array([0.0,0.0,0.0])
print("\n 1st problem stored by columns: solve qp")
x, c, y, z, x_stat, c_stat \
  = cqp.solve_qp(n, m, f, g, H_ne, H_val_c, A_ne, A_val_c,
                 c_l, c_u, x_l, x_u, x, y, z)
inform = cqp.information()
print(" f: %.4f" % inform['obj'])
if inform['status'] != 0 or \
   abs(inform['obj'] - obj_coordinate) > \
     np.finfo(float).eps ** 0.25 * max(1.0, abs(obj_coordinate)):
  raise SystemExit("cqp: column storage gives a different solution")
cqp.terminate()

#  describe shifted-least-distance qp

w = np.array([1.0,1.0,1.0])
x0 = np.array([1.0,1.0,1.0])
H_type = 'shifted_least_distance'

# allocate internal data
cqp.initialize()

# load data (and optionally non-default options)
cqp.load(n, m, H_type, H_ne, H_row, H_col, H_ptr,
         A_type, A_ne, A_row, A_col, A_ptr, options)

#  provide starting values (not crucial)

x = np.array([0.0,0.0,0.0])
y = np.array([0.0,0.0])
z = np.array([0.0,0.0,0.0])

# find optimum of sldqp
print("\n 2nd problem: solve sldqp")
x, c, y, z, x_stat, c_stat \
  = cqp.solve_sldqp(n, m, f, g, w, x0, A_ne, A_val,
                    c_l, c_u, x_l, x_u, x, y, z)
print(" x:",x)
print(" c:",c)
print(" y:",y)
print(" z:",z)
print(" x_stat:",x_stat)
print(" c_stat:",c_stat)

# get information
inform = cqp.information()
print(" f: %.4f" % inform['obj'])
print('** cqp exit status:', inform['status'])

# deallocate internal data

cqp.terminate()
