
import numpy as np
import time

# Start timing
start_time = time.perf_counter()

# Parameters
N = 1000000
epsilon = 0.01
h = 1.0 / N

x = np.linspace(0.0, 1.0, N + 1)
n = N - 1

# Finite difference coefficients
a = -epsilon / h**2 - 1.0 / (2*h)
d = 2.0 * epsilon / h**2 + 1.0
c = -epsilon / h**2 + 1.0 / (2*h)

# Construct the tridiagonal system
lower = np.full(n - 1, a)
diagonal = np.full(n, d)
upper = np.full(n - 1, c)

b = np.ones(n)

# Thomas algorithm: forward elimination
for i in range(1, n):
    factor = lower[i-1] / diagonal[i-1]
    diagonal[i] -= factor * upper[i-1]
    b[i] -= factor * b[i-1]

# Back substitution
u_interior = np.zeros(n)

u_interior[-1] = b[-1] / diagonal[-1]

for i in range(n-2, -1, -1):
    u_interior[i] = (
        b[i] - upper[i] * u_interior[i+1]
    ) / diagonal[i]

# Reconstruct global solution
u = np.zeros(N + 1)
u[1:-1] = u_interior

# Stop timing
execution_time = time.perf_counter() - start_time

# Save after timing
np.save("solution_sequential.npy", u)

print("Sequential computation completed.")
print("Grid points:", N + 1)
print("Maximum solution value:", np.max(u))
print("Sequential execution time:", execution_time)
