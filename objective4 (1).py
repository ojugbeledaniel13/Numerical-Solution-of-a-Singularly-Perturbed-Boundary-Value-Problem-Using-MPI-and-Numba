import numpy as np
import time
from numba import njit

# =====================================================
# 1. Problem parameters
# =====================================================

N = 1_000_000
epsilon = 0.01
h = 1.0 / N

n = N - 1

print("OBJECTIVE 4: SEQUENTIAL OPTIMIZATION")
print("------------------------------------")
print("Number of subintervals:", N)
print("Interior unknowns:", n)
print("Epsilon:", epsilon)

# =====================================================
# 2. Finite difference coefficients
# =====================================================

a = -epsilon / h**2 - 1.0 / (2*h)
d = 2.0 * epsilon / h**2 + 1.0
c = -epsilon / h**2 + 1.0 / (2*h)

lower = np.full(n-1, a)
diagonal = np.full(n, d)
upper = np.full(n-1, c)

rhs = np.ones(n)

# =====================================================
# 3. Thomas algorithm using NumPy
# =====================================================

def thomas_numpy(lower, diagonal, upper, rhs):

    diagonal = diagonal.copy()
    rhs = rhs.copy()

    n = len(diagonal)

    # Forward elimination
    for i in range(1, n):

        factor = lower[i-1] / diagonal[i-1]

        diagonal[i] -= factor * upper[i-1]
        rhs[i] -= factor * rhs[i-1]

    # Back substitution
    solution = np.empty(n)

    solution[-1] = rhs[-1] / diagonal[-1]

    for i in range(n-2, -1, -1):

        solution[i] = (
            rhs[i] - upper[i] * solution[i+1]
        ) / diagonal[i]

    return solution


# =====================================================
# 4. Optimized Thomas algorithm using Numba
# =====================================================

@njit
def thomas_numba(lower, diagonal, upper, rhs):

    diagonal = diagonal.copy()
    rhs = rhs.copy()

    n = len(diagonal)

    # Forward elimination
    for i in range(1, n):

        factor = lower[i-1] / diagonal[i-1]

        diagonal[i] -= factor * upper[i-1]
        rhs[i] -= factor * rhs[i-1]

    # Back substitution
    solution = np.empty(n)

    solution[-1] = rhs[-1] / diagonal[-1]

    for i in range(n-2, -1, -1):

        solution[i] = (
            rhs[i] - upper[i] * solution[i+1]
        ) / diagonal[i]

    return solution


# =====================================================
# 5. Warm-up Numba compilation
# =====================================================

print("\nCompiling Numba function...")

_ = thomas_numba(
    lower[:10],
    diagonal[:10],
    upper[:10],
    rhs[:10]
)

print("Numba compilation completed.")


# =====================================================
# 6. Benchmarking function
# =====================================================

def benchmark(function, repetitions=3):

    times = []

    for _ in range(repetitions):

        start = time.perf_counter()

        solution = function(
            lower, diagonal, upper, rhs
        )

        elapsed = time.perf_counter() - start

        times.append(elapsed)

    return solution, np.median(times)


# =====================================================
# 7. Benchmark NumPy Thomas
# =====================================================

print("\nRunning NumPy Thomas algorithm...")

u_numpy, time_numpy = benchmark(thomas_numpy)

print("NumPy Thomas time:", time_numpy)


# =====================================================
# 8. Benchmark Numba Thomas
# =====================================================

print("\nRunning Numba Thomas algorithm...")

u_numba, time_numba = benchmark(thomas_numba)

print("Numba Thomas time:", time_numba)


# =====================================================
# 9. Numerical validation
# =====================================================

max_error = np.max(np.abs(u_numpy - u_numba))

l2_error = np.sqrt(
    h * np.sum((u_numpy - u_numba)**2)
)

print("\nNUMERICAL VALIDATION")
print("--------------------")
print("Maximum absolute difference:", max_error)
print("Discrete L2 difference:", l2_error)


# =====================================================
# 10. Speedup calculation
# =====================================================

speedup = time_numpy / time_numba

print("\nPERFORMANCE COMPARISON")
print("----------------------")
print("NumPy Thomas time:", time_numpy)
print("Numba Thomas time:", time_numba)
print("Numba speedup:", speedup)


# =====================================================
# 11. Memory analysis
# =====================================================

dense_memory = 8 * n**2

dense_memory_TB = dense_memory / 1e12
dense_memory_TiB = dense_memory / (1024**4)

# Seven principal float64 arrays:
# lower, diagonal, upper, rhs,
# copied diagonal, copied rhs, solution

working_memory = (
    lower.nbytes
    + diagonal.nbytes
    + upper.nbytes
    + rhs.nbytes
    + diagonal.nbytes
    + rhs.nbytes
    + u_numpy.nbytes
)

print("\nMEMORY ANALYSIS")
print("----------------")
print("Dense matrix memory (TB):", dense_memory_TB)
print("Dense matrix memory (TiB):", dense_memory_TiB)
print("Principal Thomas array memory (MB):",
      working_memory / 1e6)


# =====================================================
# 12. Save numerical solutions
# =====================================================

np.save("solution_objective4_numpy.npy", u_numpy)
np.save("solution_objective4_numba.npy", u_numba)

print("\nBoth solutions saved successfully.")
print("Objective 4 completed.")
