
import numpy as np
from mpi4py import MPI

# =====================================================
# 1. Initialize MPI
# =====================================================

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# =====================================================
# 2. Local Thomas algorithm
# =====================================================

def thomas(lower, diagonal, upper, rhs):

    n = len(diagonal)

    diagonal = diagonal.copy()
    rhs = rhs.copy()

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
# 3. Start parallel computation
# =====================================================

comm.Barrier()
start_time = MPI.Wtime()

# Problem parameters
N = 1_000_000
epsilon = 0.01
h = 1.0 / N

n = N - 1

if size > n:
    raise ValueError("Too many MPI processes")

# Finite difference coefficients
a = -epsilon / h**2 - 1.0 / (2*h)
d = 2.0 * epsilon / h**2 + 1.0
c = -epsilon / h**2 + 1.0 / (2*h)

# =====================================================
# 4. Domain decomposition
# =====================================================

counts = np.full(size, n // size, dtype=int)
counts[:n % size] += 1

starts = np.zeros(size, dtype=int)
starts[1:] = np.cumsum(counts[:-1])

if np.min(counts) < 3:
    raise ValueError("Each MPI block needs at least 3 unknowns")

m = counts[rank]
start = starts[rank]

b = np.ones(m)

# =====================================================
# 5. Local Schur complement
# =====================================================

if m == 1:

    S = np.array([[d]])
    rhs_interface = np.array([b[0]])

    X = np.empty((0, 1))
    y = np.empty(0)

else:

    ni = m - 2

    if ni > 0:

        lower = np.full(ni-1, a)
        diagonal = np.full(ni, d)
        upper = np.full(ni-1, c)

        # Coupling matrix E
        E = np.zeros((ni, 2))
        E[0, 0] = a
        E[-1, 1] = c

        X = np.column_stack([
            thomas(lower, diagonal, upper, E[:, 0]),
            thomas(lower, diagonal, upper, E[:, 1])
        ])

        y = thomas(lower, diagonal, upper, b[1:-1])

        # Schur complement
        B = np.array([
            [c] + [0.0] * (ni-1),
            [0.0] * (ni-1) + [a]
        ])

        S = np.diag([d, d]) - B @ X

        rhs_interface = b[[0, -1]] - B @ y

    else:

        X = np.empty((0, 2))
        y = np.empty(0)

        S = np.diag([d, d])
        rhs_interface = b[[0, -1]]


# =====================================================
# 6. Point-to-point interface collection
# =====================================================

# Explicit point-to-point communication

if rank == 0:

    all_data = [(m, S, rhs_interface)]

    for p in range(1, size):

        buffer = np.empty(6, dtype=np.float64)

        comm.Recv(buffer, source=p, tag=10)

        Sp = buffer[:4].reshape(2, 2).copy()
        rhsp = buffer[4:].copy()

        all_data.append((counts[p], Sp, rhsp))

else:

    buffer = np.concatenate([
        S.ravel(), rhs_interface
    ])

    comm.Send(buffer, dest=0, tag=10)



# =====================================================
# 7. Solve global interface system
# =====================================================

if rank == 0:

    A_interface = np.zeros((2*size, 2*size))
    b_interface = np.zeros(2*size)

    for p, (mp, Sp, rhsp) in enumerate(all_data):

        j = 2*p

        A_interface[j:j+2, j:j+2] += Sp
        b_interface[j:j+2] = rhsp

        if p > 0:
            A_interface[j, j-1] += a

        if p < size-1:
            A_interface[j+1, j+2] += c

    z = np.linalg.solve(A_interface, b_interface)

else:
    z = None


# =====================================================
# 8. Point-to-point interface distribution
# =====================================================

if rank == 0:

    for p in range(1, size):

        comm.Send(z, dest=p, tag=20)

else:

    z = np.empty(2*size, dtype=np.float64)

    comm.Recv(z, source=0, tag=20)


z_local = z[2*rank:2*rank+2]


# =====================================================
# 9. Reconstruct local solution
# =====================================================

if m == 1:

    u_local = z_local[:1]

else:

    u_local = np.empty(m)

    u_local[0] = z_local[0]
    u_local[-1] = z_local[1]

    if m > 2:
        u_local[1:-1] = y - X @ z_local


# =====================================================
# 10. Point-to-point solution collection
# =====================================================

if rank == 0:

    results = [(start, u_local)]

    for p in range(1, size):

        values = np.empty(counts[p], dtype=np.float64)

        comm.Recv(values, source=p, tag=30)

        results.append((starts[p], values))

else:

    comm.Send(u_local, dest=0, tag=30)



# =====================================================
# 11. Measure execution time
# =====================================================
# =====================================================
# 11. Reconstruct global solution
# =====================================================

if rank == 0:
    u_global = np.zeros(N+1)

    for s, values in results:
        u_global[s+1:s+1+len(values)] = values

# =====================================================
# 12. Measure execution time
# =====================================================

comm.Barrier()

local_time = MPI.Wtime() - start_time

parallel_time = comm.reduce(
    local_time,
    op=MPI.MAX,
    root=0
)

# =====================================================
# 13. Save and display results
# =====================================================

if rank == 0:
    np.save("solution_parallel_p2p.npy", u_global)

    print("\nParallel computation completed.")
    print("--------------------------------")
    print("MPI processes:", size)
    print("Grid points:", N+1)
    print("Interior unknowns:", n)
    print("Epsilon:", epsilon)
    print("Maximum solution value:", np.max(u_global))
    print("Minimum solution value:", np.min(u_global))
    print("Parallel execution time:", parallel_time)
    print("Solution saved successfully.")
