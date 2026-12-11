import time

import numpy as np
from scipy.integrate import solve_ivp
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, size = comm.rank, comm.size

i_rf = 2.4
beta = 0.314
i_dc = 0
Omega = 1

# Sample 100 distinct initial phases with zero initial velocity.
phi0 = np.linspace(0, 2 * np.pi, 100, endpoint=False)
tauf = 5000


def system(t, state, amplitude):
    phi, phi_dot = state

    phi_ddot = (
        -beta * phi_dot
        - np.sin(phi)
        + i_dc
        + amplitude * np.sin(Omega * t)
    )

    return [phi_dot, phi_ddot]


# Sample once per drive period, retaining the second half of the run.
drive_period = 2 * np.pi / Omega
bifurcation_times = drive_period * np.arange(
    int(tauf / drive_period) + 1
)
bifurcation_times = bifurcation_times[
    bifurcation_times >= tauf / 2
]

local_results = []

comm.Barrier()
start = time.perf_counter()

# Distribute all initial phases across the MPI ranks.
for i in range(rank, len(phi0), size):
    state0 = [phi0[i], 0.0]

    solution = solve_ivp(
        system,
        (0, tauf),
        state0,
        args=(i_rf,),
        t_eval=bifurcation_times,
        rtol=1e-8,
        atol=1e-10,
    )

    if not solution.success:
        print(
            f"Rank {rank}: integration failed at phi0={phi0[i]}: "
            f"{solution.message}",
            flush=True,
        )
        comm.Abort(1)

    phi_samples = solution.y[0] % (2 * np.pi)
    local_results.append((i, phi_samples))

results_by_rank = comm.gather(local_results, root=0)

if rank == 0:
    elapsed = time.perf_counter() - start

    import matplotlib.pyplot as plt

    results = [
        result
        for rank_results in results_by_rank
        for result in rank_results
    ]
    results.sort(key=lambda result: result[0])

    # Verify every initial phase returned exactly one result.
    assert [i for i, _ in results] == list(range(len(phi0))), (
        "Missing or duplicated initial-condition results."
    )

    # Associate each sampled phase with its initial phase.
    x = np.concatenate([
        np.full(len(phi_samples), phi0[i])
        for i, phi_samples in results
    ])
    y = np.concatenate([
        phi_samples for i, phi_samples in results
    ])

    print(f"Completed {len(results)} / {len(phi0)} initial conditions")
    print(f"Ranks: {size}")
    print(f"Elapsed time: {elapsed:.2f} s")

    np.savez(
        "bifurcation_init.npz",
        phi0=x,
        phi=y,
        i_rf=i_rf,
        beta=beta,
        i_dc=i_dc,
        Omega=Omega,
        sample_times=bifurcation_times,
    )

    plt.scatter(x, y, s=1)
    plt.xlabel(r"$\phi_0$")
    plt.ylabel(r"$\phi \;(\mathrm{mod}\;2\pi)$")
    plt.tight_layout()
    plt.savefig("bifurcation_init.png", dpi=300)
    plt.show()