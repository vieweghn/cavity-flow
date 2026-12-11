import time

import numpy as np
from scipy.integrate import solve_ivp
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, size = comm.rank, comm.size

i_rf = np.linspace(.01, 5.01, 250)

beta = .314
i_dc = 0
Omega = 1

state0 = [0.0, 0.0]
tauf = 5000


def system(t, state, amplitude):
    phi, phi_dot = state

    phi_ddot = (-beta * phi_dot - np.sin(phi) + i_dc + amplitude * np.sin(Omega * t))

    return [phi_dot, phi_ddot]


# Same sampling times for every parameter; calculate them once.
drive_period = 2 * np.pi / Omega
bifurcation_times = drive_period * np.arange( # Generate times for each driving period.
    int(tauf / drive_period) + 1  # Number of driving periods.
)
bifurcation_times = bifurcation_times[ # Keep only the second half of each run.
    bifurcation_times >= tauf / 2  # Keep only the second half of each run.
]

local_results = []  # Store results for this rank.

comm.Barrier()  # Synchronize all ranks before starting the simulation.
start = time.perf_counter()  # Record the start time of the simulation.

for i in range(rank, len(i_rf), size):  # Each rank handles a subset of the drive amplitudes.
    amplitude = i_rf[i]  # Get the current drive amplitude for this iteration.

    # Solve the system for the current drive amplitude.
    solution = solve_ivp(
        system,
        (0, tauf),
        state0,
        args=(amplitude,),  # Pass this run's scalar drive amplitude.
        t_eval=bifurcation_times,
        rtol=1e-8,
        atol=1e-10,
    )

    if not solution.success:
        # Stop all ranks so others do not wait indefinitely at gather.
        print(
            f"Rank {rank}: integration failed at i_rf={amplitude}: "
            f"{solution.message}",
            flush=True,
        )
        comm.Abort(1)

    phi_samples = solution.y[0] % (2 * np.pi)  # Store the phase samples for this drive amplitude.
    local_results.append((i, phi_samples))  # Append the results for this drive amplitude.

results_by_rank = comm.gather(local_results, root=0)  # Gather results from all ranks to the root rank.

if rank == 0:  # Only the root rank performs the plotting and saving.
    import matplotlib.pyplot as plt

    results = [  # Flatten the gathered results into a single list.
        result
        for rank_results in results_by_rank
        for result in rank_results
    ]
    results.sort(key=lambda result: result[0])  # Sort the results by the drive amplitude index.

    # Each sampled phi gets its corresponding drive amplitude.  # Prepare the data for plotting.
    x = np.concatenate([
        np.full(len(phi_samples), i_rf[i])
        for i, phi_samples in results
    ])
    # Concatenate the phase samples for the y-axis.
    y = np.concatenate([ 
        phi_samples for i, phi_samples in results
    ])

    print(f"Ranks: {size}")
    print(f"Elapsed time: {time.perf_counter() - start:.2f} s")

    np.savez("bifurcation.npz", i_rf=x, phi=y)

    plt.scatter(x, y, s=1)
    plt.xlabel(r"$i_{\mathrm{rf}}$")
    plt.ylabel(r"$\phi \;(\mathrm{mod}\;2\pi)$")
    plt.tight_layout()
    plt.savefig("bifurcation.png", dpi=300)
    plt.show()