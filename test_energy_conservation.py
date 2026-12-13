"""Energy-conservation test for the spring pendulum integrator.

With air resistance off (AIR_RES = 0) the system is conservative, so
total mechanical energy (kinetic + spring potential + gravitational
potential) should stay constant up to integration error. This checks
that the RK4 update in pendulum.Playground actually behaves that way
for the default single-pendulum configuration.

Run directly:  python test_energy_conservation.py
Or with pytest: pytest test_energy_conservation.py
"""

import math
import random

import pendulum


def total_energy(playground):
    """Total mechanical energy, unit mass per pendulum.

    Positions/velocities accumulate down the chain: each mass hangs
    from the previous one. Screen y grows downward, so gravitational
    potential is -GRAVITY * (depth below the top pivot).
    """
    vx = vy = depth = energy = 0.0
    for p in playground.pendulums:
        length, angle = p.config
        length_vel, angle_vel = p.velocity
        vx += length_vel * math.sin(angle) + length * angle_vel * math.cos(angle)
        vy += length_vel * math.cos(angle) - length * angle_vel * math.sin(angle)
        depth += length * math.cos(angle)
        energy += (
            0.5 * (vx**2 + vy**2)
            + 0.5 * pendulum.SPRING * (length - pendulum.SPRING_NAT_LEN) ** 2
            - pendulum.GRAVITY * depth
        )
    return energy


def run_simulation(count=1, dt=0.002, duration=20.0):
    """Simulate from a fixed, moderately stretched initial state.

    Returns (initial_energy, max_absolute_drift) over the run.
    """
    assert pendulum.AIR_RES == 0, "test assumes no air resistance"
    random.seed(42)
    pendulum.DT = dt
    playground = pendulum.Playground(count)
    for i, p in enumerate(playground.pendulums):
        p.config = [200.0, 0.8 - 0.5 * i]  # stretched, displaced from vertical
        p.velocity = [0.0, 0.0]
    initial = total_energy(playground)
    max_drift = 0.0
    for _ in range(int(duration / dt)):
        playground.update()
        max_drift = max(max_drift, abs(total_energy(playground) - initial))
    return initial, max_drift


def test_energy_is_conserved():
    initial, max_drift = run_simulation()
    relative_drift = max_drift / abs(initial)
    # Measured drift is ~2e-8 relative over 20 s at dt=0.002; the
    # tolerance leaves two orders of magnitude of headroom while still
    # catching a broken integrator (Euler would drift ~1e-2 or worse).
    assert relative_drift < 1e-6, f"relative energy drift {relative_drift:.3e}"


if __name__ == "__main__":
    initial, max_drift = run_simulation()
    print(f"initial energy:      {initial:,.1f}")
    print(f"max absolute drift:  {max_drift:.4f} over 20 s (dt=0.002)")
    print(f"max relative drift:  {max_drift / abs(initial):.3e}")
    test_energy_is_conserved()
    print("PASS: energy conserved to within 1e-6 relative")
