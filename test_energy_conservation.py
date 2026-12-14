"""Energy-conservation test for the spring pendulum integrator.

With air resistance off (AIR_RES = 0) the system is conservative, so
total mechanical energy (kinetic + spring potential + gravitational
potential) should stay constant up to integration error. This checks
that the Lagrangian equations of motion and the RK4 update in
pendulum.Playground actually behave that way, for a single pendulum
and for coupled chains. (The original hand-derived chain coupling
drifted ~23% over 20 s for three pendulums; the mass-matrix
formulation plus adaptive step-splitting conserves energy to
~1e-10 relative. See README "Validation" for the 120 s check at the
app's own frame timestep.)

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


def check_energy_is_conserved(count):
    initial, max_drift = run_simulation(count=count)
    relative_drift = max_drift / abs(initial)
    # Measured drift is ~2e-11 relative for one pendulum and ~3e-10
    # for chains over 20 s at dt=0.002 (update() splits steps
    # adaptively, so the effective substep is smaller); the
    # tolerance leaves orders of magnitude of headroom while still
    # catching broken
    # equations or integrators (the old chain coupling drifted
    # ~2e-1, and Euler integration would drift ~1e-2 or worse).
    assert relative_drift < 1e-6, (
        f"count={count}: relative energy drift {relative_drift:.3e}")
    return initial, max_drift, relative_drift


def test_single_pendulum_energy_is_conserved():
    check_energy_is_conserved(1)


def test_chain_energy_is_conserved():
    for count in (2, 3, 5):
        check_energy_is_conserved(count)


if __name__ == "__main__":
    for count in (1, 2, 3, 5):
        initial, max_drift, relative_drift = check_energy_is_conserved(count)
        print(f"count={count}: initial energy {initial:,.1f}, "
              f"max drift {max_drift:.4f} over 20 s (dt=0.002), "
              f"relative {relative_drift:.3e}")
    print("PASS: energy conserved to within 1e-6 relative "
          "for single pendulum and chains")
