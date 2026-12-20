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
    # Measured drift caps at ~1e-10 relative (the deadband energy
    # projection threshold in pendulum.py) over 20 s at dt=0.002;
    # the tolerance leaves orders of magnitude of headroom while
    # still catching broken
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


# Random-start collapse case that motivated deadbanded (rather than
# every-step) energy projection: with projection applied on every
# substep, this start diverged to length ~-1e108 within 20 s at the
# app timestep, while the plain adaptive integrator survived. The
# deadband version must survive it too, with drift capped near the
# 1e-10 deadband. Lengths/angles are one draw from the app's random
# start distribution (length 15-450, angle uniform, at rest).
COLLAPSE_CONFIGS = [
    (91.61584154830447, -2.6984707750379595),
    (323.1667189606596, 2.481092718772448),
    (290.0288075780605, 0.19380376852549608),
]


def test_collapse_start_survives_with_capped_drift():
    assert pendulum.AIR_RES == 0, "test assumes no air resistance"
    pendulum.DT = 1 / 3000  # app timestep at 60 fps
    playground = pendulum.Playground(len(COLLAPSE_CONFIGS))
    for p, (length, angle) in zip(playground.pendulums,
                                  COLLAPSE_CONFIGS):
        p.config = [length, angle]
        p.velocity = [0.0, 0.0]
    initial = total_energy(playground)
    max_relative_drift = 0.0
    for _ in range(20 * 3000):  # 20 simulated seconds
        playground.update()
        for p in playground.pendulums:
            assert math.isfinite(p.config[0]), "length diverged"
            assert math.isfinite(p.config[1]), "angle diverged"
        max_relative_drift = max(
            max_relative_drift,
            abs(total_energy(playground) - initial) / abs(initial))
    # Measured drift caps at the 1e-10 projection deadband; the
    # tolerance leaves headroom for platform float differences
    # while still catching a return of the blow-up or uncapped
    # drift (the pre-projection integrator drifted ~1e-8 here).
    assert max_relative_drift < 1e-9, (
        f"collapse start: relative energy drift "
        f"{max_relative_drift:.3e}")
    return max_relative_drift


# Feedforward collapse preview: the phase-limit scale must stay 1
# in ordinary motion and tighten to the 0.2 floor (0.05 -> 0.01 rad)
# when a link is forecast to collapse, via either the linear-shrink
# forecast or the impact parameter.
def test_feedforward_scale_tightens_before_collapse():
    import numpy as np
    scale = pendulum.Playground._feedforward_scale
    # Long link, no approach: no tightening.
    assert scale(np.array([[200.0, 0.0, 0.0, 0.0]])) == 1.0
    # Shrinking fast: forecast 100 - 5000*0.02 = 0 -> floor.
    assert scale(np.array([[100.0, 0.0, -5000.0, 0.0]])) == \
        pendulum.FEEDFORWARD_MIN_SCALE
    # Approaching with small impact parameter b = l^2*av/|v_rel|
    # = 100^2*0.1/1000 = 1 -> floor, even though linear shrink
    # alone forecasts 100 - 1000*0.02 = 80 (scale 1).
    assert scale(np.array([[100.0, 0.0, -1000.0, 0.1]])) == \
        pendulum.FEEDFORWARD_MIN_SCALE
    # Already-short link tightens even while receding: the whip
    # risk is present until it has actually lengthened.
    assert scale(np.array([[5.0, 0.0, 1000.0, 0.0]])) == \
        pendulum.FEEDFORWARD_MIN_SCALE


# Random N=5 start that blew up under the plain 0.05 phase limit
# (drift 3.4 within 15 s in the benchmark harness) and survives
# with feedforward preview + deep splits, drift capped at the
# projection deadband. One of five such starts in seeds 1-80;
# feedforward+deep roughly halved blow-ups over 160 seeds
# (12 -> 5) but did not eliminate them -- see README. Configs are
# that seed's draw from the app random-start distribution.
FEEDFORWARD_CONFIGS = [
    (403.7364230360382, -1.3082684383281247),
    (39.21438174934707, 0.8317264057838338),
    (435.5826137016029, 0.9632520932039474),
    (55.943215059249425, -2.5999492275506677),
    (123.34842270379059, -2.9495502601462285),
]


def test_feedforward_start_survives_with_capped_drift():
    assert pendulum.AIR_RES == 0, "test assumes no air resistance"
    pendulum.DT = 0.000333333333333  # benchmark harness timestep
    playground = pendulum.Playground(len(FEEDFORWARD_CONFIGS))
    for p, (length, angle) in zip(playground.pendulums,
                                  FEEDFORWARD_CONFIGS):
        p.config = [length, angle]
        p.velocity = [0.0, 0.0]
    initial = total_energy(playground)
    max_relative_drift = 0.0
    for _ in range(int(20 / pendulum.DT)):  # 20 simulated seconds
        playground.update()
        for p in playground.pendulums:
            assert math.isfinite(p.config[0]), "length diverged"
            assert math.isfinite(p.config[1]), "angle diverged"
        max_relative_drift = max(
            max_relative_drift,
            abs(total_energy(playground) - initial) / abs(initial))
    assert max_relative_drift < 1e-9, (
        f"feedforward start: relative energy drift "
        f"{max_relative_drift:.3e}")
    return max_relative_drift


if __name__ == "__main__":
    for count in (1, 2, 3, 5):
        initial, max_drift, relative_drift = check_energy_is_conserved(count)
        print(f"count={count}: initial energy {initial:,.1f}, "
              f"max drift {max_drift:.4f} over 20 s (dt=0.002), "
              f"relative {relative_drift:.3e}")
    collapse_drift = test_collapse_start_survives_with_capped_drift()
    print(f"collapse start: max relative drift {collapse_drift:.3e} "
          f"over 20 s (dt=1/3000), state stayed finite")
    test_feedforward_scale_tightens_before_collapse()
    print("feedforward scale: tightens to floor before collapse, "
          "1.0 in ordinary motion")
    ff_drift = test_feedforward_start_survives_with_capped_drift()
    print(f"feedforward start: max relative drift {ff_drift:.3e} "
          f"over 20 s, state stayed finite")
    print("PASS: energy conserved to within 1e-6 relative "
          "for single pendulum and chains")
