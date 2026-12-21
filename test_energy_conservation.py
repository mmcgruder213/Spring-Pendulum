"""Energy-conservation test for the spring pendulum integrator.

With air resistance off (AIR_RES = 0) the system is conservative, so
total mechanical energy (kinetic + spring potential + gravitational
potential) should stay constant up to integration error. This checks
that the Cartesian equations of motion and the RK4 update in
pendulum.Playground actually behave that way, for a single pendulum
and for coupled chains. (The original hand-derived chain coupling
drifted ~23% over 20 s for three pendulums; the Lagrangian polar
formulation fixed that but blew up on rare random starts when a
link collapsed toward zero length -- a coordinate singularity.
Cartesian coordinates have bounded accelerations, so fixed-step
RK4 plus deadband energy projection conserves energy to ~1e-10
relative with no observed blow-ups. See README "Validation".)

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


# Random N=5 start that blew up under the polar integrator's plain
# 0.05 phase limit (drift 3.4 within 15 s in the benchmark harness).
# Feedforward preview + deep splits saved this seed but still blew
# up on 5/160 random starts; Cartesian coordinates blew up on
# 0/1320. Configs are that seed's draw from the app random-start
# distribution.
FORMER_BLOWUP_CONFIGS = [
    (403.7364230360382, -1.3082684383281247),
    (39.21438174934707, 0.8317264057838338),
    (435.5826137016029, 0.9632520932039474),
    (55.943215059249425, -2.5999492275506677),
    (123.34842270379059, -2.9495502601462285),
]


def test_former_blowup_start_survives_with_capped_drift():
    assert pendulum.AIR_RES == 0, "test assumes no air resistance"
    pendulum.DT = 0.000333333333333  # benchmark harness timestep
    playground = pendulum.Playground(len(FORMER_BLOWUP_CONFIGS))
    for p, (length, angle) in zip(playground.pendulums,
                                  FORMER_BLOWUP_CONFIGS):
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
        f"former blow-up start: relative energy drift "
        f"{max_relative_drift:.3e}")
    return max_relative_drift


def test_120s_drift_capped_at_app_timestep():
    """120 s at the app timestep, fixed stretched ICs, N=1/3/5.

    Drift must stay capped near the 1e-10 projection deadband
    (tolerance 1e-9 for platform float differences). Sampled
    every 100 steps; projection acts every step regardless.
    """
    assert pendulum.AIR_RES == 0, "test assumes no air resistance"
    results = {}
    for count in (1, 3, 5):
        pendulum.DT = 1 / 3000
        playground = pendulum.Playground(count)
        for i, p in enumerate(playground.pendulums):
            p.config = [200.0, 0.8 - 0.5 * i]
            p.velocity = [0.0, 0.0]
        initial = total_energy(playground)
        max_relative_drift = 0.0
        for step in range(120 * 3000):
            playground.update()
            if step % 100 == 0:
                assert all(math.isfinite(v)
                           for v in playground._state), \
                    f"count={count}: state diverged"
                max_relative_drift = max(
                    max_relative_drift,
                    abs(playground.total_energy[0] - initial)
                    / abs(initial))
        assert max_relative_drift < 1e-9, (
            f"count={count}: 120 s relative drift "
            f"{max_relative_drift:.3e}")
        results[count] = max_relative_drift
    return results


def test_random_n5_starts_survive():
    """Random-start regression subset (app distribution).

    The full 0/1320 blow-up result is from the benchmark harness
    with identical math (see README); this keeps a feasible
    subset in the Python suite: 8 seeds x 20 s at app timestep,
    drift capped, state finite and bounded.
    """
    assert pendulum.AIR_RES == 0, "test assumes no air resistance"
    worst = 0.0
    for seed in (17, 80, 130, 151, 160, 201, 260, 320):
        rng = random.Random(seed)
        pendulum.DT = 1 / 3000
        playground = pendulum.Playground(5)
        for p in playground.pendulums:
            p.config = [15.0 + 435.0 * rng.random(),
                        -math.pi + 2 * math.pi * rng.random()]
            p.velocity = [0.0, 0.0]
        initial = total_energy(playground)
        max_relative_drift = 0.0
        for step in range(20 * 3000):
            playground.update()
            if step % 100 == 0:
                assert all(math.isfinite(v) and abs(v) < 1e6
                           for v in playground._state), \
                    f"seed={seed}: state diverged"
                max_relative_drift = max(
                    max_relative_drift,
                    abs(playground.total_energy[0] - initial)
                    / abs(initial))
        assert max_relative_drift < 1e-9, (
            f"seed={seed}: relative drift {max_relative_drift:.3e}")
        worst = max(worst, max_relative_drift)
    return worst


def test_collinear_starts_partial_correction():
    """Exactly collinear starts: projection partial-corrects.

    A perfectly vertical chain drives a link through exactly
    zero length, flipping the spring-force direction inside one
    step; the full correction can need |alpha - 1| ~ 0.024,
    above the 1% cap. Projection now clamps alpha to the cap
    (partial correction) instead of skipping, so drift stays
    bounded and small: measured max relative drift 6.5e-4
    (N=2, 60 s; was 1.1e-3 when corrections were skipped, and
    3.0e-3 over 300 s vs 6.5e-4 now) and 2.7e-6 (N=1, 60 s;
    was 9.9e-4). Generic starts never reach the cap and keep
    the 1e-10 deadband cap (see random-start test).
    """
    assert pendulum.AIR_RES == 0, "test assumes no air resistance"
    results = {}
    for name, configs in (
            ("N=2 down", [(375.0, 0.0), (375.0, 0.0)]),
            ("N=1 up", [(225.0, math.pi)])):
        pendulum.DT = 1 / 3000
        playground = pendulum.Playground(len(configs))
        for p, (length, angle) in zip(playground.pendulums, configs):
            p.config = [length, angle]
            p.velocity = [0.0, 0.0]
        initial = total_energy(playground)
        max_relative_drift = 0.0
        for _ in range(60 * 3000):  # 60 simulated seconds
            playground.update()
            assert all(math.isfinite(v) for v in playground._state), \
                f"{name}: state diverged"
            max_relative_drift = max(
                max_relative_drift,
                abs(playground.total_energy[0] - initial)
                / abs(initial))
        assert max_relative_drift < 1e-3, (
            f"{name} collinear: relative drift "
            f"{max_relative_drift:.3e}")
        results[name] = max_relative_drift
    return results


def test_pendulum_visibility_toggle_and_pause_override():
    """P toggle hides the system; pause always shows it."""
    original = pendulum.show_pendulum
    try:
        pendulum.show_pendulum = True
        assert pendulum.pendulum_visible(paused=False)
        assert pendulum.pendulum_visible(paused=True)
        pendulum.show_pendulum = False
        assert not pendulum.pendulum_visible(paused=False)
        # Pausing overrides the toggle so the system can be
        # inspected/adjusted; resuming re-hides it.
        assert pendulum.pendulum_visible(paused=True)
    finally:
        pendulum.show_pendulum = original


def test_debug_overlay_toggle_defaults_on():
    """D toggle hides the HUD; it defaults on (drift proof first)."""
    original = pendulum.show_debug
    try:
        pendulum.show_debug = True
        assert pendulum.debug_visible()
        pendulum.show_debug = False
        assert not pendulum.debug_visible()
    finally:
        pendulum.show_debug = original


def test_pause_hides_trails_and_palettes_cycle():
    """Pause hides trails; C cycles six distinct-colour palettes."""
    assert pendulum.trails_visible(paused=False)
    assert not pendulum.trails_visible(paused=True)
    original = pendulum.palette_index
    try:
        pendulum.palette_index = 0
        assert pendulum.PALETTES[0][0] == "Neon"
        names = [pendulum.cycle_palette()
                 for _ in range(len(pendulum.PALETTES))]
        assert names[-1] == "Neon"  # full cycle wraps to default
        assert len(set(names)) == len(pendulum.PALETTES)
        for _, colors in pendulum.PALETTES:
            assert len(colors) == 5
            assert len(set(colors)) == 5  # 5-chain never repeats
        # Spring colour stops: violet at natural length.
        probe = pendulum.Pendulum()
        probe.config[0] = pendulum.SPRING_NAT_LEN
        assert tuple(probe.get_spring_color()) == (139, 61, 255)
    finally:
        pendulum.palette_index = original


def test_per_mass_trail_toggles():
    """Shift+1-5 toggles one trail; T toggles all (web parity)."""
    original = list(pendulum.show_trails)
    try:
        for i in range(5):
            pendulum.show_trails[i] = True
        assert pendulum.toggle_trail(2) is False
        assert pendulum.show_trails == [True, True, False, True, True]
        # T turns all on unless all were already on.
        assert pendulum.toggle_all_trails() is True
        assert all(pendulum.show_trails)
        assert pendulum.toggle_all_trails() is False
        assert not any(pendulum.show_trails)
        # Each mass records its own trail points.
        playground = pendulum.Playground(3)
        playground.update_trail()
        assert [len(t) for t in playground.trails] == [1, 1, 1]
        playground.clear_trails()
        assert [len(t) for t in playground.trails] == [0, 0, 0]
    finally:
        pendulum.show_trails[:] = original


if __name__ == "__main__":
    for count in (1, 2, 3, 5):
        initial, max_drift, relative_drift = check_energy_is_conserved(count)
        print(f"count={count}: initial energy {initial:,.1f}, "
              f"max drift {max_drift:.4f} over 20 s (dt=0.002), "
              f"relative {relative_drift:.3e}")
    collapse_drift = test_collapse_start_survives_with_capped_drift()
    print(f"collapse start: max relative drift {collapse_drift:.3e} "
          f"over 20 s (dt=1/3000), state stayed finite")
    ff_drift = test_former_blowup_start_survives_with_capped_drift()
    print(f"former blow-up start: max relative drift {ff_drift:.3e} "
          f"over 20 s, state stayed finite")
    drift_120 = test_120s_drift_capped_at_app_timestep()
    for count, drift in drift_120.items():
        print(f"120 s app timestep count={count}: max relative "
              f"drift {drift:.3e}")
    worst_random = test_random_n5_starts_survive()
    print(f"random N=5 starts (8 seeds x 20 s): worst relative "
          f"drift {worst_random:.3e}, all finite")
    collinear = test_collinear_starts_partial_correction()
    for name, drift in collinear.items():
        print(f"collinear {name}: max relative drift {drift:.3e} "
              f"over 60 s (partial correction at the cap)")
    test_pendulum_visibility_toggle_and_pause_override()
    print("pendulum visibility: P toggle + pause override OK")
    test_per_mass_trail_toggles()
    print("per-mass trails: Shift+1-5 / T toggles OK")
    test_debug_overlay_toggle_defaults_on()
    test_pause_hides_trails_and_palettes_cycle()
    print("pause hides trails + six palettes (C) OK")
    print("PASS: energy conserved to within 1e-6 relative "
          "for single pendulum and chains")
