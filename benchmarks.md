# Benchmarks

**0 blow-ups in 1,320 random 5-mass, 60-second starts** — with energy drift
capped at 1×10⁻¹⁰ the whole way. That is the headline result for the current
integrator (Cartesian RK4 with deadband energy projection). It is an empirical
result, not a proof: 1,320 chaotic starts is strong evidence, and the margins
below push well past the shipped settings, but no finite sweep proves a
chaotic system can never blow up.

This page collects the benchmark results gathered while fixing the spring
pendulum's collapse blow-ups: what was tried, what each approach cost, and
why the winning fix was a change of coordinates rather than more tuning.
All numbers below are recorded results from those benchmark runs, labelled
empirical where they come from finite sweeps.

![Blow-up rate by integrator](assets/benchmark-blowups.svg)

## Recorded results

Random 5-mass starts, 60 s each, unless noted. A "blow-up" is a run whose
state diverged (non-finite or runaway energy) before the 60 s mark.

| Integrator | Blow-ups | Notes |
| --- | ---: | --- |
| Polar RK4, plain (phase 0.05) | 12/160 | The original collapse bug: links passing near zero length whip the angle around. |
| Polar RK4, fixed small timestep (0.01) | 6/160 | Smaller steps help, but do not fix it — and cost more everywhere. |
| Polar + feedforward preview | 5/160 | Forecasting closest approach and refining only there beats the fixed small step at lower cost, but still blows up. |
| Signed-length flip | 5/80 | Letting link length go negative through the pivot is mathematically clean, yet generic near-misses still whip. |
| Cartesian RK4 + deadband projection | **0/1,320** | 160 original seeds + 160 fresh + 1,000 more fresh (seeds 321–1320). Closest call: seed 826, a link collapsing to 0.0092 px — survived. |
| Cartesian Verlet + projection | 0/320 | Half the force evaluations, but ~10⁵× worse accuracy (tip RMS 3.5×10⁻³ px vs 3×10⁻⁸ px over 2 s). |
| Cartesian DP5(4), tol 1e-9, no projection | 0 blow-ups in its sweep | Worst drift 1.8×10⁻⁷ at +75% force evaluations — adaptive stepping alone does not hold the drift cap. |

![Cost per run and energy drift](assets/benchmark-cost-drift.svg)

\* Verlet + projection shares the 1×10⁻¹⁰ drift cap because the projection
enforces it; its weakness is accuracy, not drift (see table).

Cost, per 60 s run: Cartesian RK4 + projection uses ~720k force evaluations
at a fixed step, versus ~836k for the polar feedforward version — the fix is
cheaper than the workaround it replaced. In the app that is roughly
0.97 ms of physics per frame.

## Why coordinates beat tuning

In polar coordinates each link is described by a length ℓ and an angle θ.
When a link collapses toward zero length, the angular equation contains a
term proportional to ℓ̇·θ̇/ℓ — as ℓ → 0 the angular acceleration diverges,
even though nothing physical is diverging. The integrator is asked to resolve
an infinitely fast whip that exists only in the coordinates. Smaller steps,
feedforward refinement, and signed-length flips all fight that singularity
on its own terms, and the table above shows how far that gets: fewer
blow-ups, never zero.

In Cartesian coordinates each mass is just a position and a velocity, and the
spring force along a link is bounded: |a| ≤ g + 2k(|d| + L₀). A collapsing
link is a bounded force rotating quickly — there is no singularity to resolve,
so a fixed-step RK4 sails through configurations that killed the polar
version. The deadband energy projection (correct only when relative drift
exceeds 1×10⁻¹⁰, and never by more than 1% per step — partial correction
at the cap rather than skipping) then pins long-run drift at the
cap without ever tipping the trajectory onto a different branch; the largest
correction seen in the generic sweeps was |α − 1| ≈ 10⁻³. Exactly
collinear starts can need |α − 1| ≈ 0.024 in one step (a link crossing
zero length flips the spring-force direction); partial correction bounds
their drift at ~6.5×10⁻⁴ over 60–300 s instead of the 1×10⁻¹⁰ generic cap.

## Robustness margins

Beyond the headline sweep, the shipped integrator was pushed past its
operating point (all empirical):

| Stress | Result |
| --- | --- |
| 8× the app timestep | 0/80 blow-ups |
| 300 s runs (5× duration) | 0/40 blow-ups |
| Chain lengths N = 1–4, 120 s each | 0/40 blow-ups each |
| 1,000 fresh seeds (321–1320) | 0 blow-ups, drift at the 1×10⁻¹⁰ cap |
| Closest link collapse survived | 0.0092 px (seed 826); 0.0007 px in margin runs |
| Tip accuracy vs reference, 2 s, former blow-up seed | RMS 3×10⁻⁸ px |
| Long-run drift, 120 s at app timestep | N=1: 1.4×10⁻¹¹ · N=3: 8.4×10⁻¹¹ · N=5: 9.6×10⁻¹¹ |

## Takeaways

- **Fix the formulation before tuning the solver.** Every polar variant
  plateaued at a few percent blow-ups; removing the coordinate singularity
  removed the failure mode.
- **Projection is load-bearing for drift, not stability.** Without it,
  Cartesian RK4 still never blew up in these sweeps, but drift exceeded the
  1×10⁻¹⁰ cap in a noticeable share of runs. With it, drift is pinned and
  trajectories are unchanged to ~10⁻⁸ px.
- **Cheaper can be better.** The final integrator does fewer force
  evaluations than the feedforward workaround, with no adaptive machinery,
  no mass matrix, and no NumPy dependency in the core loop.
- **Empirical is not proven.** 0/1,320 plus the margins above is the
  evidence; if you find a start that breaks it, that seed belongs in the
  regression suite.

## Reproduce it

The physics lives in [`pendulum.py`](pendulum.py); the checks live in
[`test_energy_conservation.py`](test_energy_conservation.py).

```bash
pip install -r requirements.txt
python test_energy_conservation.py   # drift, collapse, and regression checks
python pendulum.py                   # the interactive app
```

The test suite covers 20 s drift at dt = 0.002 for N = 1/2/3/5, collapse and
former-blow-up starts, 120 s runs at the app timestep, and random 5-mass
starts — worst drift ~1×10⁻¹⁰ throughout. For the story of how the fix was
found, see the Physics section of the [README](README.md#physics).
