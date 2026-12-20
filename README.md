# Spring Pendulum Simulation

An interactive simulation of a spring pendulum — a mass on an elastic spring
that can both stretch and swing — written in Python with Pygame and NumPy.
The playground supports a chain of coupled pendulums, where each pendulum's
pivot hangs from the previous mass.

![Demo: a chain of three coupled spring pendulums](assets/demo.svg)

The demo above is a SMIL-animated SVG generated from the simulation
itself; regenerate it with `python tools/make_demo_svg.py`.

## Physics

- State per pendulum is length and angle, with their velocities.
- Equations of motion are derived from the Lagrangian for a chain of unit
  masses in series and solved in mass-matrix form, `M(q) q_ddot = rhs`,
  each step — so the coupling between links (including Coriolis and
  centripetal terms) is exact, and optional quadratic air resistance is
  applied per link.
- The system is integrated with fourth-order Runge–Kutta, advancing the
  whole chain together through each stage. Steps split adaptively
  (halving, recursively) whenever one step would advance the fastest
  motion — spring oscillation, link rotation, or radial motion,
  including a forecast for a link collapsing toward zero length — by
  more than 0.05 radians. Ordinary motion takes a single step at the
  app's frame timestep; only brief fast whips subdivide. A
  feedforward collapse preview tightens that limit ahead of a whip:
  each substep forecasts every link's closest approach (linear
  shrink over 0.02 s, or the straight-line impact parameter
  |ℓ²θ̇| / |v_rel| for an approaching link) and scales the limit
  down toward 0.01 radians when a collapse to ℓ ≲ 10 is forecast,
  with splitting allowed 14 levels deep. Feedback on energy error
  was tried instead and made blow-ups worse — by the time drift is
  measurable the whip is already unresolved — so the preview acts
  before the burst. On top of
  that, a deadband energy projection trims drift: after each substep,
  if relative total-energy drift exceeds 1×10⁻¹⁰, all generalized
  velocities are rescaled by √( (E₀ − V) / T ) to restore the initial
  energy exactly (skipped if the rescale would exceed 1%, or when air
  resistance is on). Projecting on every step was tried first and
  blew up on a random-start collapse case the plain integrator
  survives — constant tiny perturbations during a chaotic whip can
  pick a worse branch — so the correction only fires once drift is
  measurable. That cap is also what let the splitting limit relax
  from 0.01 to 0.05 radians.
- Springs are drawn as coils whose colour encodes stretch (red when
  compressed, blue when extended), masses use a fixed palette, and the
  last mass leaves a fading trail — the same look as the SVG demo above.
  The view auto-scales so the whole chain stays on screen, and a small
  HUD shows the energy breakdown and drift.

## Running

    pip install pygame numpy
    python pendulum.py

The simulation opens fullscreen with a chain of three pendulums.
Controls: `1`–`5` set the chain length, `R` resets with new random
initial conditions, clicking toggles the trail, and `Esc` quits.
Key parameters (gravity, spring constant, natural length, pendulum
count, time scale) are constants at the top of `pendulum.py`.

`physics.ipynb` contains the supporting notebook work.

## Validation

With air resistance off the system is conservative, so total mechanical
energy (kinetic + spring + gravitational) should stay constant up to
integration error. `test_energy_conservation.py` checks this over 20
simulated seconds for a single pendulum and for chains of 2, 3, and 5:

    python test_energy_conservation.py

Measured maximum relative energy drift (dt = 0.002) caps at about
**1×10⁻¹⁰** — the projection deadband — for a single pendulum and
for chains alike, confirming both the Lagrangian equations and the
RK4 integrator are behaving correctly. (An earlier hand-derived
chain coupling drifted ~23% over the same run; deriving the
equations from the Lagrangian fixed it, and the test now guards
against regressions. The test also includes the random-start
collapse case that every-step projection blew up on; the deadband
version survives it with drift capped at the deadband.)

The app itself was also checked over **120 simulated seconds** using
its real timestepping — 25 RK4 steps per frame, with the step size set
from the previous frame's duration (`DT = frame_ms × 0.02 / 1000`, so
DT ≈ 3.3×10⁻⁴ at 60 fps; the simulation runs at half real-time).
With fixed frame-sized steps, a five-pendulum chain drifted
**2.2×10⁻⁶** relative — past a 1×10⁻⁶ budget — because a link
collapsing toward zero length whips around faster than one frame step
resolves (one random-start run reached length 0.23 with angular
velocity 27,000 rad/s). The adaptive step-splitting described above
was added for exactly this; with splitting alone (0.01 radian limit),
maximum relative drift over the same 120 s was **1.6×10⁻¹¹**
(N = 1), **1.4×10⁻¹⁰** (N = 3), **4.8×10⁻¹⁰** (N = 5), and
**1.1×10⁻⁸** for a random-start three-pendulum chain. With deadband
projection added and the splitting limit relaxed to 0.05 radians,
the same 120 s check measures **1.6×10⁻¹¹** (N = 1, drift never
reaches the deadband) and **1.0×10⁻¹⁰** for N = 3 and N = 5 — drift
capped at the deadband by construction, in exchange for fewer
substeps when the motion gets violent. In collapse-heavy benchmark
runs (identical math, derivative evaluations counted), the relaxed
limit with projection used roughly **25–35% fewer derivative
evaluations** than splitting alone at 0.01 radians, while holding
drift at ~1×10⁻¹⁰ on random starts where splitting alone
occasionally drifted to ~1×10⁻⁸. Rare random N = 5 starts still
blew up entirely at the 0.05 limit, though — 12 of 160 starts over
60 simulated seconds in a benchmark harness with identical math.
Adding the feedforward collapse preview and deeper splitting
(depth 14, forecast floor 0.005) roughly halved that to **5 of
160**, at ~18–20% more derivative evaluations on collapse-heavy
runs and ~0 extra cost on the 120 s checks above (drift still
capped at 1.0×10⁻¹⁰ for N = 3 and N = 5). That beat a fixed
0.01 radian limit on both blow-up count (6 of 160) and cost
(~40% more evaluations). It does not eliminate blow-ups: chaotic
branch sensitivity means individual starts can still fail, and the
test suite includes one previously blowing-up start that now
survives with drift capped at the deadband. Note projection caps energy drift;
it does not improve trajectory (phase) accuracy, which the adaptive
splitting is still responsible for — projection cannot rescue a step
that fails to resolve a whip, which is why both mechanisms stay.

## Tools

Python · Pygame · NumPy · Runge–Kutta integration
