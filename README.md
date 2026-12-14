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
  more than 0.01 radians. Ordinary motion takes a single step at the
  app's frame timestep; only brief fast whips subdivide.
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

Measured maximum relative energy drift (dt = 0.002): about **2×10⁻¹¹**
for a single pendulum and **2×10⁻¹⁰** for a three-pendulum chain,
confirming both the Lagrangian equations and the RK4 integrator are
behaving correctly. (An earlier hand-derived chain coupling drifted
~23% over the same run; deriving the equations from the Lagrangian
fixed it, and the test now guards against regressions.)

The app itself was also checked over **120 simulated seconds** using
its real timestepping — 25 RK4 steps per frame, with the step size set
from the previous frame's duration (`DT = frame_ms × 0.02 / 1000`, so
DT ≈ 3.3×10⁻⁴ at 60 fps; the simulation runs at half real-time).
With fixed frame-sized steps, a five-pendulum chain drifted
**2.2×10⁻⁶** relative — past a 1×10⁻⁶ budget — because a link
collapsing toward zero length whips around faster than one frame step
resolves (one random-start run reached length 0.23 with angular
velocity 27,000 rad/s). The adaptive step-splitting described above
was added for exactly this; with it, maximum relative drift over the
same 120 s is **1.6×10⁻¹¹** (N = 1), **1.4×10⁻¹⁰** (N = 3),
**4.8×10⁻¹⁰** (N = 5), and **1.1×10⁻⁸** for a random-start
three-pendulum chain — all comfortably within budget.

## Tools

Python · Pygame · NumPy · Runge–Kutta integration
