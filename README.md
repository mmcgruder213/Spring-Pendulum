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
  whole chain together through each stage.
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

Measured maximum relative energy drift (dt = 0.002): about **2×10⁻⁸**
for a single pendulum and **1×10⁻⁷** for a three-pendulum chain,
confirming both the Lagrangian equations and the RK4 integrator are
behaving correctly. (An earlier hand-derived chain coupling drifted
~23% over the same run; deriving the equations from the Lagrangian
fixed it, and the test now guards against regressions.)

## Tools

Python · Pygame · NumPy · Runge–Kutta integration
