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
- Accelerations are derived from the spring force, gravity, and optional air
  resistance, including the coupling terms between neighbouring pendulums in
  a chain.
- The system is integrated with fourth-order Runge–Kutta.
- Spring colour encodes stretch (red when compressed, blue when extended),
  and the mass colour cycles smoothly over time.

## Running

    pip install pygame numpy
    python pendulum.py

The simulation opens fullscreen. Key parameters (gravity, spring constant,
natural length, pendulum count, time scale) are constants at the top of
`pendulum.py`.

`physics.ipynb` contains the supporting notebook work.

## Validation

With air resistance off the system is conservative, so total mechanical
energy (kinetic + spring + gravitational) should stay constant up to
integration error. `test_energy_conservation.py` checks this for the
default single-pendulum configuration over 20 simulated seconds:

    python test_energy_conservation.py

Measured result: maximum relative energy drift of about **2×10⁻⁸**
(dt = 0.002), confirming the RK4 integrator is behaving correctly.
Note the test covers the single-pendulum case; the coupled-chain
equations are not yet energy-conserving and are still being worked on.

## Tools

Python · Pygame · NumPy · Runge–Kutta integration
