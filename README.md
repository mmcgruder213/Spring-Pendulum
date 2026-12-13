# Spring Pendulum Simulation

An interactive simulation of a spring pendulum — a mass on an elastic spring
that can both stretch and swing — written in Python with Pygame and NumPy.
The playground supports a chain of coupled pendulums, where each pendulum's
pivot hangs from the previous mass.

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

## Tools

Python · Pygame · NumPy · Runge–Kutta integration
