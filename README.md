# Spring Pendulum

**▶ [Try it live in your browser](https://muse.ai/s/spring-pendulum-xju7hxixdxfx0xznl/R3ppx2nYFoHspu35PN9oTqGZ5GHL3UBwqN0ZfDn4fxw)** — no install.

![Chaotic neon trails weaving](assets/spring-pendulum-trails.gif)

![Demo: a chain of coupled spring pendulums leaving neon trails](assets/demo.gif)

An interactive chain of coupled spring pendulums that draws itself. Fling a mass and watch five neon trails weave, cross, and brighten where they overlap — then press `P` to hide the pendulum entirely and let the trails become pure generative art. Six vibrant colour palettes (`C` to cycle), per-mass trail toggles, and a clean trails-only view make it as much a toy to play with as a simulation to inspect. Python/Pygame, with a faithful web port.

- **Play with it:** drag and fling masses, change the chain length (1–5), pause to adjust, hide the system or the debug overlay for an uncluttered canvas.
- **Make it yours:** Neon, Spectrum, Sunset, Aurora, Ultraviolet, and Candy palettes; springs shift colour with stretch; each mass leaves its own fading trail.
- **Underneath:** a careful numerical core (Cartesian RK4 with deadband energy projection) keeps the chaos honest — 0 blow-ups in 1,320 random 5-mass, 60-second starts (empirical, not a proof), energy drift capped at 1×10⁻¹⁰. The story of how it got there is in [Physics](#physics) below.

Keywords: generative art · interactive simulation · chaos · spring pendulum · physics simulation · numerical methods · RK4 · pygame

The demo above is a synchronized-animated GIF generated from the simulation itself.

## Physics

- State per mass is Cartesian: position (x, y) and velocity
  (vx, vy), y down, anchor at the origin, unit masses. Link i is
  the vector from mass i−1 to mass i; each spring exerts
  −k(|d|−L₀)·d/|d| on the mass below it (and the opposite above),
  plus gravity. Air resistance, when enabled, is per-mass
  quadratic drag. Link lengths/angles for rendering are derived
  from the Cartesian state each frame.
- Integration is plain fixed-step fourth-order Runge–Kutta at the
  app timestep, advancing the whole chain together through each
  stage, plus a deadband energy projection: after each step, if
  relative total-energy drift exceeds 1×10⁻¹⁰, all velocities are
  rescaled by √( (E₀ − V) / T ) to restore the initial energy
  exactly, with the rescale clamped to 1% per step (partial
  correction; skipped only when air resistance is on, or when
  kinetic energy is ~0 and rescaling cannot fix energy).
  Projection is load-bearing for drift —
  without it, drift exceeds 1×10⁻³ on a minority of random starts
  through many small bounded errors at near-zero links — but
  generic corrections stay tiny (max |α−1| ~10⁻³ observed vs the
  1% cap). Exactly collinear starts are the exception: a link
  crossing exactly zero length flips the spring-force direction
  inside one step and can need |α−1| ~0.024, so partial
  correction trims drift over a few steps instead of one —
  measured max drift 6.5×10⁻⁴ over 60–300 s for the worst
  collinear case found, bounded and self-correcting, versus the
  1×10⁻¹⁰ cap generic starts keep.
- Why Cartesian: the previous formulation integrated link lengths
  and angles from the Lagrangian in mass-matrix form. Its
  equations contain θ̈ ~ −2ℓ̇θ̇/ℓ, so as a link collapses toward
  zero length with nonzero angular momentum, θ̇ grows like h/ℓ²
  and the state derivative itself diverges — a coordinate
  singularity. Adaptive step-splitting, a feedforward collapse
  preview, PI step-size control, signed-length flips, and feedback
  forces were all tried in polar coordinates; each merely
  reshuffled which chaotic random starts blew up (best: 5 of 160).
  In Cartesian coordinates accelerations are bounded
  (|a| ≤ g + 2k(|d|+L₀)): a collapsing link is just a spring
  compressed toward zero length, force magnitude approaching k·L₀
  with direction rotating quickly as the mass passes its pivot.
  There is no whip to resolve, so no splitting, preview, or
  clipping is needed — and each derivative evaluation is cheaper
  (no mass matrix or linear solve).
- Springs are drawn as coils whose colour encodes stretch (hot
  pink-red when compressed, violet at natural length, electric cyan
  when extended), and each mass glows in its own colour from one of
  six vibrant palettes, leaving a fading trail in that colour — the
  same look as the web version and the SVG demo above.
  The view auto-scales so the whole chain stays on screen, and a small
  HUD shows the energy breakdown and drift (toggle it with `D`
  for a clean trails-only view).

## Running

    pip install pygame
    python pendulum.py

The simulation opens fullscreen with a chain of three pendulums.
Controls: `1`–`5` set the chain length, `Space` pauses (the pendulum
system is always shown and the trails hidden while paused, for
inspection and adjustments; resuming restores the trails), `P` toggles
whether the pendulum system itself is drawn — hide it to watch the
trails draw alone, matching the web version — `Shift`+`1`–`5` toggles
an individual mass's trail, `T` (or clicking) toggles all trails,
`D` toggles the debug/HUD overlay (on by default, so the
energy/drift readout shows on arrival), `C` cycles the six colour palettes (Neon, Spectrum, Sunset, Aurora,
Ultraviolet, Candy), `R` resets with new random initial conditions,
and `Esc` quits.
Key parameters (gravity, spring constant, natural length, pendulum
count, time scale) are constants at the top of `pendulum.py`.

[`benchmarks.md`](benchmarks.md) collects the performance benchmarks behind the integrator — recorded blow-up sweeps, cost and drift charts, robustness margins, and how to reproduce them.

## Validation

With air resistance off the system is conservative, so total mechanical
energy (kinetic + spring + gravitational) should stay constant up to
integration error. `test_energy_conservation.py` checks this over 20
simulated seconds for a single pendulum and for chains of 2, 3, and 5,
over 120 simulated seconds at the app timestep for N = 1, 3, 5, on
two starts that blew up under earlier polar schemes, and on a subset
of random N = 5 starts:

    python test_energy_conservation.py

Measured maximum relative energy drift caps at about **1×10⁻¹⁰** —
the projection deadband — in every check: 20 s at dt = 0.002
(N = 1, 2, 3, 5 all ≈1.0×10⁻¹⁰), and 120 s at the app timestep
(dt = 1/3000; the app runs 25 steps per frame with
`DT = frame_ms × 0.02 / 1000`, so DT ≈ 3.3×10⁻⁴ at 60 fps and the
simulation runs at half real-time) measuring **1.4×10⁻¹¹** (N = 1),
**8.4×10⁻¹¹** (N = 3), **9.6×10⁻¹¹** (N = 5). (An earlier
hand-derived chain coupling drifted ~23% over 20 s; deriving the
equations from the Lagrangian fixed that, and the test guards
against regressions.)

The collapse problem that motivated Cartesian coordinates: in the
polar formulation, a link collapsing toward zero length whips
around faster than a frame step resolves (one random start reached
length 0.23 with angular velocity 27,000 rad/s), and rare random
N = 5 starts blew up entirely — 12 of 160 starts over 60 simulated
seconds with adaptive splitting at a 0.05 radian phase limit, 6 of
160 at a fixed 0.01 limit, 5 of 160 with feedforward collapse
preview plus deeper splitting (benchmark harness, identical math).
Cartesian RK4 with deadband projection blew up on **0 of 1320**
random N = 5 starts over 60 s (the same 160 seeds, 160 fresh
ones, then 1000 more fresh seeds), at 720k fixed derivative
evaluations per run vs ~836k average for the polar feedforward
scheme, with drift capped at
1.0×10⁻¹⁰ and minimum link length seen 0.0007. Margins in the same
harness: 0/80 blow-ups at 8× the app timestep, 0/40 over 300 s,
0/40 each for N = 1–4 over 120 s. "0/1320" is empirical, not a
proof — the bounded-acceleration argument shows errors cannot
explode in one step the way polar errors do, and the margins are
wide, but a pathological start could still accumulate drift faster
than projection's 1% cap allows it to trim in one step; the one
family found is exactly collinear starts (above), where partial
correction keeps drift bounded at ~6.5×10⁻⁴ instead of 1×10⁻¹⁰.
Note projection caps energy drift; trajectory (phase) accuracy is
RK4's own — tip RMS vs a tight-tolerance reference was ~3×10⁻⁸ px
over 2 s on a collapse-prone start in the benchmark harness.

## Tools

Python · Pygame · Runge–Kutta integration
