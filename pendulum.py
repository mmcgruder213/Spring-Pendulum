# Spring pendulum simulation: Lagrangian physics, pygame rendering
# styled after assets/demo.svg (dark background, stretch-coloured
# coil springs, fixed mass palette, fading trail).
try:
    import pygame
except ImportError:  # headless use (tests/SVG): physics needs no pygame
    pygame = None
import math
import numpy as np
import random
from collections import deque

# Window size defaults; main() replaces these with the display size.
# Keeping pygame initialisation inside main() lets the physics be
# imported headlessly (tests, GIF generation) without opening a window.
WIDTH = 1280
HEIGHT = 720
screen = None
clock = None
font = None

#Physics parameters
GRAVITY = 8000
SPRING = 200
AIR_RES = 0
SPRING_NAT_LEN = 150
MAX_LENGTH_VEL = 75000
MAX_ANGLE_VEL = 75000
DT = 0
TIME_SCALE = 0.02
# Adaptive substepping limit: an RK4 substep may advance the fastest
# motion in the chain (spring oscillation, link rotation, or radial
# motion) by at most this many radians. Ordinary motion needs no
# subdivision at the app's frame timestep, but a link collapsing
# toward zero length whips around far faster than the frame rate
# resolves; subdividing only then keeps total-energy drift tiny
# (see README "Validation") at small average cost. The limit was
# relaxed from 0.01 to 0.05 once deadband energy projection (below)
# capped the drift the coarser splitting would otherwise allow;
# collapse-heavy runs then need roughly a quarter to a third fewer
# derivative evaluations.
STEP_PHASE_LIMIT = 0.05
MAX_SPLIT_DEPTH = 14  # smallest substep is DT / 2**MAX_SPLIT_DEPTH
# Feedforward collapse preview: feedback on energy error reacts too
# late (by the time drift is measurable the whip is unresolved), so
# instead forecast each link's closest approach and tighten the
# phase limit *before* the burst. Per substep, the worst forecast
# length -- linear shrink over FEEDFORWARD_HORIZON, or the
# straight-line impact parameter b = |l**2 * theta_dot| / |v_rel|
# for an approaching link -- scales the phase limit by
# clamp(forecast / FEEDFORWARD_LENGTH, FEEDFORWARD_MIN_SCALE, 1):
# the full 0.05 rad in ordinary motion, 0.01 rad when a collapse
# to l <~ 10 is forecast. With the deeper splitting above (depth
# 14, forecast floor 0.005 in _fastest_rate), this roughly halved
# blow-ups on random N=5 starts vs the plain 0.05 limit
# (12/160 -> 5/160 over 60 s) at ~18-20% more derivative
# evaluations on collapse-heavy runs, and beat a fixed 0.01 limit
# on both blow-up count and cost. Rare blow-ups remain: chaotic
# branch sensitivity means no setting tested eliminated them
# (see README "Validation").
FEEDFORWARD_LENGTH = 50.0
FEEDFORWARD_MIN_SCALE = 0.2
FEEDFORWARD_HORIZON = 0.02  # seconds of linear shrink forecast
# Deadband energy projection: after each RK4 substep, if relative
# total-energy drift exceeds this deadband, rescale all generalized
# velocities by alpha = sqrt((E0 - V) / T) to restore the reference
# energy exactly -- but only when |alpha - 1| <= the cap below.
# Projecting on *every* step was tried first and blew up on a
# random-start collapse case the plain integrator survives: constant
# tiny perturbations during a chaotic whip can pick a worse branch.
# The deadband leaves ordinary steps untouched and only trims drift
# once it is measurable, which caps drift near the deadband while
# surviving every random-start seed tested (see README).
ENERGY_PROJECTION_DEADBAND = 1e-10
ENERGY_PROJECTION_MAX_ALPHA_DEV = 0.01
PENDULUM_COUNT = 3
TOP_PIVOT_DEPTH = HEIGHT/2

# Fading trail behind the last mass (toggle with a mouse click).
show_trail = True
TRAIL_LENGTH = 140  # points kept; alpha ramps up toward the mass

#Color paraemters
class _Color(tuple):
    """Minimal stand-in for pygame.Color when pygame is unavailable."""
    def __new__(cls, r, g, b):
        return super().__new__(cls, (r, g, b))

    def lerp(self, other, weight):
        return _Color(*(int(a + (b - a) * weight) for a, b in zip(self, other)))

_ColorClass = pygame.Color if pygame is not None else _Color
# Palette shared with assets/demo.svg / tools/make_demo_svg.py.
RED = _ColorClass(255, 0, 0)            # spring compressed
BLUE = _ColorClass(90, 140, 255)        # spring extended
BACKGROUND_COLOR = _ColorClass(10, 5, 20)   # #0a0514
PIVOT_COLOR = (232, 232, 240)           # #e8e8f0
MASS_COLORS = [(255, 209, 102),         # #ffd166
               (6, 214, 160),           # #06d6a0
               (239, 71, 111)]          # #ef476f
HUD_COLOR = (168, 162, 190)
HUD_DIM_COLOR = (110, 104, 135)
GRAD_SCALE = .08


def _blend(color, background, alpha):
    """color at opacity alpha over background (trail fading)."""
    return tuple(round(b + (c - b) * alpha)
                 for c, b in zip(color, background))


class Pendulum:
    def __init__(self):
        self.pivot = [WIDTH/2, TOP_PIVOT_DEPTH]
        self.config = [.1*SPRING_NAT_LEN + 2.9*SPRING_NAT_LEN*random.random(), -np.pi + 2*np.pi*random.random()] #Length, angle
        self.velocity = [0.0, 0.0] #Length, angle (all pendulums start at rest)

    def get_spring_color(self):
        weight = 1 / (1 + np.exp(-GRAD_SCALE * (self.get_length() - SPRING_NAT_LEN)))
        return RED.lerp(BLUE, weight)
    
    def get_length(self):
        return max(self.config[0], 1e-9)

    def get_speed(self):
        return max(math.sqrt(self.velocity[0]**2 + (self.get_length()*self.velocity[1])**2), 0.01)

class Playground:
    def __init__(self, count):
        self.count = count
        self.pendulums = [Pendulum() for _ in range(count)]
        self.trail = deque(maxlen=TRAIL_LENGTH)
        self.total_energy = self.compute_energy()
        self.initial_energy = self.total_energy[0]
        # Reference energy for deadband projection. Captured lazily
        # on the first update() rather than here, because callers
        # (tests, the SVG tool) set pendulum configs after
        # construction; the projection must target the energy of
        # the state actually being integrated.
        self._reference_energy = None

    def positions(self):
        """Screen positions [pivot, mass_1, ..., mass_N].

        Scaled to fit the window (like the SVG demo's fitted
        viewBox): equilibrium hanging length is N natural lengths
        plus each link's stretch under the masses below it.
        """
        hanging = self.count * SPRING_NAT_LEN \
            + (GRAVITY / SPRING) * self.count * (self.count + 1) / 2
        scale = min(1.0, HEIGHT * 0.52 / (hanging * 1.35),
                    WIDTH * 0.46 / (hanging * 1.35))
        x, y = WIDTH / 2, TOP_PIVOT_DEPTH
        points = [(x, y)]
        for p in self.pendulums:
            x += scale * p.get_length() * math.sin(p.config[1])
            y += scale * p.get_length() * math.cos(p.config[1])
            points.append((x, y))
        return points

    def update_trail(self):
        point = self.positions()[-1]
        if not self.trail or math.dist(point, self.trail[-1]) > 2:
            self.trail.append(point)

    def draw(self, screen):
        points = self.positions()
        scale = min(WIDTH, HEIGHT)
        mass_radius = max(10, min(18, round(scale * 0.02)))
        if show_trail:
            self._draw_trail(screen)
        for i, pendulum in enumerate(self.pendulums):
            self._draw_coil(screen, points[i], points[i + 1],
                            pendulum.get_spring_color())
        # Pivot marker, then masses on top of the springs.
        pygame.draw.circle(screen, PIVOT_COLOR, points[0], 4)
        for i, point in enumerate(points[1:]):
            color = MASS_COLORS[i % len(MASS_COLORS)]
            pygame.draw.circle(screen, color, point, mass_radius)
            rim = _blend(color, BACKGROUND_COLOR, 0.55)
            pygame.draw.circle(screen, rim, point, mass_radius, 1)

    def _draw_trail(self, screen):
        # Segments fade in toward the mass, in the last mass's colour
        # (pre-blended against the background, like the SVG opacities).
        points = list(self.trail)
        if len(points) < 2:
            return
        color = MASS_COLORS[(self.count - 1) % len(MASS_COLORS)]
        for i in range(1, len(points)):
            frac = i / (len(points) - 1)
            alpha = 0.75 * frac ** 1.5
            pygame.draw.line(screen,
                             _blend(color, BACKGROUND_COLOR, alpha),
                             points[i - 1], points[i],
                             3 if frac > 0.66 else 2)
            pygame.draw.circle(screen,
                               _blend(color, BACKGROUND_COLOR, alpha),
                               points[i], 1)

    @staticmethod
    def _draw_coil(screen, start, end, color):
        """Spring as a sine coil with straight lead-ins at both ends."""
        sx, sy = start
        dx, dy = end[0] - sx, end[1] - sy
        length = math.hypot(dx, dy)
        if length < 1:
            return
        ux, uy = dx / length, dy / length
        px, py = -uy, ux  # perpendicular
        lead = min(16.0, length * 0.14)
        coil = length - 2 * lead
        turns = max(4, min(16, round(coil / 17)))
        amplitude = 6.0
        samples = turns * 10
        points = [(sx, sy)]
        for j in range(samples + 1):
            t = j / samples
            # Taper the coil amplitude at both ends so it meets the
            # lead-ins smoothly.
            envelope = min(1.0, 4 * t, 4 * (1 - t))
            offset = amplitude * envelope \
                * math.sin(2 * math.pi * turns * t)
            along = lead + coil * t
            points.append((sx + ux * along + px * offset,
                           sy + uy * along + py * offset))
        points.append(end)
        pygame.draw.lines(screen, color, False, points, 3)
        # Round joints/caps.
        for point in points[::5] + [points[0], points[-1]]:
            pygame.draw.circle(screen, color, point, 2)

    def accelerations(self, configs, velocities):
        """Exact equations of motion from the Lagrangian, as M(q) q_ddot = rhs.

        Coordinates q = (l_0, theta_0, l_1, theta_1, ...): link i has
        length l_i and angle theta_i from the downward vertical, and
        mass a (unit mass) sits at r_a = sum_{i<=a} l_i e_i with
        e_i = (sin theta_i, cos theta_i), e_i_perp = (cos theta_i,
        -sin theta_i). Kinetic energy T = 1/2 sum_a |r_a_dot|^2 and
        potential V = sum_a [1/2 SPRING (l_a - SPRING_NAT_LEN)^2
        - GRAVITY * depth_a]. With Jacobians J_a = dr_a/dq (columns
        e_i and l_i e_i_perp for i <= a), Euler-Lagrange gives

            M(q) q_ddot = sum_a J_a^T (F_a - J_a_dot q_dot),

        where M = sum_a J_a^T J_a is the mass matrix, F_a is the
        force on mass a (gravity plus the springs above and below
        it), and J_a_dot q_dot = sum_{i<=a} (2 l_i_dot theta_i_dot
        e_i_perp - l_i theta_i_dot^2 e_i) collects the Coriolis and
        centripetal terms. For a single pendulum this reduces to
        l_ddot = -SPRING (l - SPRING_NAT_LEN) + GRAVITY cos(theta)
        + l theta_dot^2 and theta_ddot = -(GRAVITY/l) sin(theta)
        - 2 l_dot theta_dot / l, as before; for a chain it couples
        every link correctly, so total energy is conserved.
        """
        n = self.count
        lengths = np.array([max(c[0], 1e-9) for c in configs])
        angles = np.array([c[1] for c in configs])
        length_vels = np.array([v[0] for v in velocities])
        angle_vels = np.array([v[1] for v in velocities])
        e = np.stack([np.sin(angles), np.cos(angles)], axis=1)
        e_perp = np.stack([np.cos(angles), -np.sin(angles)], axis=1)
        # Per-link contribution to J_a_dot q_dot for every mass below it.
        bias_links = (2 * length_vels * angle_vels)[:, None] * e_perp \
            - (lengths * angle_vels**2)[:, None] * e
        mass_matrix = np.zeros((2 * n, 2 * n))
        rhs = np.zeros(2 * n)
        for a in range(n):
            jacobian = np.zeros((2, 2 * n))
            jacobian[:, 0:2 * (a + 1):2] = e[:a + 1].T
            jacobian[:, 1:2 * (a + 1):2] = (lengths[:a + 1, None]
                                            * e_perp[:a + 1]).T
            # Gravity (screen y grows downward) and spring above;
            # the spring below pulls mass a toward mass a+1.
            force = np.array([0.0, GRAVITY]) \
                - SPRING * (lengths[a] - SPRING_NAT_LEN) * e[a]
            if a + 1 < n:
                force = force + SPRING * (lengths[a + 1] - SPRING_NAT_LEN) \
                    * e[a + 1]
            mass_matrix += jacobian.T @ jacobian
            rhs += jacobian.T @ (force - bias_links[:a + 1].sum(axis=0))
        if AIR_RES:
            # Quadratic drag per link, as generalized forces; matches
            # the original single-pendulum drag terms exactly.
            rhs[0::2] -= AIR_RES * np.sign(length_vels) * length_vels**2
            rhs[1::2] -= AIR_RES * np.sign(angle_vels) * lengths \
                * (lengths * angle_vels)**2
        return np.linalg.solve(mass_matrix, rhs).reshape(n, 2)

    def derivatives(self, state):
        """d/dt of the full state [[l, theta, l_dot, theta_dot], ...]."""
        configs = state[:, 0:2]
        velocities = state[:, 2:4]
        return np.hstack([velocities,
                          self.accelerations(configs, velocities)])

    @staticmethod
    def _fastest_rate(state, dt):
        """Fastest motion rate (rad/s) expected over the next dt.

        The largest of the spring oscillation frequency
        sqrt(SPRING), each link's angular velocity, and each
        link's radial velocity relative to its length — plus a
        forecast for a collapsing link: if the length is shrinking
        toward l_min within this step, angular velocity grows
        roughly like (l / l_min)**2 (angular-momentum
        conservation) and the radial rate like |l_dot| / l_min.
        Without the forecast, a mass whipping around a near-zero
        length (observed: l = 0.23, theta_dot = 27,000 rad/s)
        explodes inside a single frame-sized step before any
        velocity-based criterion can react, and energy accuracy
        is lost in that one step.
        """
        rate = math.sqrt(SPRING)
        for length, _angle, length_vel, angle_vel in state:
            rate = max(rate, abs(angle_vel),
                       abs(length_vel) / max(length, 1.0))
            l_min = max(length + min(length_vel, 0.0) * dt, 0.005)
            if l_min < length:
                rate = max(rate,
                           abs(angle_vel) * (length / l_min) ** 2,
                           abs(length_vel) / l_min)
        return rate

    @staticmethod
    def _feedforward_scale(state):
        """Phase-limit scale from forecast closest approach.

        For each link, forecast how close it gets to zero length:
        linear shrink l + l_dot * FEEDFORWARD_HORIZON, and -- for
        an approaching link -- the straight-line impact parameter
        b = |l**2 * theta_dot| / |v_rel| (angular momentum over
        relative speed), the distance of closest approach if the
        relative motion continued straight. The worst (smallest)
        forecast scales the phase limit down toward
        FEEDFORWARD_MIN_SCALE, so splitting tightens ahead of a
        collapse whip instead of reacting to its energy error.
        """
        worst = math.inf
        for length, _angle, length_vel, angle_vel in state:
            forecast = length + min(length_vel, 0.0) \
                * FEEDFORWARD_HORIZON
            if length_vel < 0:
                rel_speed = math.hypot(length_vel,
                                       length * angle_vel)
                if rel_speed > 1e-9:
                    impact = abs(length**2 * angle_vel) / rel_speed
                    forecast = min(forecast, impact)
            worst = min(worst, forecast)
        return min(1.0, max(FEEDFORWARD_MIN_SCALE,
                            worst / FEEDFORWARD_LENGTH))

    @staticmethod
    def _energy_parts(state):
        """(kinetic, potential) of a state array, unit mass each.

        Same bookkeeping as compute_energy(), but on the raw
        [[l, theta, l_dot, theta_dot], ...] state _advance works
        with, so projection can run inside substeps.
        """
        velocity = np.zeros(2)
        depth = 0.0
        kinetic = potential = 0.0
        for length, angle, length_vel, angle_vel in state:
            length = max(length, 1e-9)
            velocity = velocity + np.array([
                length_vel * math.sin(angle)
                + length * angle_vel * math.cos(angle),
                length_vel * math.cos(angle)
                - length * angle_vel * math.sin(angle)])
            depth += length * math.cos(angle)
            kinetic += 0.5 * float(velocity @ velocity)
            potential += 0.5 * SPRING * (length - SPRING_NAT_LEN)**2 \
                - GRAVITY * depth
        return kinetic, potential

    def _project_energy(self, state):
        """Deadband energy projection on a state array, in place.

        If relative drift from the reference energy exceeds
        ENERGY_PROJECTION_DEADBAND, rescale every generalized
        velocity by alpha = sqrt((E0 - V) / T), which restores
        total energy exactly without moving any position. Skipped
        when air resistance is on (energy should decay), when
        kinetic energy is ~0 or the target kinetic energy is not
        positive (nothing sensible to scale), and when the needed
        correction is larger than ENERGY_PROJECTION_MAX_ALPHA_DEV
        -- a correction that big means the step itself was not
        resolved, and papering over it would distort the motion
        more than the drift does. See the constants above for why
        this is deadbanded instead of applied every step.
        """
        if AIR_RES or self._reference_energy is None:
            return state
        kinetic, potential = self._energy_parts(state)
        reference = self._reference_energy
        drift = abs(kinetic + potential - reference) \
            / max(abs(reference), 1e-9)
        if drift <= ENERGY_PROJECTION_DEADBAND:
            return state
        target_kinetic = reference - potential
        if kinetic <= 1e-12 or target_kinetic <= 0:
            return state
        alpha = math.sqrt(target_kinetic / kinetic)
        if abs(alpha - 1.0) > ENERGY_PROJECTION_MAX_ALPHA_DEV:
            return state
        state[:, 2:4] *= alpha
        return state

    def _advance(self, state, dt, depth=0):
        """Advance state by dt, splitting the step in half
        (recursively) while it would advance the fastest motion
        by more than the effective phase limit: STEP_PHASE_LIMIT
        scaled down by the feedforward collapse preview when a
        link is forecast to whip around a near-zero length."""
        if depth < MAX_SPLIT_DEPTH \
                and dt * self._fastest_rate(state, dt) \
                > STEP_PHASE_LIMIT * self._feedforward_scale(state):
            state = self._advance(state, dt / 2, depth + 1)
            return self._advance(state, dt / 2, depth + 1)
        k1 = dt * self.derivatives(state)
        k2 = dt * self.derivatives(state + k1 / 2)
        k3 = dt * self.derivatives(state + k2 / 2)
        k4 = dt * self.derivatives(state + k3)
        state = state + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        state[:, 2] = np.clip(state[:, 2],
                              -MAX_LENGTH_VEL, MAX_LENGTH_VEL)
        state[:, 3] = np.clip(state[:, 3],
                              -MAX_ANGLE_VEL, MAX_ANGLE_VEL)
        return self._project_energy(state)

    def update(self):
        # Advance by DT with RK4 on the coupled state of the whole
        # chain (all links advance together through each stage),
        # splitting adaptively when the motion is fast (see
        # _advance). At the app's usual frame timestep this is a
        # single step except during brief fast whips.
        state = np.array([[p.config[0], p.config[1],
                           p.velocity[0], p.velocity[1]]
                          for p in self.pendulums], dtype=float)
        if self._reference_energy is None:
            # First step: lock in the reference energy (and the
            # HUD's initial energy) from the state as configured,
            # which may differ from the random constructor state.
            kinetic, potential = self._energy_parts(state)
            self._reference_energy = kinetic + potential
            self.initial_energy = self._reference_energy
        state = self._advance(state, DT)
        for pendulum, row in zip(self.pendulums, state):
            pendulum.config[0], pendulum.config[1] = row[0], row[1]
            pendulum.velocity[0], pendulum.velocity[1] = row[2], row[3]
        self.total_energy = self.compute_energy()

    def compute_energy(self):
        """[total, kinetic, spring, gravitational], unit mass each.

        Velocities and depth accumulate down the chain; gravitational
        potential is -GRAVITY * depth below the top pivot.
        """
        velocity = np.zeros(2)
        depth = 0.0
        kinetic = spring = gravity = 0.0
        for p in self.pendulums:
            length, angle = p.get_length(), p.config[1]
            velocity = velocity + np.array([
                p.velocity[0] * math.sin(angle)
                + length * p.velocity[1] * math.cos(angle),
                p.velocity[0] * math.cos(angle)
                - length * p.velocity[1] * math.sin(angle)])
            depth += length * math.cos(angle)
            kinetic += 0.5 * float(velocity @ velocity)
            spring += 0.5 * SPRING * (length - SPRING_NAT_LEN)**2
            gravity += -GRAVITY * depth
        return np.array([kinetic + spring + gravity,
                         kinetic, spring, gravity])

    def draw_hud(self, screen):
        if font is None:
            return
        total, kinetic, spring, gravity = self.total_energy
        drift = abs(total - self.initial_energy) \
            / max(abs(self.initial_energy), 1e-9)
        lines = [
            (f"spring pendulum   N = {self.count}", HUD_COLOR),
            (f"E {total:,.0f}   KE {kinetic:,.0f}   "
             f"spring {spring:,.0f}   grav {gravity:,.0f}", HUD_COLOR),
            (f"energy drift {drift:.1e}", HUD_DIM_COLOR),
        ]
        for i, (text, color) in enumerate(lines):
            screen.blit(font.render(text, True, color),
                        (18, 16 + i * 20))
        hint = "1-5 chain length · R reset · click trail · Esc quit"
        surface = font.render(hint, True, HUD_DIM_COLOR)
        screen.blit(surface, (18, HEIGHT - 30))

def main():
    global WIDTH, HEIGHT, screen, clock, font, show_trail, DT, TOP_PIVOT_DEPTH
    pygame.init()
    info = pygame.display.Info()
    WIDTH = info.current_w
    HEIGHT = info.current_h
    TOP_PIVOT_DEPTH = HEIGHT / 2
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.FULLSCREEN | pygame.DOUBLEBUF)
    pygame.display.set_caption("Spring Pendulum Simulation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 15)

    playground = Playground(PENDULUM_COUNT)
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_r:
                    playground = Playground(playground.count)
                elif pygame.K_1 <= event.key <= pygame.K_5:
                    playground = Playground(event.key - pygame.K_0)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                show_trail = not show_trail
                playground.trail.clear()
        screen.fill(BACKGROUND_COLOR)
        playground.draw(screen)
        playground.draw_hud(screen)
        for _ in range(25):
            playground.update()
        playground.update_trail()
        DT = clock.tick(2000) * TIME_SCALE / 1000
        # flip() the display to put your work on screen
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
