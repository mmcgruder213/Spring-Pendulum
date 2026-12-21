# Spring pendulum simulation: Cartesian physics, pygame rendering
# styled after assets/demo.svg (dark background, stretch-coloured
# coil springs, vibrant colour palettes, fading trails).
try:
    import pygame
except ImportError:  # headless use (tests/SVG): physics needs no pygame
    pygame = None
import math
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

# Physics parameters
GRAVITY = 8000
SPRING = 200
AIR_RES = 0
SPRING_NAT_LEN = 150
DT = 0
TIME_SCALE = 0.02
# Cartesian coordinates: state per mass is (x, y, vx, vy), y down,
# anchor at origin, unit masses. This replaced the polar
# (length, angle) Lagrangian formulation, whose equations contain
# theta_ddot ~ -2*l_dot*theta_dot/l and mass-matrix entries ~l^2:
# as a link collapses toward zero length with nonzero angular
# momentum, theta_dot grows like h/l^2 and the state derivative
# itself diverges. Every scheme that stayed in polar coordinates
# (adaptive step-splitting, feedforward collapse preview, PI
# step-size control, signed-length flips, feedback forces) merely
# reshuffled which chaotic random starts blew up (best: 5/160).
# In Cartesian coordinates accelerations are bounded
# (|a| <= GRAVITY + 2*SPRING*(|d| + SPRING_NAT_LEN)); a collapsing
# link is a spring compressed toward zero length -- force magnitude
# approaching SPRING*SPRING_NAT_LEN, direction rotating quickly as
# the mass passes its pivot, nothing diverging. Plain fixed-step
# RK4 at the app timestep therefore needs no splitting, preview,
# or clipping (see README "Validation": 0/1320 random N=5 starts).
#
# Deadband energy projection: after each RK4 step, if relative
# total-energy drift exceeds this deadband, rescale all velocities
# by alpha = sqrt((E0 - V) / T) to restore the reference energy
# exactly, clamping alpha to the cap below when the full
# correction would exceed it (partial correction: exactly
# collinear starts can need |alpha - 1| ~ 0.024 in one step when
# a link crosses zero length, and trimming 1% per step still
# pulls drift back instead of leaving it). Projection
# is load-bearing for drift (without it, drift exceeds 1e-3 on a
# minority of random starts through many small bounded errors at
# near-zero links), but in Cartesian coordinates corrections stay
# tiny (max |alpha - 1| ~ 4e-4 observed vs the 0.01 cap) and never
# tip a chaotic branch the way every-step projection could in
# polar coordinates. The deadband leaves ordinary steps untouched.
ENERGY_PROJECTION_DEADBAND = 1e-10
ENERGY_PROJECTION_MAX_ALPHA_DEV = 0.01
PENDULUM_COUNT = 3
TOP_PIVOT_DEPTH = HEIGHT/2

# Fading trail behind each mass, in its colour (all on by
# default, matching the web version). Shift+1-5 toggles one
# mass's trail; T or a mouse click toggles all of them.
show_trails = [True] * 5
TRAIL_LENGTH = 140  # points kept; alpha ramps up toward the mass


def toggle_trail(index):
    """Toggle mass `index`'s trail; returns its new visibility."""
    show_trails[index] = not show_trails[index]
    return show_trails[index]


def toggle_all_trails():
    """Toggle every trail together (all on unless all were on)."""
    target = not all(show_trails)
    for i in range(len(show_trails)):
        show_trails[i] = target
    return target

# Pendulum system visibility (toggle with P, matching the web
# version): hiding it leaves the trail drawing alone. Pausing
# always shows the system so it can be inspected/adjusted;
# resuming returns to this toggle's setting.
show_pendulum = True


def pendulum_visible(paused=False):
    """Effective visibility: the P toggle, overridden by pause."""
    return show_pendulum or paused


# Debug/HUD overlay visibility (toggle with D, matching the web
# version): on by default so the energy/drift readout shows on
# arrival; hiding it leaves a clean trails-only view. Unlike the
# pendulum, pause does not force it back on.
show_debug = True


def debug_visible():
    """Effective visibility of the debug/HUD overlay."""
    return show_debug


def trails_visible(paused=False):
    """Trails hide while paused (clean adjustment view, web parity).

    Trail data is preserved, so resuming restores each trail
    exactly as its toggle left it.
    """
    return not paused

#Color paraemters
class _Color(tuple):
    """Minimal stand-in for pygame.Color when pygame is unavailable."""
    def __new__(cls, r, g, b):
        return super().__new__(cls, (r, g, b))

    def lerp(self, other, weight):
        return _Color(*(int(a + (b - a) * weight) for a, b in zip(self, other)))

_ColorClass = pygame.Color if pygame is not None else _Color
# Vibrant palettes shared with the web version (C cycles); every
# mass gets its own colour, so a 5-chain never repeats. Neon is
# the default and matches assets/demo.svg / tools/make_demo_svg.py.
PALETTES = [
    ("Neon", [(255, 214, 10), (0, 245, 160), (255, 46, 136),
              (0, 194, 255), (181, 55, 242)]),
    ("Spectrum", [(255, 51, 85), (255, 145, 0), (255, 234, 0),
                  (0, 230, 118), (41, 121, 255)]),
    ("Sunset", [(255, 195, 0), (255, 133, 0), (255, 61, 104),
                (229, 56, 136), (123, 47, 247)]),
    ("Aurora", [(0, 245, 212), (0, 187, 249), (67, 97, 238),
                (155, 93, 229), (241, 91, 181)]),
    ("Ultraviolet", [(247, 37, 133), (181, 23, 158), (114, 9, 183),
                     (67, 97, 238), (76, 201, 240)]),
    ("Candy", [(255, 112, 166), (255, 151, 112), (255, 214, 112),
               (112, 214, 255), (199, 125, 255)]),
]
palette_index = 0


def cycle_palette():
    """Advance to the next palette (C key); returns its name."""
    global palette_index
    palette_index = (palette_index + 1) % len(PALETTES)
    return PALETTES[palette_index][0]


def mass_color(index):
    """Colour of mass `index` in the current palette."""
    colors = PALETTES[palette_index][1]
    return colors[index % len(colors)]


# Spring stretch colours: hot pink-red compressed, violet at
# natural length, electric cyan extended (web parity).
SPRING_COMPRESSED = _ColorClass(255, 45, 85)
SPRING_NEUTRAL = _ColorClass(139, 61, 255)
SPRING_EXTENDED = _ColorClass(0, 207, 255)
BACKGROUND_COLOR = _ColorClass(10, 5, 20)   # #0a0514
PIVOT_COLOR = (244, 242, 255)          # #f4f2ff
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
        self.config = [.1*SPRING_NAT_LEN + 2.9*SPRING_NAT_LEN*random.random(), -math.pi + 2*math.pi*random.random()] #Length, angle
        self.velocity = [0.0, 0.0] #Length, angle (all pendulums start at rest)

    def get_spring_color(self):
        # Sigmoid of stretch through three stops, so the midpoint
        # glows violet instead of muddying (web parity).
        weight = 1 / (1 + math.exp(-GRAD_SCALE * (self.get_length() - SPRING_NAT_LEN)))
        if weight < 0.5:
            return SPRING_COMPRESSED.lerp(SPRING_NEUTRAL, weight * 2)
        return SPRING_NEUTRAL.lerp(SPRING_EXTENDED, weight * 2 - 1)
    
    def get_length(self):
        return max(self.config[0], 1e-9)

    def get_speed(self):
        return max(math.sqrt(self.velocity[0]**2 + (self.get_length()*self.velocity[1])**2), 0.01)

class Playground:
    def __init__(self, count):
        self.count = count
        self.pendulums = [Pendulum() for _ in range(count)]
        self.trails = [deque(maxlen=TRAIL_LENGTH)
                       for _ in range(count)]
        self._state = None
        self._polar_snapshot = None
        self.total_energy = self.compute_energy()
        self.initial_energy = self.total_energy[0]
        # Reference energy for deadband projection. Captured lazily
        # on the first update() rather than here, because callers
        # (tests, the SVG tool) set pendulum configs after
        # construction; the projection must target the energy of
        # the state actually being integrated.
        self._reference_energy = None
        # Cartesian state, flat [x, y, vx, vy] per mass, built
        # lazily from the pendulums' polar config/velocity so
        # callers (tests, SVG tool) can set those after
        # construction. _polar_snapshot detects such external
        # changes; config/velocity are kept in sync as derived
        # views after every step for rendering and inspection.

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
        if self._state is not None and not self._polar_changed():
            for i in range(self.count):
                points.append((x + scale * self._state[4 * i],
                               y + scale * self._state[4 * i + 1]))
            return points
        for p in self.pendulums:
            x += scale * p.get_length() * math.sin(p.config[1])
            y += scale * p.get_length() * math.cos(p.config[1])
            points.append((x, y))
        return points

    def update_trail(self):
        for trail, point in zip(self.trails, self.positions()[1:]):
            if not trail or math.dist(point, trail[-1]) > 2:
                trail.append(point)

    def clear_trails(self):
        for trail in self.trails:
            trail.clear()

    def draw(self, screen, paused=False):
        points = self.positions()
        scale = min(WIDTH, HEIGHT)
        mass_radius = max(10, min(18, round(scale * 0.02)))
        if trails_visible(paused):
            for i in range(self.count):
                if show_trails[i]:
                    self._draw_trail(screen, i)
        if not pendulum_visible(paused):
            return
        for i, pendulum in enumerate(self.pendulums):
            self._draw_coil(screen, points[i], points[i + 1],
                            pendulum.get_spring_color())
        # Pivot marker, then masses on top of the springs.
        pygame.draw.circle(screen, PIVOT_COLOR, points[0], 4)
        for i, point in enumerate(points[1:]):
            color = mass_color(i)
            # Soft halo, saturated body, bright core (web glow).
            pygame.draw.circle(screen, _blend(color, BACKGROUND_COLOR, 0.25),
                               point, round(mass_radius * 1.7))
            pygame.draw.circle(screen, color, point, mass_radius)
            core = _blend(color, (255, 255, 255), 0.55)
            pygame.draw.circle(screen, core, point,
                               max(3, round(mass_radius * 0.45)))

    def _draw_trail(self, screen, index):
        # Segments fade in toward the mass, in that mass's colour
        # (pre-blended against the background, like the SVG opacities).
        points = list(self.trails[index])
        if len(points) < 2:
            return
        color = mass_color(index)
        for i in range(1, len(points)):
            frac = i / (len(points) - 1)
            alpha = 0.9 * frac ** 1.5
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

    # -- Cartesian state sync ------------------------------------
    # The public config/velocity interface stays polar (length,
    # angle and their rates) because tests, the SVG tool, and
    # rendering use it; integration itself is Cartesian.

    def _polar_changed(self):
        """True if config/velocity were set externally since the
        Cartesian state was last synced from/to them."""
        if self._polar_snapshot is None:
            return True
        current = [(p.config[0], p.config[1],
                    p.velocity[0], p.velocity[1])
                   for p in self.pendulums]
        return any(abs(a - b) > 1e-12
                   for row, snap in zip(current, self._polar_snapshot)
                   for a, b in zip(row, snap))

    def _sync_from_polar(self):
        """Build Cartesian state from polar config/velocity.

        Positions and velocities accumulate down the chain: link i
        contributes length*(sin, cos) and its rate
        length_vel*(sin, cos) + length*angle_vel*(cos, -sin).
        """
        state = []
        x = y = vx = vy = 0.0
        for p in self.pendulums:
            length, angle = p.config
            length_vel, angle_vel = p.velocity
            sin_a, cos_a = math.sin(angle), math.cos(angle)
            x += length * sin_a
            y += length * cos_a
            vx += length_vel * sin_a + length * angle_vel * cos_a
            vy += length_vel * cos_a - length * angle_vel * sin_a
            state += [x, y, vx, vy]
        self._state = state
        self._snapshot_polar()
        # Externally (re)configured: recapture reference energy
        # on the next update from the state actually integrated.
        self._reference_energy = None

    def _snapshot_polar(self):
        self._polar_snapshot = [(p.config[0], p.config[1],
                                 p.velocity[0], p.velocity[1])
                                for p in self.pendulums]

    def _sync_to_polar(self):
        """Refresh config/velocity views from Cartesian state."""
        px = py = pvx = pvy = 0.0
        for i, p in enumerate(self.pendulums):
            x, y, vx, vy = self._state[4 * i:4 * i + 4]
            dx, dy = x - px, y - py
            dvx, dvy = vx - pvx, vy - pvy
            length = math.hypot(dx, dy)
            p.config[0] = length
            p.config[1] = math.atan2(dx, dy)
            if length > 1e-12:
                p.velocity[0] = (dx * dvx + dy * dvy) / length
                p.velocity[1] = (dy * dvx - dx * dvy) / length**2
            else:
                p.velocity[0] = p.velocity[1] = 0.0
            px, py, pvx, pvy = x, y, vx, vy
        self._snapshot_polar()

    def derivatives(self, state):
        """d/dt of flat Cartesian state [x, y, vx, vy] per mass.

        Link i vector d_i = x_i - x_{i-1} (anchor at origin).
        Spring force on mass i from link i is
        -SPRING*(|d_i|-SPRING_NAT_LEN) * d_i/|d_i|, and from link
        i+1 the opposite sign; gravity is +GRAVITY in y (screen
        coordinates). Accelerations are bounded -- no 1/length
        term -- which is why fixed-step RK4 survives link
        collapses that blew up the polar formulation. At exactly
        |d| = 0 the spring direction is undefined but the force
        magnitude is bounded (SPRING*SPRING_NAT_LEN); zero is the
        measure-zero convention, never hit in practice.
        Air resistance, when enabled, is per-mass quadratic drag
        (componentwise sign form); note this differs slightly
        from the old per-link generalized drag.
        """
        n = self.count
        ax = [0.0] * n
        ay = [float(GRAVITY)] * n
        px = py = 0.0
        for i in range(n):
            dx = state[4 * i] - px
            dy = state[4 * i + 1] - py
            r = math.hypot(dx, dy)
            f = SPRING * (r - SPRING_NAT_LEN) / r if r > 1e-12 else 0.0
            ax[i] -= f * dx
            ay[i] -= f * dy
            if i > 0:
                ax[i - 1] += f * dx
                ay[i - 1] += f * dy
            px, py = state[4 * i], state[4 * i + 1]
        out = [0.0] * (4 * n)
        for i in range(n):
            vx, vy = state[4 * i + 2], state[4 * i + 3]
            out[4 * i] = vx
            out[4 * i + 1] = vy
            out[4 * i + 2] = ax[i] - AIR_RES * abs(vx) * vx
            out[4 * i + 3] = ay[i] - AIR_RES * abs(vy) * vy
        return out

    def _energy_parts(self, state):
        """(kinetic, spring, gravitational), unit mass each.

        Gravitational potential is -GRAVITY * depth below the
        top pivot (y grows downward).
        """
        kinetic = spring = gravity = 0.0
        px = py = 0.0
        for i in range(self.count):
            x, y, vx, vy = state[4 * i:4 * i + 4]
            r = math.hypot(x - px, y - py)
            kinetic += 0.5 * (vx**2 + vy**2)
            spring += 0.5 * SPRING * (r - SPRING_NAT_LEN)**2
            gravity += -GRAVITY * y
            px, py = x, y
        return kinetic, spring, gravity

    def _project_energy(self):
        """Deadband energy projection on Cartesian velocities.

        If relative drift from the reference energy exceeds
        ENERGY_PROJECTION_DEADBAND, rescale every velocity by
        alpha = sqrt((E0 - V) / T), restoring total energy
        exactly without moving any position. Skipped when air
        resistance is on (energy should decay), and when kinetic
        energy is ~0 or target kinetic energy is not positive
        (velocity rescaling cannot fix energy then). When the
        full correction exceeds ENERGY_PROJECTION_MAX_ALPHA_DEV
        -- exactly collinear starts, where a link crossing zero
        length flips the spring force direction inside one step
        -- alpha is clamped to the cap in the correct direction
        instead of skipping: a partial correction each step
        still removes drift geometrically, while the cap bounds
        how much any single step distorts the motion. Generic
        starts stay far below the cap (max |alpha - 1| ~ 1e-3).
        """
        if AIR_RES or self._reference_energy is None:
            return
        kinetic, spring, gravity = self._energy_parts(self._state)
        potential = spring + gravity
        reference = self._reference_energy
        drift = abs(kinetic + potential - reference) \
            / max(abs(reference), 1e-9)
        if drift <= ENERGY_PROJECTION_DEADBAND:
            return
        target_kinetic = reference - potential
        if kinetic <= 1e-12 or target_kinetic <= 0:
            return
        alpha = math.sqrt(target_kinetic / kinetic)
        # Clamp rather than skip: partial correction at the cap.
        alpha = min(max(alpha, 1.0 - ENERGY_PROJECTION_MAX_ALPHA_DEV),
                    1.0 + ENERGY_PROJECTION_MAX_ALPHA_DEV)
        for i in range(self.count):
            self._state[4 * i + 2] *= alpha
            self._state[4 * i + 3] *= alpha

    def update(self):
        # One fixed RK4 step of DT on the Cartesian state, then
        # deadband projection. No adaptive splitting: bounded
        # Cartesian accelerations make the app timestep resolve
        # even deep link collapses (see constants above).
        if self._state is None or self._polar_changed():
            self._sync_from_polar()
        if self._reference_energy is None:
            kinetic, spring, gravity = self._energy_parts(self._state)
            self._reference_energy = kinetic + spring + gravity
            self.initial_energy = self._reference_energy
        s = self._state
        k1 = self.derivatives(s)
        k2 = self.derivatives([a + DT / 2 * b for a, b in zip(s, k1)])
        k3 = self.derivatives([a + DT / 2 * b for a, b in zip(s, k2)])
        k4 = self.derivatives([a + DT * b for a, b in zip(s, k3)])
        self._state = [a + DT / 6 * (b + 2 * c + 2 * d + e)
                       for a, b, c, d, e in zip(s, k1, k2, k3, k4)]
        self._project_energy()
        self._sync_to_polar()
        self.total_energy = self.compute_energy()

    def compute_energy(self):
        """[total, kinetic, spring, gravitational], unit mass each."""
        if self._state is not None and not self._polar_changed():
            kinetic, spring, gravity = self._energy_parts(self._state)
        else:
            # Not yet synced (constructor / externally configured):
            # accumulate from polar config/velocity as before.
            velocity_x = velocity_y = depth = 0.0
            kinetic = spring = gravity = 0.0
            for p in self.pendulums:
                length, angle = p.get_length(), p.config[1]
                velocity_x += p.velocity[0] * math.sin(angle) \
                    + length * p.velocity[1] * math.cos(angle)
                velocity_y += p.velocity[0] * math.cos(angle) \
                    - length * p.velocity[1] * math.sin(angle)
                depth += length * math.cos(angle)
                kinetic += 0.5 * (velocity_x**2 + velocity_y**2)
                spring += 0.5 * SPRING * (length - SPRING_NAT_LEN)**2
                gravity += -GRAVITY * depth
        return [kinetic + spring + gravity, kinetic, spring, gravity]

    def draw_hud(self, screen, paused=False):
        if font is None or not debug_visible():
            return
        total, kinetic, spring, gravity = self.total_energy
        drift = abs(total - self.initial_energy) \
            / max(abs(self.initial_energy), 1e-9)
        lines = [
            (f"spring pendulum   N = {self.count}"
             + ("   PAUSED" if paused else ""), HUD_COLOR),
            (f"E {total:,.0f}   KE {kinetic:,.0f}   "
             f"spring {spring:,.0f}   grav {gravity:,.0f}", HUD_COLOR),
            (f"energy drift {drift:.1e}   "
             f"palette {PALETTES[palette_index][0]}", HUD_DIM_COLOR),
        ]
        for i, (text, color) in enumerate(lines):
            screen.blit(font.render(text, True, color),
                        (18, 16 + i * 20))
        hint = ("1-5 chain · Shift+1-5 trails · T all trails · "
                "C palette · Space pause · P pendulum · D debug · R reset · Esc quit")
        surface = font.render(hint, True, HUD_DIM_COLOR)
        screen.blit(surface, (18, HEIGHT - 30))

def main():
    global WIDTH, HEIGHT, screen, clock, font, \
        show_pendulum, show_debug, DT, TOP_PIVOT_DEPTH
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
    paused = False
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_p:
                    show_pendulum = not show_pendulum
                elif event.key == pygame.K_d:
                    show_debug = not show_debug
                elif event.key == pygame.K_c:
                    cycle_palette()
                elif event.key == pygame.K_t:
                    if not toggle_all_trails():
                        playground.clear_trails()
                elif event.key == pygame.K_r:
                    playground = Playground(playground.count)
                elif pygame.K_1 <= event.key <= pygame.K_5:
                    index = event.key - pygame.K_1
                    if event.mod & pygame.KMOD_SHIFT:
                        if index < playground.count \
                                and not toggle_trail(index):
                            playground.trails[index].clear()
                    else:
                        playground = Playground(index + 1)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if not toggle_all_trails():
                    playground.clear_trails()
        screen.fill(BACKGROUND_COLOR)
        playground.draw(screen, paused=paused)
        playground.draw_hud(screen, paused=paused)
        if not paused:
            for _ in range(25):
                playground.update()
            playground.update_trail()
        DT = clock.tick(2000) * TIME_SCALE / 1000
        # flip() the display to put your work on screen
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
