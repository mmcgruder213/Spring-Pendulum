# Example file showing a circle moving on screen
try:
    import pygame
except ImportError:  # headless use (tests/GIF): physics needs no pygame
    pygame = None
import math
import numpy as np
import random
import colorsys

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
PENDULUM_COUNT = 1
TOP_PIVOT_DEPTH = HEIGHT/2

#Surface for drawing pendulum path (created in main())
dot_surface = None
show_dots = False
prev_dot = (0, 0)

#Color paraemters
class _Color(tuple):
    """Minimal stand-in for pygame.Color when pygame is unavailable."""
    def __new__(cls, r, g, b):
        return super().__new__(cls, (r, g, b))

    def lerp(self, other, weight):
        return _Color(*(int(a + (b - a) * weight) for a, b in zip(self, other)))

_ColorClass = pygame.Color if pygame is not None else _Color
RED = _ColorClass(255, 0, 0)
BLUE = _ColorClass(120, 120, 120)
GREEN = _ColorClass(0, 255, 0)
BACKGROUND_COLOR = _ColorClass(10, 5, 20)
COLOR_SHIFT = 199
GRAD_SCALE = .08

def random_vibrant_color():
    h = random.random()  # Random hue (0 to 1)
    s = random.uniform(0.7, 1.0)  # High saturation (avoid dullness)
    v = random.uniform(0.7, 1.0)  # High brightness (avoid darkness)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)  # Convert HSV to RGB
    return (int(r * 255), int(g * 255), int(b * 255))

def get_random_color():
        R, G, B = random_vibrant_color()
        return _ColorClass(R, G, B)

color = get_random_color()
old_color = color
class Pendulum:
    def __init__(self):
        self.pivot = [WIDTH/2, TOP_PIVOT_DEPTH]
        self.config = [.1*SPRING_NAT_LEN + 2.9*SPRING_NAT_LEN*random.random(), -np.pi + 2*np.pi*random.random()] #Length, angle
        self.velocity = [0.0, 0.0] #Length, angle (all pendulums start at rest)
        self.color_counter = 0
    
    def draw(self, screen):
        global color, old_color
        try:
            coords = (self.get_length()*math.sin(self.config[1]), self.get_length()*math.cos(self.config[1]))
        except Exception as e:
            print(self.config[1])
        self.color_counter += 1
        pivot_vector = pygame.Vector2(self.pivot[0], self.pivot[1])
        coord_vector = pygame.Vector2(self.pivot[0] + coords[0], self.pivot[1] + coords[1])
        pygame.draw.line(screen, self.get_spring_color(), pivot_vector, coord_vector)
        if self.color_counter == 1000:
            color = get_random_color()
            self.color_counter = 0
        elif self.color_counter == COLOR_SHIFT:
            old_color = color
        pygame.draw.circle(screen, (old_color).lerp(color, min(COLOR_SHIFT, self.color_counter)/COLOR_SHIFT), coord_vector, 20)
        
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
        self.total_energy = np.array([0,0,0,0])
        self.pendulums = [Pendulum() for _ in range(count)]
        for i in range(1, count):
            coords = (self.pendulums[i-1].get_length()*math.sin(self.pendulums[i-1].config[1]), self.pendulums[i-1].get_length()*math.cos(self.pendulums[i-1].config[1]))
            self.pendulums[i].pivot[0] = coords[0] + self.pendulums[i-1].pivot[0]
            self.pendulums[i].pivot[1] = coords[1] + self.pendulums[i-1].pivot[1]
        coords = (self.pendulums[self.count-1].get_length()*math.sin(self.pendulums[self.count-1].config[1]), self.pendulums[self.count-1].get_length()*math.cos(self.pendulums[self.count-1].config[1]))
        global prev_dot
        prev_dot = (coords[0] + self.pendulums[self.count-1].pivot[0], coords[1] + self.pendulums[self.count-1].pivot[1])
        

    def draw(self, screen):
        global prev_dot
        self.pendulums[0].draw(screen)
        coords = (self.pendulums[0].get_length()*math.sin(self.pendulums[0].config[1]), self.pendulums[0].get_length()*math.cos(self.pendulums[0].config[1]))
        dot_coords = pygame.Vector2(self.pendulums[0].pivot[0] + coords[0], self.pendulums[0].pivot[1] + coords[1])
        if self.count == 1 and show_dots:
                pygame.draw.line(dot_surface, "white", prev_dot, dot_coords)
        prev_dot = dot_coords if self.count == 1 else prev_dot
        for i in range(1, self.count):
            coords = (self.pendulums[i-1].get_length()*math.sin(self.pendulums[i-1].config[1]), self.pendulums[i-1].get_length()*math.cos(self.pendulums[i-1].config[1]))
            self.pendulums[i].pivot[0] = coords[0] + self.pendulums[i-1].pivot[0]
            self.pendulums[i].pivot[1] = coords[1] + self.pendulums[i-1].pivot[1]
            self.pendulums[i].draw(screen)
            coords = (self.pendulums[i].get_length()*math.sin(self.pendulums[i].config[1]), self.pendulums[i].get_length()*math.cos(self.pendulums[i].config[1]))
            dot_coords = pygame.Vector2(self.pendulums[i].pivot[0] + coords[0], self.pendulums[i].pivot[1] + coords[1])
            if i == self.count-1 and show_dots:
                pygame.draw.line(dot_surface, "white", prev_dot, dot_coords)
            prev_dot = dot_coords if i == self.count-1 else prev_dot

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

    def update(self):
        # One RK4 step of size DT on the coupled state of the whole
        # chain (all links advance together through each stage).
        state = np.array([[p.config[0], p.config[1],
                           p.velocity[0], p.velocity[1]]
                          for p in self.pendulums], dtype=float)
        k1 = DT * self.derivatives(state)
        k2 = DT * self.derivatives(state + k1 / 2)
        k3 = DT * self.derivatives(state + k2 / 2)
        k4 = DT * self.derivatives(state + k3)
        state = state + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        state[:, 2] = np.clip(state[:, 2],
                              -MAX_LENGTH_VEL, MAX_LENGTH_VEL)
        state[:, 3] = np.clip(state[:, 3],
                              -MAX_ANGLE_VEL, MAX_ANGLE_VEL)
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

    def draw_energy(self):
        #Debug info
        text_surface1 = font.render(f"Energy: {self.total_energy[0]:.2f}", True, "white")
        text_rect1 = text_surface1.get_rect(topleft=(0, 0))
        screen.blit(text_surface1, text_rect1)
        text_surface2 = font.render(f"Kinetic Energy: {self.total_energy[1]:.2f}", True, "white")
        text_rect2 = text_surface2.get_rect(topleft=(0, 30))
        screen.blit(text_surface2, text_rect2)
        text_surface3 = font.render(f"Spring Energy: {self.total_energy[2]:.2f}", True, "white")
        text_rect3 = text_surface3.get_rect(topleft=(0, 60))
        screen.blit(text_surface3, text_rect3)
        text_surface4 = font.render(f"Gravitational: {self.total_energy[3]:.2f}", True, "white")
        text_rect4 = text_surface4.get_rect(topleft=(0, 90))
        screen.blit(text_surface4, text_rect4)

def main():
    global WIDTH, HEIGHT, screen, clock, font, dot_surface, show_dots, DT, TOP_PIVOT_DEPTH
    pygame.init()
    info = pygame.display.Info()
    WIDTH = info.current_w
    HEIGHT = info.current_h
    TOP_PIVOT_DEPTH = HEIGHT / 2
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.FULLSCREEN | pygame.DOUBLEBUF)
    pygame.display.set_caption("Spring Pendulum Simulation")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 36)
    dot_surface = pygame.Surface((WIDTH, HEIGHT))
    dot_surface.fill("black")

    playground = Playground(PENDULUM_COUNT)
    running = True
    while running:
        # poll for events
        # pygame.QUIT event means the user clicked X to close your window
        for event in pygame.event.get():
            if event.type in (pygame.QUIT, pygame.KEYDOWN):
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                dot_surface.fill(BACKGROUND_COLOR)
                show_dots = not show_dots
        screen.fill(BACKGROUND_COLOR)
        if show_dots:
            screen.blit(dot_surface, (0, 0))
        playground.draw_energy()
        playground.draw(screen)
        for _ in range(25):
            playground.update()
        DT = clock.tick(2000) * TIME_SCALE / 1000
        # flip() the display to put your work on screen
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
