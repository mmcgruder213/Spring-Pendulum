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

    def get_vector(self):
        return np.array([-SPRING*(self.get_length() - SPRING_NAT_LEN), -GRAVITY, -AIR_RES * self.velocity[0]**2, -AIR_RES * (self.get_length() * self.velocity[1])**2]).T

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

    def compute_transform(self, i, j):
        return np.array([[np.cos(self.pendulums[j].config[1] - self.pendulums[i].config[1]), -(self.count - i) * np.cos(self.pendulums[i].config[1]), np.sign(self.pendulums[i].velocity[0]), 0],
                         [np.sin(self.pendulums[j].config[1] - self.pendulums[i].config[1]), (self.count - i) * np.sin(self.pendulums[i].config[1]), 0, np.sign(self.pendulums[i].velocity[1])]])
    
    def compute_correction(self, i):
        pend = self.pendulums[i]
        return np.array([pend.get_length()*(pend.velocity[1]**2), -2 * pend.velocity[0] * pend.velocity[1]]).T
    
    def get_accel(self, i):
        #Use 4th order Runge-Kutta to update velocity
        current_vector = self.pendulums[i].get_vector()
        if i == 0:
            if self.count > 1:
                below_vector = self.pendulums[i+1].get_vector()
                accel1 = self.compute_transform(i, i) @ current_vector - self.compute_transform(i, i + 1) @ below_vector
            else:
                accel1 = self.compute_transform(i, i) @ current_vector
        elif i < self.count-1:
            below_vector, above_vector = self.pendulums[i+1].get_vector(), self.pendulums[i-1].get_vector()
            accel1 = -self.compute_transform(i, i-1) @ above_vector + 2 * self.compute_transform(i, i) @ current_vector - self.compute_transform(i, i + 1) @ below_vector
        else:
            above_vector = self.pendulums[i-1].get_vector()
            accel1 = -self.compute_transform(i, i-1) @ above_vector + 2 * self.compute_transform(i, i) @ current_vector
        accel1 = accel1 + self.compute_correction(i)
        accel1 = accel1.T
        accel1[1] = accel1[1] / self.pendulums[i].get_length()
        return accel1
        
    def rotation(self, i):
        L = self.pendulums[i].get_length()
        return np.array([[math.sin(self.pendulums[i].config[1]), math.cos(self.pendulums[i].config[1])], [L * math.cos(self.pendulums[i].config[1]), -L * math.sin(self.pendulums[i].config[1])]])   

    def update(self):
        self.total_energy = np.array([0.0,0.0,0.0,0.0])
        new_configs = []
        for i in range(self.count):
            y = np.array([self.pendulums[i].config[0], self.pendulums[i].config[1], self.pendulums[i].velocity[0], self.pendulums[i].velocity[1]])
            derivatives = np.hstack((y[2:4], self.get_accel(i)))
            k1 = DT * derivatives
            y += k1/2
            self.pendulums[i].config[0], self.pendulums[i].config[1], self.pendulums[i].velocity[0], self.pendulums[i].velocity[1] = y

            y = np.array([self.pendulums[i].config[0], self.pendulums[i].config[1], self.pendulums[i].velocity[0], self.pendulums[i].velocity[1]])
            derivatives = np.hstack((y[2:4], self.get_accel(i)))
            k2 = DT * derivatives
            y += k2/2 - k1/2
            self.pendulums[i].config[0], self.pendulums[i].config[1], self.pendulums[i].velocity[0], self.pendulums[i].velocity[1] = y

            y = np.array([self.pendulums[i].config[0], self.pendulums[i].config[1], self.pendulums[i].velocity[0], self.pendulums[i].velocity[1]])
            derivatives = np.hstack((y[2:4], self.get_accel(i)))
            k3 = DT * derivatives
            y += k3 - k2/2
            self.pendulums[i].config[0], self.pendulums[i].config[1], self.pendulums[i].velocity[0], self.pendulums[i].velocity[1] = y

            y = np.array([self.pendulums[i].config[0], self.pendulums[i].config[1], self.pendulums[i].velocity[0], self.pendulums[i].velocity[1]])
            derivatives = np.hstack((y[2:4], self.get_accel(i)))
            k4 = DT * derivatives

            y -= k3
            self.pendulums[i].config[0], self.pendulums[i].config[1], self.pendulums[i].velocity[0], self.pendulums[i].velocity[1] = y
            y_new = y + (k1 + 2*k2 + 2*k3 + k4)/6
            y_new[2] = max(-MAX_LENGTH_VEL, min(MAX_LENGTH_VEL, y_new[2]))
            y_new[3] = max(-MAX_ANGLE_VEL, min(MAX_ANGLE_VEL, y_new[3])) 
            new_configs.append(y_new)
        x = np.array([0.0,0.0])
        for i in range(self.count):
            #Calculate energy
            x += x + np.array([self.pendulums[i].velocity[0], self.pendulums[i].velocity[1]]) @ self.rotation(i)
            kinetic = 0.5 * (x[0]**2 + x[1]**2)
            spring = 0.5 * SPRING * (self.pendulums[i].get_length() - SPRING_NAT_LEN)**2
            gravity = GRAVITY * (TOP_PIVOT_DEPTH-(self.pendulums[i].pivot[1] + self.pendulums[i].get_length()*math.cos(self.pendulums[i].config[1])))
            total = kinetic + spring + gravity
            self.total_energy += np.array([total, kinetic, spring, gravity])
            self.pendulums[i].config[0], self.pendulums[i].config[1], self.pendulums[i].velocity[0], self.pendulums[i].velocity[1] = new_configs[i]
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
