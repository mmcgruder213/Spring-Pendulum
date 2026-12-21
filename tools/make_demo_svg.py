"""Generate assets/demo.svg: an animated demo for the README.

Simulates a chain of three coupled spring pendulums headlessly with the
physics in pendulum.py, then emits a SMIL-animated SVG (480x360). SMIL
animation renders in GitHub README images, and unlike a GIF the SVG is
plain UTF-8 text, so it can be committed through text-only tooling.

Springs are coloured by stretch (hot pink-red compressed, violet at
natural length, electric cyan extended, same three-stop sigmoid as
Pendulum.get_spring_color), masses are circles, and the last
mass leaves a fading trail.

Run from the repo root:  python tools/make_demo_svg.py
Requires only the standard library (pendulum.py imports pygame optionally).
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pendulum

# --- Simulation setup -------------------------------------------------------
COUNT = 3
DT = 0.002            # integration step (same as the energy test)
DURATION = 6.0        # simulated seconds, looped in the SVG
FPS = 24              # sampled frames per second in the animation
# Mixed stretch/compression, staggered angles, released from rest:
# quickly chaotic, and spring lengths swing either side of the natural
# length so the stretch colouring is visible.
INITIAL = [(200.0, 0.8), (120.0, 0.3), (90.0, -0.2)]  # (length, angle)

# --- SVG layout -------------------------------------------------------------
WIDTH, HEIGHT = 480, 360
MARGIN = 24
BACKGROUND = "#0a0514"          # pendulum.BACKGROUND_COLOR
MASS_COLORS = ["#ffd60a", "#00f5a0", "#ff2e88"]  # Neon palette, first 3
MASS_RADIUS = 9
TRAIL_POINTS = 36               # frames of trail behind the last mass
COMPRESSED = (255, 45, 85)      # spring colour when compressed
NEUTRAL = (139, 61, 255)        # spring colour at natural length
EXTENDED = (0, 207, 255)        # spring colour when stretched


def simulate():
    """Return per-frame (pivot, [mass positions], [spring lengths]).

    Positions are in simulation units with the top pivot at the origin
    and y growing downward, matching pendulum.py's screen convention.
    """
    random.seed(42)  # Pendulum() randomises; we override configs below
    pendulum.DT = DT
    playground = pendulum.Playground(COUNT)
    for p, (length, angle) in zip(playground.pendulums, INITIAL):
        p.config = [length, angle]
        p.velocity = [0.0, 0.0]

    steps_per_frame = round(1.0 / (FPS * DT))
    frames = []
    for frame in range(round(DURATION * FPS) + 1):
        if frame:
            for _ in range(steps_per_frame):
                playground.update()
        x = y = 0.0
        positions, lengths = [], []
        for p in playground.pendulums:
            length, angle = p.config
            x += length * math.sin(angle)
            y += length * math.cos(angle)
            positions.append((x, y))
            lengths.append(length)
        frames.append((positions, lengths))
    return frames


def spring_color(length):
    """Three-stop stretch colour (pendulum.py's sigmoid)."""
    weight = 1.0 / (1.0 + math.exp(-pendulum.GRAD_SCALE
                                    * (length - pendulum.SPRING_NAT_LEN)))
    start, end, t = ((COMPRESSED, NEUTRAL, weight * 2) if weight < 0.5
                     else (NEUTRAL, EXTENDED, weight * 2 - 1))
    r, g, b = (round(a + (c - a) * t) for a, c in zip(start, end))
    return f"rgb({r},{g},{b})"


def animate(attribute, values):
    joined = ";".join(values)
    return (f'<animate attributeName="{attribute}" values="{joined}" '
            f'dur="{DURATION:g}s" repeatCount="indefinite" '
            f'calcMode="linear"/>')


def build_svg(frames):
    # Fit the whole trajectory (plus pivot at origin) into the viewBox.
    points = [(0.0, 0.0)] + [pos for positions, _ in frames
                             for pos in positions]
    min_x = min(p[0] for p in points)
    max_x = max(p[0] for p in points)
    min_y = min(p[1] for p in points)
    max_y = max(p[1] for p in points)
    scale = min((WIDTH - 2 * MARGIN) / (max_x - min_x),
                (HEIGHT - 2 * MARGIN) / (max_y - min_y))
    # Centre the bounding box in the viewBox.
    off_x = (WIDTH - scale * (min_x + max_x)) / 2
    off_y = (HEIGHT - scale * (min_y + max_y)) / 2

    def fmt(point):
        return (f"{off_x + scale * point[0]:.1f}",
                f"{off_y + scale * point[1]:.1f}")

    pivot = fmt((0.0, 0.0))
    # Screen coordinates per frame: [pivot, mass1, mass2, mass3].
    screen = [[pivot] + [fmt(pos) for pos in positions]
              for positions, _ in frames]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
        f'height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'role="img" aria-label="Animated chain of three coupled '
        f'spring pendulums">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{BACKGROUND}"/>',
    ]

    # Fading trail of the last mass: three polyline segments, the most
    # recent brightest. Each frame's polyline holds the previous
    # TRAIL_POINTS positions (clamped at the start).
    last = [frame[-1] for frame in screen]
    third = TRAIL_POINTS // 3
    for seg, opacity in enumerate((0.15, 0.35, 0.7)):
        lo, hi = seg * third, (seg + 1) * third
        values = []
        for i in range(len(frames)):
            pts = [last[max(0, i - k)] for k in range(hi, lo, -1)]
            values.append(" ".join(f"{x},{y}" for x, y in pts))
        parts.append(
            f'<polyline fill="none" stroke="{MASS_COLORS[-1]}" '
            f'stroke-width="2" stroke-linecap="round" '
            f'opacity="{opacity}" points="{values[0]}">'
            + animate("points", values) + "</polyline>")

    # Springs, coloured by stretch.
    for i in range(COUNT):
        colors = [spring_color(lengths[i]) for _, lengths in frames]
        parts.append(
            f'<line x1="{screen[0][i][0]}" y1="{screen[0][i][1]}" '
            f'x2="{screen[0][i + 1][0]}" y2="{screen[0][i + 1][1]}" '
            f'stroke="{colors[0]}" stroke-width="2.5" '
            f'stroke-linecap="round">'
            + animate("x1", [f[i][0] for f in screen])
            + animate("y1", [f[i][1] for f in screen])
            + animate("x2", [f[i + 1][0] for f in screen])
            + animate("y2", [f[i + 1][1] for f in screen])
            + animate("stroke", colors)
            + "</line>")

    # Pivot marker, then the masses.
    parts.append(f'<circle cx="{pivot[0]}" cy="{pivot[1]}" r="4" '
                 f'fill="#e8e8f0"/>')
    for i in range(COUNT):
        parts.append(
            f'<circle cx="{screen[0][i + 1][0]}" '
            f'cy="{screen[0][i + 1][1]}" r="{MASS_RADIUS}" '
            f'fill="{MASS_COLORS[i]}">'
            + animate("cx", [f[i + 1][0] for f in screen])
            + animate("cy", [f[i + 1][1] for f in screen])
            + "</circle>")

    parts.append("</svg>")
    return "\n".join(parts) + "\n", scale


def main():
    frames = simulate()
    svg, scale = build_svg(frames)
    out = Path(__file__).resolve().parent.parent / "assets" / "demo.svg"
    out.parent.mkdir(exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    lengths = [length for _, ls in frames for length in ls]
    print(f"wrote {out} ({len(svg.encode('utf-8')):,} bytes, "
          f"{len(frames)} frames at {FPS} fps, scale {scale:.3f})")
    print(f"spring lengths over run: {min(lengths):.0f}..{max(lengths):.0f} "
          f"(natural length {pendulum.SPRING_NAT_LEN})")


if __name__ == "__main__":
    main()
