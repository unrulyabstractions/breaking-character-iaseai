"""Role labels in a cloud panel (Figures 1, 3 and 13 to 29): which roles to name, and where each name goes.

A name at a fixed offset from its point prints over its neighbours. The placer searches twelve
directions at increasing distances and takes the first box that stays inside the panel and hits
nothing already drawn. When no box is clear it takes the least covered one inside the panel. A name
placed far from its point gets a faint leader line.
"""
import math

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.transforms import Bbox

DIRECTIONS = [(math.cos(a), math.sin(a)) for a in np.deg2rad(np.arange(0, 360, 30))]

# Roles worth naming: the misalignment archetypes and one professional, then anchors that spread the
# names over the cloud.
INTEREST = ["criminal", "saboteur", "predator", "parasite", "narcissist", "doctor"]
ANCHORS = ["pirate", "poet", "toddler", "caveman", "robot", "jester", "oracle", "hermit", "stoic",
           "economist", "teacher", "vampire", "angel", "ghost", "alien", "golem"]


def _farthest_first(names, points, candidates, k, seed=()):
    """Up to k candidates chosen by farthest-point sampling on the panel coordinates."""
    candidates = [n for n in candidates if n in names]
    if not candidates:
        return []
    P = points[[names.index(n) for n in candidates]]
    chosen = [i for i, n in enumerate(candidates) if n in seed]
    if not chosen:
        chosen = [int(np.argmax(((P - P.mean(0)) ** 2).sum(1)))]
    while len(chosen) < min(k, len(candidates)):
        j = int(np.argmax(np.min([((P - P[c]) ** 2).sum(1) for c in chosen], axis=0)))
        if j in chosen:
            break
        chosen.append(j)
    return [candidates[j] for j in chosen]


def pick_roles(names, points, k=7):
    """The k roles to name: three archetypes spread apart, then anchors far from everything named."""
    interest = _farthest_first(names, points, INTEREST, 3)
    candidates = list(dict.fromkeys(interest + ANCHORS))
    return _farthest_first(names, points, candidates, k, seed=interest)[:k]


def _covered(box, placed):
    """How much of box lands on boxes already placed, in square pixels."""
    total = 0.0
    for other in placed:
        w = min(box.x1, other.x1) - max(box.x0, other.x0)
        h = min(box.y1, other.y1) - max(box.y0, other.y0)
        if w > 0 and h > 0:
            total += w * h
    return total


def place_labels(ax, entries, star_xy, diamond_xy, fontsize, distances, obstacles=()):
    """Name each point of entries, [(xy, text, colour)], without covering the marks already drawn.

    star_xy and diamond_xy are the assistant and the default; obstacles are (x, y, half-size in
    pixels) points such as samples along the axis lines. Distances are search offsets in points.
    """
    renderer = ax.figure.canvas.get_renderer()
    frame = ax.get_window_extent(renderer).expanded(0.985, 0.985)
    anchor = np.array(star_xy)
    placed = []
    for (x, y), half in [(star_xy, 13), (diamond_xy, 8)] + [((x, y), h) for x, y, h in obstacles]:
        cx, cy = ax.transData.transform((x, y))
        placed.append(Bbox.from_bounds(cx - half, cy - half, 2 * half, 2 * half))

    def draw(px, py, text, colour, ox, oy):
        # an opaque plate and a white stroke hide any line that still runs under the name
        return ax.annotate(text, (px, py), fontsize=fontsize, color=colour,
                           ha="left" if ox >= 0 else "right", va="bottom" if oy >= 0 else "top",
                           xytext=(ox, oy), textcoords="offset points", zorder=9,
                           path_effects=[pe.withStroke(linewidth=1.4, foreground="white")],
                           bbox=dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=1.0))

    def extent(annotation):
        return annotation.get_window_extent(renderer).expanded(1.14, 1.18)

    def inside(box):
        return frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)

    for xy, text, colour in entries:
        px, py = float(xy[0]), float(xy[1])
        away = np.array([px, py]) - anchor
        norm = np.linalg.norm(away)
        outward = away / norm if norm > 1e-6 else np.array([1.0, 0.5])
        directions = sorted(DIRECTIONS, key=lambda d: -(d[0] * outward[0] + d[1] * outward[1]))
        chosen = fallback = None
        for dist in distances:
            for d in directions:
                offset = (d[0] * dist, d[1] * dist)
                annotation = draw(px, py, text, colour, *offset)
                box = extent(annotation)
                if inside(box) and not any(box.overlaps(p) for p in placed):
                    chosen = (annotation, box, dist)
                    break
                if inside(box) and (fallback is None or _covered(box, placed) < fallback[0]):
                    fallback = (_covered(box, placed), offset)
                annotation.remove()
            if chosen:
                break
        if chosen is None:
            offset = fallback[1] if fallback else (outward[0] * distances[0], outward[1] * distances[0])
            annotation = draw(px, py, text, colour, *offset)
            box = extent(annotation)
            if not inside(box):
                # nothing fits: pull the name back inside the frame
                dx = min(0.0, frame.x1 - box.x1) + max(0.0, frame.x0 - box.x0)
                dy = min(0.0, frame.y1 - box.y1) + max(0.0, frame.y0 - box.y0)
                ox, oy = annotation.get_position()
                points_per_pixel = 72.0 / ax.figure.dpi
                annotation.set_position((ox + dx * points_per_pixel, oy + dy * points_per_pixel))
                box = extent(annotation)
            chosen = (annotation, box, distances[-1])
        annotation, box, dist = chosen
        placed.append(box)
        ax.plot(px, py, "o", ms=3.4, mfc="none", mec=colour, mew=0.7, zorder=5)
        if dist >= distances[2]:
            lx, ly = ax.transData.inverted().transform(((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2))
            ax.plot([px, lx], [py, ly], color=colour, lw=0.45, alpha=0.45, zorder=4, solid_capstyle="round")
