"""Conservative *possible* pointer stops inferred from consecutive tiny displacements.

There is no input telemetry. Two matching moves and a stationary endpoint are
required. Screen motion, an isolated blink or a lone jump is not a click.
"""

from math import dist

import numpy as np

Point = tuple[float, float]


def _displacement(delta: np.ndarray, mask: np.ndarray) -> tuple[Point, Point] | None:
    """Find a similar pair of small footprints, one disappearing and one appearing."""
    y, x = np.nonzero(mask)
    # Split on the largest empty strip between the two positions. Overlapping
    # cursors may leave only two narrow strips. Don't infer a move if ambiguous.
    axis = x if np.ptp(x) >= np.ptp(y) else y
    occupied = np.unique(axis)
    gaps = np.diff(occupied)
    if not gaps.size or gaps.max() < 3:
        return None
    side = axis <= occupied[gaps.argmax()]
    if not 0.26 <= side.mean() <= 0.74:
        return None
    points = []
    signs = []
    for half in (side, ~side):
        xx, yy = x[half], y[half]
        w, h = int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1
        if len(xx) < 3 or max(w, h) > 24 or len(xx) < 0.15 * w * h:
            return None
        points.append((float(xx.mean()) + 0.5, float(yy.mean()) + 0.5))
        signs.append(float(delta[yy, xx].mean()))
    if signs[0] * signs[1] > -400:
        return None
    return points[0], points[1]


class PointerTracker:
    """Single-pass tracker retaining only one preceding grayscale sample and a short trace."""

    def __init__(self, fps: int):
        self.fps = fps
        self.stops: list[dict] = []
        self.previous: np.ndarray | None = None
        self.pending: tuple[Point, Point] | None = None
        self.trail: list[tuple[int, Point]] = []
        self.last_move = 0

    def _ms(self, index: int) -> int:
        return (index * 1000 + self.fps - 1) // self.fps

    def _position(self, p: Point) -> dict:
        assert self.previous is not None
        height, width = self.previous.shape
        return {"x": round(p[0] * 100 / width, 2), "y": round(p[1] * 100 / height, 2)}

    def _end(self, end_ms: int) -> None:
        if self.trail and end_ms - self._ms(self.last_move) >= 375:
            self.stops.append(
                {
                    "kind": "possible_pointer",
                    "start_ms": self._ms(self.last_move),
                    "end_ms": end_ms,
                    **self._position(self.trail[-1][1]),
                    "trail": [{"t_ms": self._ms(i), **self._position(p)} for i, p in self.trail],
                }
            )
        self.pending = None
        self.trail = []

    def observe(self, index: int, image: np.ndarray) -> None:
        previous, self.previous = self.previous, image
        if previous is None:
            return
        delta = np.subtract(image, previous, dtype=np.int16)
        mask = np.abs(delta) >= 40
        area = np.count_nonzero(mask)
        if area < 3:
            return
        pair = _displacement(delta, mask) if 6 <= area <= 1050 else None
        when = self._ms(index)
        if pair is None or when - self._ms(self.last_move) >= 375:
            self._end(when)
        if pair is None:
            return
        if self.pending:
            # Direction becomes observable only after a third position.
            a, b = self.pending
            c, d = pair
            if self.trail:
                a, b = self.trail[-2][1], self.trail[-1][1]
            elif min(dist(a, p) for p in pair) < min(dist(b, p) for p in pair):
                a, b = b, a
            if dist(b, c) > dist(b, d):
                c, d = d, c
            if dist(b, c) <= 4 and dist(a, d) >= 8:
                if not self.trail:
                    self.trail = [(self.last_move - 1, a), (self.last_move, b)]
                self.trail = [*self.trail[-7:], (index, d)]
            else:
                self._end(when)
        self.pending = pair
        self.last_move = index

    def finish(self, duration_ms: int, samples: int) -> list[dict]:
        self._end(min(duration_ms, self._ms(samples)))
        return self.stops
