"""Глобальная минимизация Хопфа — Лакса для невязкого Бюргерса."""

import math

import numpy as np

TIE_TOL = 16 * np.finfo(np.float64).eps


def sine_turning_points(t, left, right, amplitude, wavenumber, phase):
    """Все точки, разделяющие интервалы монотонности G."""
    scale = t * amplitude * wavenumber
    if abs(scale) < 1:
        return []
    low_angle, high_angle = sorted((wavenumber * left + phase, wavenumber * right + phase))
    angle = math.acos(-1 / scale)
    points = set()
    for signed in (-angle, angle):
        first = math.ceil((low_angle - signed) / math.tau)
        last = math.floor((high_angle - signed) / math.tau)
        for n in range(first, last + 1):
            point = (signed + n * math.tau - phase) / wavenumber
            if left < point < right:
                points.add(point)
    return sorted(points)


def sine_candidates(t, x, amplitude, wavenumber, phase=0.0, offset=0.0):
    from scipy.optimize import brentq

    left, right = x - t * (offset + abs(amplitude)), x - t * (offset - abs(amplitude))

    def g(y):
        return (y - x) + t * (amplitude * math.sin(wavenumber * y + phase) + offset)

    bounds = [left, *sine_turning_points(t, left, right, amplitude, wavenumber, phase), right]
    roots = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        fa, fb = g(a), g(b)
        if fa * fb < 0:
            roots.append(brentq(g, a, b, xtol=1e-14, rtol=4 * np.finfo(float).eps))
    # Включает касательные корни, лежащие на границах участков.
    return np.asarray(bounds + roots)


def burgers_sine(t, x, amplitude, wavenumber, phase=0.0, offset=0.0):
    if amplitude == 0 or wavenumber == 0:
        return np.full_like(x, offset + amplitude * np.sin(phase))
    result = np.empty_like(x)
    for i, (time, point) in enumerate(zip(t.flat, x.flat, strict=True)):
        foot = point
        if time > 0:
            candidates = sine_candidates(time, point, amplitude, wavenumber, phase, offset)
            delta = candidates - point
            # Разность первообразных относительно x устраняет общую константу.
            angle = wavenumber * point + phase
            integral = (
                2
                * amplitude
                / wavenumber
                * np.sin(angle + wavenumber * delta / 2)
                * np.sin(wavenumber * delta / 2)
                + offset * delta
            )
            costs = integral + delta * (delta / (2 * time))
            tolerance = TIE_TOL * np.max(np.abs(costs))
            foot = np.max(candidates[costs <= np.min(costs) + tolerance])
        result.flat[i] = amplitude * math.sin(wavenumber * foot + phase) + offset
    return result


class PiecewiseAffine:
    """Кусочно-линейный профиль с непрерывной первообразной."""

    def __init__(self, edges, slopes, intercepts, *, periodic=False):
        self.edges, self.slopes, self.intercepts = (
            np.asarray(values, dtype=np.float64) for values in (edges, slopes, intercepts)
        )
        if len(self.edges) != len(self.slopes) + 1 or self.slopes.shape != self.intercepts.shape:
            raise ValueError("expected one slope and intercept per interval")
        if not np.all(np.diff(self.edges) > 0):
            raise ValueError("interval edges must be strictly increasing")
        self.period = self.edges[-1] - self.edges[0] if periodic else None
        if periodic and not np.isfinite(self.period):
            raise ValueError("periodic profile requires finite edges")
        if not periodic and (
            self.edges[0] != -np.inf
            or self.edges[-1] != np.inf
            or self.slopes[0] != 0
            or self.slopes[-1] != 0
        ):
            raise ValueError("nonperiodic profile must cover R with constant exterior states")
        cuts = self.edges[1:-1]
        increments = -np.diff(self.slopes) * cuts**2 / 2 - np.diff(self.intercepts) * cuts
        self.constants = np.r_[0.0, np.cumsum(increments)]
        values = [*self.intercepts[[0, -1]]] if not periodic else []
        for j, (a, b) in enumerate(zip(self.slopes, self.intercepts, strict=True)):
            values.extend(a * e + b for e in self.edges[j : j + 2] if np.isfinite(e))
        self.minimum, self.maximum = min(values), max(values)
        self.mass = (
            self._polynomial(self.edges[-1], -1) - self._polynomial(self.edges[0], 0)
            if periodic
            else 0.0
        )

    def _location(self, x):
        shift = np.floor((x - self.edges[0]) / self.period) if self.period is not None else 0
        local = x - shift * self.period if self.period is not None else x
        index = np.searchsorted(self.edges[1:-1], local, side="right")
        return local, index, shift

    def _polynomial(self, x, index):
        return (self.slopes[index] * x / 2 + self.intercepts[index]) * x + self.constants[index]

    def primitive(self, x):
        local, index, shift = self._location(np.asarray(x))
        return self._polynomial(local, index) + shift * self.mass

    def __call__(self, t, x):
        local, index, _ = self._location(x)
        result = self.slopes[index] * local + self.intercepts[index]
        positive = t > 0
        if not np.any(positive):
            return result
        t, x = t[positive], x[positive]
        lower, upper = x - t * self.maximum, x - t * self.minimum
        best, foot, value = np.full_like(x, np.inf), np.full_like(x, -np.inf), np.zeros_like(x)
        base_cost = self.primitive(x)
        if self.period is None:
            copies = (0,)
        else:
            first = math.floor((float(lower.min()) - self.edges[0]) / self.period)
            last = math.floor((float(upper.max()) - self.edges[0]) / self.period)
            copies = range(first, last + 1)
        for copy in copies:
            shift = copy * (self.period or 0.0)
            for j, (a, b) in enumerate(zip(self.slopes, self.intercepts, strict=True)):
                lo = np.maximum(lower, self.edges[j] + shift)
                hi = np.minimum(upper, self.edges[j + 1] + shift)
                convex = 1 + t * a > 0
                stationary = np.divide(
                    x - shift - t * b,
                    1 + t * a,
                    out=np.zeros_like(x),
                    where=convex,
                )
                candidate = np.clip(stationary + shift, lo, hi)
                for y in (np.where(convex, candidate, lo), hi):
                    delta = y - x
                    cost = self._polynomial(y - shift, j) + copy * self.mass - base_cost
                    cost += delta * (delta / (2 * t))
                    tolerance = TIE_TOL * np.maximum(
                        np.abs(cost), np.where(np.isfinite(best), abs(best), 0)
                    )
                    tied = np.abs(cost - best) <= tolerance
                    better = (lo <= hi) & ((cost < best - tolerance) | (tied & (y > foot)))
                    stationary_solution = convex & (y == stationary + shift)
                    u = np.where(stationary_solution, a * (y - shift) + b, -delta / t)
                    best = np.where(better, cost, best)
                    foot = np.where(better, y, foot)
                    value = np.where(better, u, value)
        result[positive] = value
        return result
