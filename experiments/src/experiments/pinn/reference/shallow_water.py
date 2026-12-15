"""Точные решения и консервативные величины для мелкой воды."""

from dataclasses import dataclass, field

import numpy as np


def velocity(q):
    return q[..., 1] / q[..., 0]


def flux(q, gravity):
    h, m = np.moveaxis(q, -1, 0)
    return np.stack((m, m * velocity(q) + gravity * h**2 / 2), axis=-1)


def invariants(q, edges, gravity):
    h, m = np.moveaxis(q, -1, 0)
    energy = m**2 / (2 * h) + gravity * h**2 / 2
    return np.sum(np.stack((h, m, energy), axis=-1) * np.diff(edges)[:, None], axis=-2)


@dataclass(frozen=True)
class DamBreak:
    gravity: float
    position: float
    left_depth: float
    right_depth: float
    middle_depth: float = field(init=False)
    middle_velocity: float = field(init=False)
    speeds: tuple[float, float, float] = field(init=False)

    def __post_init__(self):
        from scipy.optimize import brentq

        g, left, right = self.gravity, self.left_depth, self.right_depth
        if not g > 0 or not left > right > 0:
            raise ValueError("dam break requires g > 0 and h_left > h_right > 0")
        c_left = np.sqrt(g * left)

        def balance(h):
            return 2 * (c_left - np.sqrt(g * h)) - (h - right) * np.sqrt(
                g / 2 * (1 / h + 1 / right)
            )

        middle = brentq(balance, right, left, xtol=1e-14)
        c_middle = np.sqrt(g * middle)
        v = 2 * (c_left - c_middle)
        object.__setattr__(self, "middle_depth", middle)
        object.__setattr__(self, "middle_velocity", v)
        object.__setattr__(self, "speeds", (-c_left, v - c_middle, middle * v / (middle - right)))

    def boundary_arrival(self, left, right):
        head, _, shock = self.speeds
        return min((self.position - left) / -head, (right - self.position) / shock)

    def fronts(self, t):
        return self.position + t * np.asarray(self.speeds)

    def __call__(self, t, x):
        tau = np.divide(x - self.position, t, out=np.zeros_like(x), where=t > 0)
        head, tail, shock = self.speeds
        h = np.select(
            [tau < head, tau < tail, tau < shock],
            [self.left_depth, (-2 * head - tau) ** 2 / (9 * self.gravity), self.middle_depth],
            default=self.right_depth,
        )
        v = np.select(
            [tau < head, tau < tail, tau < shock], [0, 2 / 3 * (tau - head), self.middle_velocity]
        )
        h = np.where(t == 0, np.where(x < self.position, self.left_depth, self.right_depth), h)
        return np.stack((h, np.where(t == 0, 0, h * v)), axis=-1)


def stationary_jump(left, right, gravity):
    """Проверяет RH, условие Лакса и поток энергии заданных состояний."""
    states = np.asarray([left, right], dtype=float)
    h, m = states.T
    if not np.isfinite(states).all() or np.any(h <= 0) or gravity <= 0:
        raise ValueError("hydraulic jump requires positive depths and gravity")
    f = flux(states, gravity)
    if not np.allclose(f[0], f[1], rtol=64 * np.finfo(float).eps, atol=0):
        raise ValueError("configured hydraulic jump fails stationary Rankine–Hugoniot")
    v = m / h
    froude = v / np.sqrt(gravity * h)
    psi = v * (h * v**2 / 2 + gravity * h**2)
    if not (froude[0] > 1 > froude[1] > 0 and psi[1] <= psi[0]):
        raise ValueError("configured jump is not an entropy-admissible stationary 1-shock")
    return froude, float(psi[1] - psi[0])
