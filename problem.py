"""Партия — 50 кадров. Входные оценки заданы до выбора плана."""

from numbers import Integral, Real
from math import isfinite

import numpy as np


N, BUDGET, SEED = 40, 120, 42
FRAMES = 50


def make_data(n=N, seed=SEED):
    rng = np.random.default_rng(seed)
    minutes = rng.integers(5, 26, n).tolist()
    values = rng.integers(2, 13, n).tolist()  # v = 50p, ожидаемое число ошибочных кадров
    return minutes, values


def validate(minutes, values, budget):
    if not isinstance(budget, Integral) or budget < 0:
        raise ValueError("Бюджет должен быть целым неотрицательным числом минут")
    if len(minutes) != len(values):
        raise ValueError("У каждой партии должны быть заданы время и ожидаемая польза")
    if not all(isinstance(t, Integral) and t > 0 for t in minutes):
        raise ValueError("Длительности должны быть целыми положительными числами минут")
    if not all(isinstance(v, Real) and isfinite(v) and 0 <= v <= FRAMES for v in values):
        raise ValueError("Ожидаемое число ошибочных кадров должно быть от 0 до 50")


def totals(plan, minutes, values):
    return sum(minutes[i] for i in plan), sum(values[i] for i in plan)
