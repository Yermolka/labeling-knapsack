"""Динамическое программирование для задачи о рюкзаке 0/1."""

from problem import validate


def bellman(minutes, values, budget):
    """Индексы в Python начинаются с нуля. Возвращаем выбранные индексы и таблицу."""
    validate(minutes, values, budget)
    n = len(minutes)
    # F[i][b] — максимум на партиях от i до конца за b минут.
    # Когда партий больше нет, выигрыш равен нулю.
    F = [[0] * (budget + 1) for _ in range(n + 1)]
    for i in reversed(range(n)):
        t, v = minutes[i], values[i]
        for b in range(budget + 1):
            skip = F[i + 1][b]
            if t > b:
                F[i][b] = skip
            else:
                take = v + F[i + 1][b - t]
                F[i][b] = max(skip, take)

    # Восстанавливаем один из лучших планов. При равенстве пропускаем.
    plan = []
    b = budget
    for i in range(n):
        if F[i][b] > F[i + 1][b]:
            plan.append(i)
            b -= minutes[i]
    return plan, F


def greedy(minutes, values, budget, by_rate=True):
    """Берём каждую помещающуюся партию по убыванию v/t или в исходном порядке."""
    validate(minutes, values, budget)
    order = list(range(len(minutes)))
    if by_rate:
        order.sort(key=lambda i: values[i] / minutes[i], reverse=True)
    plan = []
    for i in order:
        if minutes[i] <= budget:
            plan.append(i)
            budget -= minutes[i]
    return plan


def fractional_bound(minutes, values, budget):
    """Верхняя граница. В ослабленной задаче последнюю партию можно взять частично."""
    validate(minutes, values, budget)
    order = sorted(range(len(minutes)), key=lambda i: values[i] / minutes[i], reverse=True)
    value = 0
    for i in order:
        used = min(budget, minutes[i])
        value += values[i] * used / minutes[i]
        budget -= used
        if budget == 0:
            break
    return value
