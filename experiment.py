"""Запуск всех серий командой python3 experiment.py."""

import csv
import json
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from method import bellman, fractional_bound, greedy
from problem import BUDGET, FRAMES, SEED, make_data, totals


def brute_force(minutes, values, budget):
    best = 0
    for choices in product((0, 1), repeat=len(minutes)):
        plan = [i for i, take in enumerate(choices) if take]
        cost, reward = totals(plan, minutes, values)
        if cost <= budget:
            best = max(best, reward)
    return best


def compare(minutes, values, budget):
    optimal, F = bellman(minutes, values, budget)
    row = {"budget": budget, "upper": fractional_bound(minutes, values, budget)}
    for name, plan in [("optimal", optimal), ("greedy", greedy(minutes, values, budget)),
                       ("queue", greedy(minutes, values, budget, by_rate=False))]:
        used, score = totals(plan, minutes, values)
        assert len(set(plan)) == len(plan)
        assert used <= budget and score <= F[0][budget] <= row["upper"] + 1e-9
        row[name] = dict(count=len(plan), minutes=used, score=score,
                         ids=sorted(i+1 for i in plan))
    assert row["optimal"]["score"] == F[0][budget]
    return row


def many_instances():
    # До генерации фиксируем 100 дополнительных наборов при том же бюджете.
    gaps = []
    for seed in range(1000, 1100):
        result = compare(*make_data(seed=seed), BUDGET)
        gaps.append(result["optimal"]["score"] - result["greedy"]["score"])
    return dict(wins=sum(x > 0 for x in gaps), ties=gaps.count(0),
                mean_gap=sum(gaps)/len(gaps), max_gap=max(gaps))


def scaling(minutes, values):
    rows = []
    for n in (4, 8, 12, 16):
        t, v = minutes[:n], values[:n]
        # Для малых задач берём половину суммарной длительности.
        b = sum(t) // 2
        times = []
        for method in (bellman, brute_force):
            samples = []
            for _ in range(5):
                start = perf_counter()
                result = method(t, v, b)
                samples.append(1000 * (perf_counter() - start))
            times.append(median(samples))
            if method == bellman:
                target = result[1][0][b]
            else:
                assert target == result
        rows.append(dict(n=n, budget=b, score=target, states=(n+1)*(b+1),
                         subsets=2**n, dp_ms=times[0], brute_ms=times[1]))
    return rows


def simulate(row, values):
    # Случайные результаты не участвуют в выборе плана.
    rng = np.random.default_rng(2026)
    errors = rng.binomial(FRAMES, np.array(values)/FRAMES, size=(10000, len(values)))
    result = {}
    for method in ("optimal", "greedy", "queue"):
        columns = np.array(row[method]["ids"]) - 1
        found = errors[:, columns].sum(axis=1)
        result[method] = dict(mean=float(found.mean()), std=float(found.std()))
    return result


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.3, 2.45))
    b = [row["budget"] for row in rows]
    # Разницу между жадным методом и оптимумом см. в metrics.json.
    for key, name, style in [("optimal", "Метод Беллмана", "-o"),
                             ("queue", "В исходном порядке", "--s")]:
        ax.plot(b, [row[key]["score"] for row in rows], style, label=name,
                color="black", markerfacecolor="white", markersize=4, lw=1.1)
    ax.set_xlabel("Время на проверку, мин")
    ax.set_ylabel("Ожидается находок, кадры")
    ax.set_xticks(b)
    ax.set_yticks(range(0, 181, 30))
    ax.set_ylim(0, 185)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout(pad=0.25)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def run():
    t, v = make_data()
    base = compare(t, v, BUDGET)
    rows = [compare(t, v, b) for b in range(30, 241, 30)]
    result = dict(seed=SEED, main=base, series=rows, repeated=many_instances(),
                  scaling=scaling(t, v), simulation=simulate(base, v),
                  toy=compare([6, 5, 5], [8, 6, 6], 10))
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    with (out / "plan.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Партия", "Минуты", "Риск в процентах", "Ожидается ошибочных кадров", "Выбрана"])
        for i in range(len(t)):
            writer.writerow([i+1, t[i], round(100*v[i]/FRAMES), v[i],
                             int(i+1 in base["optimal"]["ids"])])
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot(rows, out / "budget.png")
    print("Бюджет в минутах:", BUDGET)
    print("Выбраны партии:", base["optimal"]["ids"])
    for key, name in [("optimal", "Беллман"), ("greedy", "Жадный"), ("queue", "По порядку")]:
        print(f"{name}: {base[key]['minutes']} мин, ожидается {base[key]['score']} ошибочных кадров")
    print("В 100 дополнительных задачах Беллман строго лучше жадного в",
          result["repeated"]["wins"], "случаях.")


if __name__ == "__main__":
    run()
