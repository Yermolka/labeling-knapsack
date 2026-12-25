"""Дополнительные расчёты для отчёта. Из папки проекта: python3 verification.py."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from experiment import brute_force
from method import bellman, fractional_bound
from problem import BUDGET, make_data, totals

OUT = Path(__file__).parent / "results"


def trace(t, v, B, sort_by_rate):
    """Промежуточный оптимум после каждой рассмотренной партии и время от старта."""
    times = [0]
    scores = [0]
    start = perf_counter_ns()
    order = list(reversed(range(len(t))))
    if sort_by_rate:
        order.sort(key=lambda i: v[i] / t[i], reverse=True)
    F = [[0] * (B + 1) for _ in range(len(t) + 1)]
    for k, i in enumerate(order, 1):
        for b in range(B + 1):
            skip = F[k - 1][b]
            F[k][b] = skip if b < t[i] else max(skip, v[i] + F[k - 1][b-t[i]])
        scores.append(F[k][B])
        times.append((perf_counter_ns() - start) / 1e6)
    return scores, times


def compare_orders(t, v, B):
    data = {}
    optimal = bellman(t, v, B)[1][0][B]
    for by_rate in (False, True):
        trace(t, v, B, by_rate)
        records = [trace(t, v, B, by_rate) for _ in range(101)]
        scores = records[0][0]
        times = np.median([rec[1] for rec in records], axis=0).tolist()
        assert scores == sorted(scores) and scores[-1] == optimal
        data["rate" if by_rate else "reverse"] = dict(
            scores=scores, ms=times, first=scores.index(optimal), value=optimal)
    return data


def plot_order(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family":"serif",
                         "font.serif":["Liberation Serif","Times New Roman","DejaVu Serif"],
                         "pdf.fonttype":42, "font.size":10})
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.03), sharey=True)
    for key, label, style in [("reverse", "С конца списка", "-"),
                              ("rate", "По убыванию отдачи", "--")]:
        row = data[key]
        gap = row["value"] - np.array(row["scores"])
        for ax, xx in zip(axes, [range(len(gap)), row["ms"]]):
            ax.step(xx, gap + 1, where="post", label=label, color="black", ls=style, lw=1.1)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 6, 11, 51, 106], ["0", "1", "5", "10", "50", "105"])
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(left=0)
    axes[0].set_xlabel("Обработано партий")
    axes[0].set_ylabel("Отставание, кадров")
    axes[1].set_xlabel("Время расчёта, мс")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               fontsize=9, frameon=False, borderaxespad=0)
    fig.tight_layout(pad=0.25, rect=[0, 0, 1, 0.87])
    fig.savefig(path, dpi=240)
    plt.close(fig)


def cert(t, v, B):
    """Сертификат для непрерывной релаксации. Основной метод остаётся целочисленным."""
    order = sorted(range(len(t)), key=lambda i: v[i]/t[i], reverse=True)
    t = np.array(t)
    v = np.array(v)
    u = np.zeros(len(t))
    left = B
    lam = 0.
    for i in order:
        if left < t[i]:
            lam = v[i]/t[i]
            u[i] = left/t[i]
            break
        left -= t[i]
        u[i] = 1.
    a = np.maximum(0., v - lam*t)
    d = np.maximum(0., lam*t - v)
    station = -v+lam*t+a-d
    residual = float(max(0., t@u-B, max(-u), max(u-1), -lam, max(-a), max(-d),
                         max(abs(station)), abs(lam*(B-t@u)), max(abs(a*(1-u))),
                         max(abs(d*u))))
    dual = lam*B+a.sum()
    assert abs(dual - fractional_bound(t, v, B)) < 1e-10
    return dict(lp=float(v@u), rounded=int(v@np.floor(u)), lam=float(lam), dual=float(dual),
                gap=float(abs(v@u-dual)), kkt=residual)


def perturb(t, v, B, plan):
    # Равномерная ошибка оценки вероятности в пределах одного процентного пункта.
    rng = np.random.default_rng(2027)
    loss = []
    same = 0
    overlap = []
    for _ in range(100):
        new = np.array(v)+50*rng.uniform(-0.01, 0.01, len(t))
        other, _ = bellman(t, new.tolist(), B)
        same += (other == plan)
        overlap.append(len(set(other) & set(plan)))
        loss.append(totals(plan, t, v)[1] - totals(other, t, v)[1])
    return dict(same=same, mean_overlap=float(np.mean(overlap)),
                max_loss=max(loss), mean_loss=float(np.mean(loss)))


def count_optima(t, v, B):
    """Число лучших наборов. Учитываем время как точную сумму, без двойного счёта."""
    best = {0: (0, 1)}
    for minutes, value in zip(t, v):
        nxt = best.copy()
        for used, (score, count) in best.items():
            total = used + minutes
            if total > B:
                continue
            candidate = score + value
            prev, ways = nxt.get(total, (-1, 0))
            if candidate > prev:
                nxt[total] = (candidate, count)
            elif candidate == prev:
                nxt[total] = (prev, ways + count)
        best = nxt
    optimum = max(score for score, _ in best.values())
    return sum(count for score, count in best.values() if score == optimum)


def time_changes(t, v, B, plan):
    rows = []
    for delay in (1, 2):
        scores = []
        changed = 0
        for i in range(len(t)):
            times = t.copy()
            times[i] += delay
            new, F = bellman(times, v, B)
            changed += (new != plan)
            scores.append(F[0][B])
        rows.append(dict(delay=delay, changed=changed, low=min(scores), high=max(scores)))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    t, v = make_data()
    plan, F = bellman(t, v, BUDGET)
    assert plan == sorted(set(plan)) and totals(plan, t, v) == (119, 105)
    assert F[0] == sorted(F[0]) and bellman(t, v, BUDGET) == (plan, F)
    assert all(F[i][b] == max(F[i+1][b], v[i]+F[i+1][b-t[i]] if t[i]<=b else 0)
               for i in range(len(t)) for b in range(BUDGET+1))
    orders = compare_orders(t, v, BUDGET)
    plot_order(orders, OUT / "orders.png")
    budgets = {}
    for B in (0, 30, 60, 90, 110, 119, 120, 121, 180, 210, 240, sum(t)):
        samples = []
        for _ in range(101):
            start = perf_counter_ns()
            selected, table = bellman(t, v, B)
            samples.append((perf_counter_ns()-start)/1e6)
        used, value = totals(selected, t, v)
        budgets[B] = dict(minutes=used, score=value, count=len(selected), ms=median(samples),
                          ids=[i+1 for i in selected], cells=(len(t)+1)*(B+1))
        assert used <= B and value == table[0][B]
    assert budgets[0]["score"]==0 and budgets[sum(t)]["score"]==sum(v)
    rng = np.random.default_rng(123)
    x = rng.uniform(.1, .9, len(v))
    g = -np.array(v, dtype=float)
    h = 1e-4
    def objective(z):
        return -sum(value * share for value, share in zip(v, z))

    fd = np.array([(objective(x+h*e)-objective(x-h*e))/(2*h) for e in np.eye(len(x))])
    relative = float(np.linalg.norm(fd-g)/np.linalg.norm(g))
    assert relative < 1e-8
    toy = ([6, 5, 5], [8, 6, 6], 10)
    assert brute_force(*toy) == bellman(*toy)[1][0][10] == 12
    checks = [cert(*make_data(seed=s), BUDGET) for s in range(1000, 1100)]
    err = max(max(row["gap"], row["kkt"]) for row in checks)
    assert err < 1e-10
    result = dict(orders=orders, budgets=budgets, perturbed=perturb(t, v, BUDGET, plan),
                  optima=count_optima(t, v, BUDGET), delays=time_changes(t, v, BUDGET, plan),
                  gradient_error=relative, main=cert(t,v,BUDGET), toy=cert(*toy), worst=err)
    (OUT / "checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Число оптимальных планов:", result["optima"])
    print("При резерве 10 минут ожидается находок:", budgets[110]["score"])
    print("Максимальная невязка на 100 примерах:", err)
    print("Остальные результаты в results/checks.json и results/orders.png")


if __name__ == "__main__":
    main()
