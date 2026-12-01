"""
Сім типів неузгодженості обмежень на проміжні точки.

Для кожного типу будуємо LP (мережа x -> z -> ... -> y), передаємо в
LPDiagnostics ЛИШЕ матриці й підписи рядків — і дивимось, що аналізатор
сам знаходить, не знаючи змісту обмежень.
"""
import numpy as np
from lp_diagnostics import LPDiagnostics


def build(levels, names, times, a, b, forbid=(), vmax=None, node_cons=()):
    """levels = [X, Z_1, ..., Z_K, Y] (масиви точок), names — імена вузлів,
    times = [0, t_1, ..., t_K, 1].
    forbid    — пари імен (p, q), ланка p -> q заборонена;
    vmax      — заборонити ланки довші за vmax * dt (обмеження швидкості);
    node_cons — (layer, {ім'я: коеф}, '<=' | '>=' | '=', rhs, підпис) — обмеження
                на масу r, що проходить через вузли шару layer (1..K)."""
    K = len(levels) - 2
    sizes = [len(L) for L in levels]
    off, blocks = 0, []
    for k in range(K + 1):
        blocks.append(off)
        off += sizes[k] * sizes[k + 1]
    N = off
    var = lambda k, i, j: blocks[k] + i * sizes[k + 1] + j

    c = np.zeros(N)
    for k in range(K + 1):
        dt = times[k + 1] - times[k]
        for i, p in enumerate(levels[k]):
            for j, q in enumerate(levels[k + 1]):
                c[var(k, i, j)] = ((p - q) ** 2).sum() / dt

    Ae, be, le, se = [], [], [], []
    Au, bu, lu, su = [], [], [], []
    for i in range(sizes[0]):                          # джерела
        row = np.zeros(N)
        for j in range(sizes[1]):
            row[var(0, i, j)] = 1
        Ae.append(row); be.append(a[i]); le.append(f"маса джерела {names[0][i]}"); se.append(False)
    for j in range(sizes[-1]):                         # цілі
        row = np.zeros(N)
        for i in range(sizes[-2]):
            row[var(K, i, j)] = 1
        Ae.append(row); be.append(b[j]); le.append(f"маса цілі {names[-1][j]}"); se.append(False)
    inflow = {}
    for k in range(1, K + 1):                          # збереження в проміжних вузлах
        for l in range(sizes[k]):
            row_in = np.zeros(N)
            for i in range(sizes[k - 1]):
                row_in[var(k - 1, i, l)] = 1
            row = row_in.copy()
            for j in range(sizes[k + 1]):
                row[var(k, l, j)] -= 1
            inflow[(k, l)] = row_in
            Ae.append(row); be.append(0); le.append(f"збереження в {names[k][l]}"); se.append(False)

    bad = set(forbid)
    for k in range(K + 1):                             # заборонені ланки
        dt = times[k + 1] - times[k]
        for i, p in enumerate(levels[k]):
            for j, q in enumerate(levels[k + 1]):
                pn, qn = names[k][i], names[k + 1][j]
                too_long = vmax is not None and np.linalg.norm(p - q) > vmax * dt + 1e-12
                if (pn, qn) in bad or too_long:
                    row = np.zeros(N); row[var(k, i, j)] = 1
                    why = "задовга" if too_long and (pn, qn) not in bad else "заборонена"
                    Au.append(row); bu.append(0); lu.append(f"ланка {pn}→{qn} {why}"); su.append(True)

    for layer, coefs, sense, rhs, label in node_cons:  # обмеження на проміжні точки
        row = np.zeros(N)
        for nm, w in coefs.items():
            row += w * inflow[(layer, names[layer].index(nm))]
        if sense == "=":
            Ae.append(row); be.append(rhs); le.append(label); se.append(True)
        else:
            s = 1 if sense == "<=" else -1
            Au.append(s * row); bu.append(s * rhs); lu.append(label); su.append(True)

    return LPDiagnostics(c, np.array(Ae), np.array(be),
                         np.array(Au) if Au else None, np.array(bu) if bu else None,
                         le, lu, se, su)


# ---------------------------------------------------------------- спільні дані
X = np.array([[0, 1], [0, -1]]); Y = np.array([[2, 1], [2, -1]])
G = np.array([[1, 1], [1, 0], [1, -1]])                 # ворота A (верх), C (центр), B (низ)
NAMES = [["x1", "x2"], ["A", "C", "B"], ["y1", "y2"]]
half = np.array([0.5, 0.5])


def one_layer(**kw):
    return build([X, G, Y], NAMES, [0, 0.5, 1], half, half, **kw)


cases = {
    "0. Узгоджені обмеження (для порівняння): ворота u = 0.4 кожні, r_C <= 2":
        one_layer(node_cons=[(1, {"A": 1}, "<=", 0.4, "ворота A: r <= 0.4"),
                             (1, {"C": 1}, "<=", 0.4, "ворота C: r <= 0.4"),
                             (1, {"B": 1}, "<=", 0.4, "ворота B: r <= 0.4"),
                             (1, {"C": 1}, "<=", 2.0, "ворота C: r <= 2")]),
    "1. Глобальне вузьке місце: u = 0.3 на всіх воротах":
        one_layer(node_cons=[(1, {g: 1}, "<=", 0.3, f"ворота {g}: r <= 0.3") for g in "ACB"]),
    "2. Локальне вузьке місце: x1 бачить лише A (u_A = 0.3), C і B необмежені":
        one_layer(forbid=[("x1", "C"), ("x1", "B")],
                  node_cons=[(1, {"A": 1}, "<=", 0.3, "ворота A: r <= 0.3")]),
    "3. Недосяжність: до y2 веде лише B, а B недосяжна з джерел":
        one_layer(forbid=[("x1", "B"), ("x2", "B"), ("A", "y2"), ("C", "y2")]),
    "4. Нижня межа більша за верхню: r_A >= 0.6, r_A <= 0.4":
        one_layer(node_cons=[(1, {"A": 1}, ">=", 0.6, "ворота A: r >= 0.6"),
                             (1, {"A": 1}, "<=", 0.4, "ворота A: r <= 0.4")]),
    "5. Момент поза досяжною множиною: середня висота в t = 0.5 дорівнює 2":
        one_layer(node_cons=[(1, {"A": 1, "C": 0, "B": -1}, "=", 2.0,
                              "середнє y-координати в t=0.5 = 2")]),
    "6. Попарно сумісні, разом — ні: r_A >= 0.6, r_B >= 0.6":
        one_layer(node_cons=[(1, {"A": 1}, ">=", 0.6, "ворота A: r >= 0.6"),
                             (1, {"B": 1}, ">=", 0.6, "ворота B: r >= 0.6")]),
}

cases["Бонус. Суперечні рівності: r_A = 0.3 і r_A = 0.4 (видно вже з рангів)"] = \
    one_layer(node_cons=[(1, {"A": 1}, "=", 0.3, "ворота A: r = 0.3"),
                         (1, {"A": 1}, "=", 0.4, "ворота A: r = 0.4")])

# тип 7: два шари, t1 = 1/3 і t2 = 2/3, обмеження швидкості
X7 = np.array([[0, 0.2], [0, -0.2]]); Y7 = np.array([[2, 0.2], [2, -0.2]])
Z1 = np.array([[2 / 3, 0.8], [2 / 3, -0.8]]); Z2 = np.array([[4 / 3, 0.8], [4 / 3, -0.8]])
N7 = [["x1", "x2"], ["P1", "Q1"], ["P2", "Q2"], ["y1", "y2"]]
cases["7. Конфлікт між моментами: у t1 уся маса вгорі, у t2 — унизу, швидкість обмежена"] = \
    build([X7, Z1, Z2, Y7], N7, [0, 1 / 3, 2 / 3, 1], half, half, vmax=3.9,
          node_cons=[(1, {"P1": 1}, "=", 1.0, "t1: уся маса в P1 (верх)"),
                     (2, {"Q2": 1}, "=", 1.0, "t2: уся маса в Q2 (низ)")])

if __name__ == "__main__":
    for title, lp in cases.items():
        lp.report(title)
        print()
