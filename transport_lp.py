"""
Побудова LP для транспорту mu0 -> (шари в моменти t_1 < ... < t_K) -> mu1.

Вузли:   X (n джерел, t=0)  ->  Z_1 (t_1)  ->  ...  ->  Z_K (t_K)  ->  Y (m цілей, t=1)
Етап s — перевезення з шару s у шар s+1, план pi^s (розмір P_s x Q_s).
Змінні LP — усі ДОЗВОЛЕНІ клітинки всіх планів, підряд по етапах (row-major).
Заборонені ланки (allowed=False або задовгі при vmax) у LP не входять узагалі.

Обмеження (кожен рядок має ім'я, див. LP.eq_names / LP.ub_names):
  src[i]        sum_l pi^0[i,l]                        = a_i
  dst[j]        sum_l pi^K[l,j]                        = b_j
  cons[k][l]    (прихід у z_l) - (вихід з z_l)          = 0         k = 1..K
  cap[k][l]     r_k[l]                                 <= u_l       (якщо u_l < inf)
  low[k][l]     -r_k[l]                                <= -lo_l     (якщо lo_l > 0)
  fix[k][l]     r_k[l]                                 = fix_l      (якщо fix задано)
  <name>[q]     coef[q] @ r_k   (<=, >=, =)   rhs[q]                 (Linear)
де r_k[l] — маса, що в момент t_k перебуває в z_l (прихід у вузол).

Використання:
    lp = build_lp(X, Y, [Layer(0.5, Z, u=[.3, .3, .3])])
    res = lp.solve()                      # або linprog(**lp.kwargs())
    lp.flows(res.x)                       # [r_1, ..., r_K]
    lp.plans(res.x)                       # повні матриці планів (нулі на заборонених)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


# ---------------------------------------------------------------- опис задачі
@dataclass
class Layer:
    """Проміжний шар: момент t, точки Z (L x d) і обмеження на r = розподіл у момент t."""
    t: float
    Z: np.ndarray
    u: np.ndarray | float | None = None      # верхні межі (пропускні здатності), None = inf
    lo: np.ndarray | float | None = None     # нижні межі, None = 0
    fix: np.ndarray | None = None            # жорстко заданий розподіл r = fix


@dataclass
class Linear:
    """Довільне лінійне обмеження на r шару `layer` (1..K):  coef @ r  (sense)  rhs.

    coef: (L,) або (q, L);  rhs: число або (q,);  sense: '<=', '>=' або '='.
    Приклад — середнє в момент t:  Linear(1, coef=Z.T, sense='=', rhs=c, name='mean').
    """
    layer: int
    coef: np.ndarray
    sense: str
    rhs: np.ndarray | float
    name: str = "lin"


@dataclass
class LP:
    """Усе, що йде в linprog, плюс імена рядків і розмітка змінних."""
    c: np.ndarray
    A_eq: sp.csr_matrix
    b_eq: np.ndarray
    A_ub: sp.csr_matrix
    b_ub: np.ndarray
    eq_names: list[str]
    ub_names: list[str]
    idx: list[np.ndarray]          # idx[s][p, q] = номер змінної або -1 (заборонено)
    R: list[sp.csr_matrix]         # R[k-1] @ x = r_k  (розподіл на шарі k)
    times: np.ndarray              # [0, t_1, ..., t_K, 1]
    nodes: list[np.ndarray]        # [X, Z_1, ..., Z_K, Y]
    bounds: tuple = (0, None)
    layers: list = field(default_factory=list)     # вихідні Layer (для візуалізації)
    linear: list = field(default_factory=list)     # вихідні Linear
    a: np.ndarray | None = None
    b: np.ndarray | None = None

    @property
    def nv(self) -> int:
        return len(self.c)

    def kwargs(self) -> dict:
        kw = dict(c=self.c, bounds=self.bounds, method="highs")
        if self.A_eq.shape[0]:
            kw.update(A_eq=self.A_eq, b_eq=self.b_eq)
        if self.A_ub.shape[0]:
            kw.update(A_ub=self.A_ub, b_ub=self.b_ub)
        return kw

    def solve(self, **overrides):
        if self.nv == 0:   # усі ланки заборонені: linprog не приймає порожню задачу
            from scipy.optimize import OptimizeResult
            ok = np.allclose(self.b_eq, 0) and np.all(self.b_ub >= 0)
            return OptimizeResult(x=np.zeros(0) if ok else None, fun=0.0 if ok else None,
                                  status=0 if ok else 2, success=ok,
                                  message="no variables: all links forbidden"
                                          + ("" if ok else "; the problem is infeasible"))
        return linprog(**{**self.kwargs(), **overrides})

    def plans(self, x) -> list[np.ndarray]:
        out = []
        for I in self.idx:
            P = np.zeros(I.shape)
            P[I >= 0] = x[I[I >= 0]]
            out.append(P)
        return out

    def flows(self, x) -> list[np.ndarray]:
        return [R @ x for R in self.R]

    # ------------------------------------------------------------ візуалізація
    def plot(self, sol=None, ax=None, *, links=True, labels=True, tol=1e-7,
             title=None, figsize=(9, 6)):
        """Малює всі шари з їх обмеженнями, а за наявності розв'язку — потоки.

        sol     None, вектор x або результат linprog (OptimizeResult).
        links   True: сірим — усі ДОЗВОЛЕНІ ланки (заборонених на рисунку немає).
        labels  підписи обмежень біля вузлів: u, lo, fix, а з розв'язком ще й r.

        Координати: d = 1 -> вісь x = час t, вісь y = положення (просторово-часова
        діаграма); d >= 2 -> перші дві координати точок.
        Вузли проміжних шарів — квадрати; червона обвідка = обмеження активне
        (r = u або r = lo), тобто вузол належить «тісному» місцю.
        Ширина ліній потоку і розмір вузлів пропорційні масі.
        """
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        x, status, message = None, None, None
        if sol is not None and hasattr(sol, "status"):
            status, message = sol.status, getattr(sol, "message", "")
            x = sol.x if sol.status == 0 else None
        elif sol is not None:
            x = np.asarray(sol, float)

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        K = len(self.nodes) - 2
        d = self.nodes[0].shape[1]

        def xy(s):
            P = self.nodes[s]
            if d == 1:
                return np.c_[np.full(len(P), self.times[s]), P[:, 0]]
            return P[:, :2]

        pts = [xy(s) for s in range(K + 2)]
        cmap = plt.get_cmap("viridis")
        layer_col = [cmap(0.15 + 0.7 * k / max(K - 1, 1)) for k in range(K)]

        # --- ланки
        if links:
            segs = [(pts[s][p], pts[s + 1][q])
                    for s, I in enumerate(self.idx) for p, q in zip(*np.nonzero(I >= 0))]
            ax.add_collection(LineCollection(segs, colors="0.8", lw=0.6, zorder=1))

        # --- потоки
        mass = [self.a, *(self.flows(x) if x is not None else [None] * K), self.b]
        if x is not None:
            for s, P in enumerate(self.plans(x)):
                p, q = np.nonzero(P > tol)
                if len(p):
                    w = P[p, q]
                    ax.add_collection(LineCollection(
                        [(pts[s][i], pts[s + 1][j]) for i, j in zip(p, q)],
                        linewidths=0.5 + 8 * w, colors="tab:blue", alpha=0.55, zorder=2))

        # --- вузли
        def size(w):
            return 40 if w is None else 30 + 900 * np.asarray(w)

        ax.scatter(*pts[0].T, s=size(self.a), c="tab:blue", edgecolor="k", zorder=4,
                   label=f"μ₀ (n={len(pts[0])})")
        ax.scatter(*pts[-1].T, s=size(self.b), c="tab:orange", edgecolor="k", zorder=4,
                   label=f"μ₁ (m={len(pts[-1])})")
        if labels:   # маси джерел — ліворуч від точки, цілей — праворуч
            for P, w, sym, sgn, ha in ((pts[0], self.a, "a", -1, "right"),
                                       (pts[-1], self.b, "b", 1, "left")):
                for i, (p, wi) in enumerate(zip(P, w)):
                    dx = sgn * (np.sqrt(size(wi)) / 2 + 4)     # радіус маркера (pt) + зазор
                    ax.annotate(f"{sym}{i}={wi:.3g}", p, xytext=(dx, 0), textcoords="offset points",
                                ha=ha, va="center", fontsize=8, color="0.15", zorder=6,
                                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))

        for k in range(1, K + 1):
            ly, P, r = self.layers[k - 1], pts[k], mass[k]
            L = len(P)
            u, lo = _vec(ly.u, L, np.inf), _vec(ly.lo, L, 0.0)
            fix = None if ly.fix is None else _vec(ly.fix, L, 0.0)
            tight = np.zeros(L, bool)
            if r is not None:
                tight = (np.isfinite(u) & (r >= u - 1e-6)) | ((lo > 0) & (r <= lo + 1e-6))
            ax.scatter(*P.T, s=size(r) if r is not None else 70, marker="s",
                       c=[layer_col[k - 1]], edgecolor=np.where(tight, "red", "k").tolist(),
                       linewidths=np.where(tight, 2.5, 1.0), zorder=5,
                       label=f"шар {k}: t={ly.t:.3g} (L={L})")
            if labels:
                for l in range(L):
                    parts = []
                    if fix is not None:
                        parts.append(f"fix={fix[l]:.2g}")
                    else:
                        if np.isfinite(u[l]):
                            parts.append(f"u={u[l]:.2g}")
                        if lo[l] > 0:
                            parts.append(f"lo={lo[l]:.2g}")
                    if r is not None:
                        parts.append(f"r={r[l]:.2g}")
                    if parts:
                        ax.annotate("\n".join(parts), P[l], xytext=(8, 6), textcoords="offset points",
                                    fontsize=8, color="red" if tight[l] else "0.15", zorder=6,
                                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
            # пряма часу для просторово-часової діаграми
            if d == 1:
                ax.axvline(ly.t, color=layer_col[k - 1], lw=0.8, ls=":", zorder=0)

        # --- середнє в момент t, якщо задано через Linear з coef = Z.T
        for lin in self.linear:
            C = np.atleast_2d(np.asarray(lin.coef, float))
            Zk = self.nodes[lin.layer]
            if lin.sense in ("=", "==") and C.shape == Zk.T.shape and np.allclose(C, Zk.T) and d >= 2:
                c = np.broadcast_to(np.asarray(lin.rhs, float), (C.shape[0],))
                ax.scatter(c[0], c[1], marker="*", s=250, c="red", edgecolor="k", zorder=7,
                           label=f"{lin.name}: ціль середнього, шар {lin.layer}")

        # --- текстовий блок з лінійними обмеженнями
        if self.linear:
            lines = []
            for lin in self.linear:
                C = np.atleast_2d(np.asarray(lin.coef, float))
                rhs = np.broadcast_to(np.asarray(lin.rhs, float), (C.shape[0],))
                for q in range(C.shape[0]):
                    terms = " + ".join(f"{v:g}·r{lin.layer}[{l}]" for l, v in enumerate(C[q]) if v != 0)
                    val = ""
                    if x is not None:
                        val = f"   (= {C[q] @ mass[lin.layer]:.3g})"
                    lines.append(f"{lin.name}[{q}]: {terms or '0'} {lin.sense} {rhs[q]:g}{val}")
            ax.text(1.02, 0.0, "\n".join(lines), transform=ax.transAxes, fontsize=8,
                    va="bottom", ha="left", family="monospace",
                    bbox=dict(boxstyle="round", fc="lightyellow", ec="0.6", alpha=0.9), zorder=8)

        # --- заголовок
        if title is None:
            title = " → ".join(["μ₀"] + [f"t={t:.3g}" for t in self.times[1:-1]] + ["μ₁"])
            if self.layers and any(ly.u is not None for ly in self.layers):
                title += "   Σu: " + ", ".join(
                    f"{_vec(ly.u, len(self.nodes[k]), np.inf).sum():.3g}"
                    for k, ly in enumerate(self.layers, start=1))
            if status is not None:
                title += f"\nstatus={status}: " + (
                    f"вартість {sol.fun:.4g}" if status == 0 else str(message).strip().split(".")[0])
        ax.set_title(title, fontsize=10)
        ax.autoscale_view()
        ax.margins(0.12)
        if d >= 2:
            ax.set_aspect("equal", adjustable="datalim")
        else:
            ax.set_xlabel("t")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, markerscale=0.6)
        return ax

    def describe(self) -> str:
        def groups(names):
            g = {}
            for nm in names:
                key = nm.split("[")[0]
                g[key] = g.get(key, 0) + 1
            return ", ".join(f"{k}: {v}" for k, v in g.items()) or "—"
        sizes = " -> ".join(str(len(N)) for N in self.nodes)
        allowed = sum(int((I >= 0).sum()) for I in self.idx)
        total = sum(I.size for I in self.idx)
        return (f"вузли {sizes}, t = {np.round(self.times, 3).tolist()}\n"
                f"змінних {self.nv} (дозволено {allowed} з {total} ланок)\n"
                f"рівності  {len(self.eq_names)}: {groups(self.eq_names)}\n"
                f"нерівності {len(self.ub_names)}: {groups(self.ub_names)}")


# ---------------------------------------------------------------- побудова
class _Rows:
    """Накопичує рядки розрідженої матриці разом з правими частинами та іменами."""

    def __init__(self, nv):
        self.nv, self.r, self.c, self.v, self.rhs, self.names = nv, [], [], [], [], []

    def add(self, cols, vals, rhs, name):
        k = len(self.rhs)
        cols = np.asarray(cols, dtype=int)
        self.r.append(np.full(len(cols), k))
        self.c.append(cols)
        self.v.append(np.broadcast_to(np.asarray(vals, float), cols.shape))
        self.rhs.append(float(rhs))
        self.names.append(name)

    def add_sparse_row(self, row: sp.csr_matrix, scale, rhs, name):
        self.add(row.indices, scale * row.data, rhs, name)

    def matrix(self):
        k = len(self.rhs)
        if k == 0:
            return sp.csr_matrix((0, self.nv)), np.zeros(0)
        A = sp.coo_matrix((np.concatenate(self.v), (np.concatenate(self.r), np.concatenate(self.c))),
                          shape=(k, self.nv)).tocsr()
        return A, np.array(self.rhs)


def _vec(val, L, default):
    if val is None:
        return np.full(L, default, float)
    return np.broadcast_to(np.asarray(val, float), (L,)).copy()


def build_lp(X, Y, layers: list[Layer] = (), a=None, b=None, *,
             allowed: list | None = None, vmax: float | None = None,
             linear: list[Linear] = (), cost: bool = True) -> LP:
    """Будує LP.

    X (n x d), Y (m x d)   точки джерел і цілей;  a, b — ваги (за замовчуванням рівномірні).
    layers                 проміжні шари (список Layer), t строго зростають у (0, 1).
                           Порожній список -> звичайний дискретний OT X -> Y.
    allowed                список з K+1 булевих масок (P_s x Q_s) або None на місці
                           етапу; False = ланка заборонена.
    vmax                   обмеження швидкості: ланка p->q на етапі s дозволена, якщо
                           |p - q| <= vmax * (t_{s+1} - t_s).
    linear                 список Linear — довільні лінійні обмеження на r шарів.
    cost                   True: вартість |p-q|^2 / dt (дискретний W2); False: нульова
                           (чиста перевірка допустимості).
    """
    X, Y = np.atleast_2d(np.asarray(X, float)), np.atleast_2d(np.asarray(Y, float))
    layers = list(layers)
    nodes = [X] + [np.atleast_2d(np.asarray(ly.Z, float)) for ly in layers] + [Y]
    times = np.array([0.0] + [ly.t for ly in layers] + [1.0])
    if np.any(np.diff(times) <= 0):
        raise ValueError("моменти шарів мають строго зростати в (0, 1)")
    K = len(layers)
    n, m = len(X), len(Y)
    a = np.full(n, 1 / n) if a is None else np.asarray(a, float)
    b = np.full(m, 1 / m) if b is None else np.asarray(b, float)
    if allowed is not None and len(allowed) != K + 1:
        raise ValueError(f"allowed має містити K+1 = {K + 1} масок (або None)")

    # --- змінні: дозволені ланки кожного етапу
    idx, costs, off = [], [], 0
    for s in range(K + 1):
        P, Q = nodes[s], nodes[s + 1]
        dt = times[s + 1] - times[s]
        D2 = ((P[:, None] - Q[None]) ** 2).sum(-1)
        mask = np.ones(D2.shape, bool)
        if allowed is not None and allowed[s] is not None:
            mask &= np.asarray(allowed[s], bool)
        if vmax is not None:
            mask &= D2 <= (vmax * dt) ** 2 + 1e-12
        I = np.full(D2.shape, -1)
        I[mask] = off + np.arange(mask.sum())
        off += int(mask.sum())
        idx.append(I)
        costs.append((D2 / dt)[mask] if cost else np.zeros(mask.sum()))
    nv = off
    c = np.concatenate(costs) if costs else np.zeros(0)

    def row_cols(I, p):   # змінні, що виходять з вузла p етапу
        return I[p][I[p] >= 0]

    def col_cols(I, q):   # змінні, що приходять у вузол q етапу
        return I[:, q][I[:, q] >= 0]

    eq, ub = _Rows(nv), _Rows(nv)

    # --- маргіналі
    for i in range(n):
        eq.add(row_cols(idx[0], i), 1.0, a[i], f"src[{i}]")
    for j in range(m):
        eq.add(col_cols(idx[K], j), 1.0, b[j], f"dst[{j}]")

    # --- шари: збереження маси, r_k, межі
    R = []
    for k, ly in enumerate(layers, start=1):
        Iin, Iout, L = idx[k - 1], idx[k], len(nodes[k])
        rows, cols = [], []
        for l in range(L):
            cin, cout = col_cols(Iin, l), row_cols(Iout, l)
            eq.add(np.r_[cin, cout], np.r_[np.ones(len(cin)), -np.ones(len(cout))], 0.0, f"cons[{k}][{l}]")
            rows.append(np.full(len(cin), l))
            cols.append(cin)
        Rk = sp.csr_matrix((np.ones(sum(map(len, cols))), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(L, nv))
        R.append(Rk)

        u, lo = _vec(ly.u, L, np.inf), _vec(ly.lo, L, 0.0)
        for l in range(L):
            if np.isfinite(u[l]):
                ub.add_sparse_row(Rk[l], 1.0, u[l], f"cap[{k}][{l}]")
            if lo[l] > 0:
                ub.add_sparse_row(Rk[l], -1.0, -lo[l], f"low[{k}][{l}]")
        if ly.fix is not None:
            f = _vec(ly.fix, L, 0.0)
            for l in range(L):
                eq.add_sparse_row(Rk[l], 1.0, f[l], f"fix[{k}][{l}]")

    # --- довільні лінійні обмеження на r
    for lin in linear:
        if not 1 <= lin.layer <= K:
            raise ValueError(f"Linear.layer має бути в 1..{K}")
        Rk = R[lin.layer - 1]
        C = np.atleast_2d(np.asarray(lin.coef, float))
        rhs = np.broadcast_to(np.asarray(lin.rhs, float), (len(C),))
        for q, (cq, rq) in enumerate(zip(C, rhs)):
            row = sp.csr_matrix(cq @ Rk)
            nm = f"{lin.name}[{q}]"
            if lin.sense == "<=":
                ub.add_sparse_row(row, 1.0, rq, nm)
            elif lin.sense == ">=":
                ub.add_sparse_row(row, -1.0, -rq, nm)
            elif lin.sense in ("=", "=="):
                eq.add_sparse_row(row, 1.0, rq, nm)
            else:
                raise ValueError(f"невідомий sense {lin.sense!r}")

    A_eq, b_eq = eq.matrix()
    A_ub, b_ub = ub.matrix()
    return LP(c, A_eq, b_eq, A_ub, b_ub, eq.names, ub.names, idx, R, times, nodes,
              layers=layers, linear=list(linear), a=a, b=b)
