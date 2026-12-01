"""
Неузгодженість типу 1: глобальне вузьке місце.

Маса 1 має перейти з mu0 (ліворуч) у mu1 (праворуч), а в момент t пройти
через стіну x = 1 в одній з воріт z_l з пропускною здатністю u_l.
Якщо сумарна пропускна здатність  sum_l u_l < 1, перехід неможливий
незалежно від того, які маршрути дозволені й де стоять точки.

Скрипт показує:
  1. базовий випадок (sum u >= 1)  -> розв'язок існує;
  2. вузьке місце   (sum u <  1)  -> солвер повертає "infeasible";
  3. діагностику: максимальний потік = sum u < 1, і всі ворота заповнені
     (це і є мінімальний розріз);
  4. сертифікат суперечності: явна комбінація обмежень, що дає 1 <= sum u;
  5. мінімальне послаблення (еластичне LP): на скільки треба розширити ворота.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

# ---------------------------------------------------------------- дані
rng = np.random.default_rng(0)
n, m = 6, 6
X = np.c_[rng.normal(0.0, 0.15, n), rng.normal(0, 0.8, n)]   # mu0 ліворуч
Y = np.c_[rng.normal(2.0, 0.15, m), rng.normal(0, 0.8, m)]   # mu1 праворуч
a = np.full(n, 1 / n)
b = np.full(m, 1 / m)
t = 0.5
Z = np.array([[1.0, 1.2], [1.0, 0.0], [1.0, -1.2]])          # троє воріт у стіні
L = len(Z)


# ---------------------------------------------------------------- побудова LP
def blocks():
    """Матриці, з яких складаються всі обмеження (змінні: pi1 (n*L), потім pi2 (L*m))."""
    I = lambda k: sp.identity(k, format="csr")
    one = lambda k: sp.csr_matrix(np.ones((1, k)))
    P1_rows = sp.kron(I(n), one(L), format="csr")   # sum_l pi1[i,l]
    P1_cols = sp.kron(one(n), I(L), format="csr")   # sum_i pi1[i,l] = r_l
    P2_rows = sp.kron(I(L), one(m), format="csr")   # sum_j pi2[l,j]
    P2_cols = sp.kron(one(L), I(m), format="csr")   # sum_l pi2[l,j]
    Zr = lambda r, c: sp.csr_matrix((r, c))
    src = sp.hstack([P1_rows, Zr(n, L * m)])        # що виходить з x_i
    dst = sp.hstack([Zr(m, n * L), P2_cols])        # що приходить у y_j
    cons = sp.hstack([P1_cols, -P2_rows])           # збереження маси в z_l
    gate = sp.hstack([P1_cols, Zr(L, L * m)])       # r_l
    return src.tocsr(), dst.tocsr(), cons.tocsr(), gate.tocsr()


SRC, DST, CONS, GATE = blocks()
c1 = ((X[:, None] - Z[None]) ** 2).sum(-1) / t
c2 = ((Z[:, None] - Y[None]) ** 2).sum(-1) / (1 - t)
COST = np.concatenate([c1.ravel(), c2.ravel()])
NV = n * L + L * m


def solve_transport(u):
    """Повна задача: перевезти всю масу, r_l <= u_l, мінімальна вартість."""
    A_eq = sp.vstack([SRC, DST, CONS])
    b_eq = np.concatenate([a, b, np.zeros(L)])
    return linprog(COST, A_ub=GATE, b_ub=u, A_eq=A_eq, b_eq=b_eq,
                   bounds=(0, None), method="highs")


def max_flow(u):
    """Скільки маси МОЖНА провести: маргіналі як '<=', максимізуємо загальний потік."""
    A_ub = sp.vstack([SRC, DST, GATE])
    b_ub = np.concatenate([a, b, u])
    obj = -np.concatenate([np.ones(n * L), np.zeros(L * m)])   # max sum pi1
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=CONS, b_eq=np.zeros(L),
                  bounds=(0, None), method="highs")
    r = GATE @ res.x
    return -res.fun, r


def elastic(u):
    """Мінімальне розширення воріт: r_l <= u_l + s_l, min sum s_l (s >= 0)."""
    A_eq = sp.hstack([sp.vstack([SRC, DST, CONS]), sp.csr_matrix((n + m + L, L))])
    b_eq = np.concatenate([a, b, np.zeros(L)])
    A_ub = sp.hstack([GATE, -sp.identity(L)])                  # r - s <= u
    obj = np.concatenate([np.zeros(NV), np.ones(L)])
    res = linprog(obj, A_ub=A_ub, b_ub=u, A_eq=A_eq, b_eq=b_eq,
                  bounds=(0, None), method="highs")
    return res.fun, res.x[NV:]


def certificate(u):
    """Сертифікат Фаркаша для системи  A_eq x = b_eq,  A_ub x <= b_ub,  x >= 0.

    Система нерозв'язна  <=>  існують y_eq (будь-якого знаку) і y_ub >= 0 такі, що
        A_eq^T y_eq + A_ub^T y_ub >= 0     і     b_eq^T y_eq + b_ub^T y_ub < 0.
    Для типу 1 беремо:
        y = -1 на кожному рівнянні джерела   (sum_l pi1[i,l] = a_i),
        y = +1 на кожних воротах             (r_l <= u_l),
        y =  0 на решті.
    Сума обмежень з цими вагами:  -sum_i a_i + sum_l u_l = sum u - 1,
    а ліва частина скорочується до нуля. Перевіряємо це чисельно."""
    A_eq = sp.vstack([SRC, DST, CONS]).tocsr()
    b_eq = np.concatenate([a, b, np.zeros(L)])
    y_eq = np.concatenate([-np.ones(n), np.zeros(m), np.zeros(L)])
    y_ub = np.ones(L)
    lhs = A_eq.T @ y_eq + GATE.T @ y_ub          # має бути >= 0 покомпонентно
    rhs = b_eq @ y_eq + u @ y_ub                 # має бути < 0
    return lhs.min(), rhs


# ---------------------------------------------------------------- експеримент
def report(name, u):
    print(f"\n=== {name}: u = {np.round(u, 3)},  sum u = {u.sum():.3f} ===")
    res = solve_transport(u)
    if res.status == 0:
        r = GATE @ res.x
        print(f"  розв'язок існує, вартість = {res.fun:.3f}")
        print(f"  розподіл у момент t: r = {np.round(r, 3)}")
        return res
    print(f"  солвер: status = {res.status} ({res.message.strip()})")
    F, r = max_flow(u)
    print(f"  max-flow: провести можна лише {F:.3f} < 1 маси")
    print(f"  завантаження воріт r = {np.round(r, 3)}  (усі заповнені: r = u)")
    print("  => мінімальний розріз = шар воріт, його здатність sum u = "
          f"{u.sum():.3f}")
    lhs_min, rhs = certificate(u)
    print(f"  сертифікат Фаркаша: min(A^T y) = {lhs_min:.3f} >= 0,  b^T y = {rhs:.3f} < 0")
    print(f"    тобто 1 = sum_i a_i = sum_l r_l <= sum_l u_l = {u.sum():.3f} — суперечність")
    viol, s = elastic(u)
    print(f"  мінімальне послаблення: sum s = {viol:.3f} (= 1 - sum u), "
          f"один з оптимальних розподілів s = {np.round(s, 3)}")
    return res


if __name__ == "__main__":
    report("Базовий випадок", np.array([0.4, 0.4, 0.4]))
    report("Глобальне вузьке місце", np.array([0.3, 0.3, 0.3]))
    report("Межовий випадок", np.array([0.5, 0.0, 0.5]))      # sum u = 1 рівно

    # залежність: як max-flow поводиться при зміні сумарної здатності
    print("\n=== Скан: масштабуємо u = k*(1,1,1) ===")
    for k in [0.2, 0.3, 1 / 3, 0.34, 0.5]:
        u = np.full(L, k)
        F, _ = max_flow(u)
        st = solve_transport(u).status
        print(f"  sum u = {u.sum():.3f}   max-flow = {F:.3f}   "
              f"{'можливо' if st == 0 else 'НЕМОЖЛИВО'}")
