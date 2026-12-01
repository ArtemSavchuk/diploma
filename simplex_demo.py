"""
Навчальний симплекс-метод (табличний) для задачі
    min c^T x   за   A x <= b,  x >= 0,   де b >= 0.
Стартовий базис — змінні запасу (вершина x = 0), тому фаза 1 не потрібна.
Друкує симплекс-таблицю на кожній ітерації.
"""
import numpy as np
from scipy.optimize import linprog


def simplex(c, A, b, names=None, verbose=True):
    m, n = A.shape
    # таблиця: [A | I | b], нижній рядок: [c | 0 | 0]
    T = np.zeros((m + 1, n + m + 1))
    T[:m, :n], T[:m, n:n + m], T[:m, -1] = A, np.eye(m), b
    T[-1, :n] = c
    basis = list(range(n, n + m))                       # стартовий базис: запаси
    names = names or [f"x{j+1}" for j in range(n)] + [f"s{i+1}" for i in range(m)]

    for it in range(50):
        if verbose:
            show(T, basis, names, it)
        cbar = T[-1, :-1]                               # приведені вартості
        k = int(np.argmin(cbar))
        if cbar[k] >= -1e-12:                           # питання 1: усі >= 0
            break                                       # -> оптимум
        col = T[:m, k]                                  # питання 2: x_k входить
        if np.all(col <= 1e-12):
            raise ValueError("задача необмежена")
        ratios = np.where(col > 1e-12, T[:m, -1] / np.where(col > 1e-12, col, 1), np.inf)
        r = int(np.argmin(ratios))                      # питання 3: тест відношень
        if verbose:
            print(f"   входить {names[k]}, відношення {np.round(ratios, 3)}, "
                  f"виходить {names[basis[r]]}\n")
        T[r] /= T[r, k]                                 # питання 4: pivot
        for i in range(m + 1):
            if i != r:
                T[i] -= T[i, k] * T[r]
        basis[r] = k

    x = np.zeros(n + m)
    x[basis] = T[:m, -1]
    return x[:n], -T[-1, -1]                            # -T[-1,-1] = поточна вартість


def show(T, basis, names, it):
    m = len(basis)
    print(f"Ітерація {it}")
    print("   базис  " + "".join(f"{nm:>7}" for nm in names) + "      b")
    for i in range(m):
        print(f"   {names[basis[i]]:>5}  " + "".join(f"{v:7.2f}" for v in T[i, :-1])
              + f"  {T[i, -1]:5.2f}")
    print("      c̄  " + "".join(f"{v:7.2f}" for v in T[-1, :-1])
          + f"   z = {-T[-1, -1]:.2f}")


if __name__ == "__main__":
    c = np.array([-3.0, -2.0])                          # max 3x1 + 2x2
    A = np.array([[1.0, 1.0], [1.0, 3.0], [1.0, 0.0]])
    b = np.array([4.0, 9.0, 3.0])
    x, z = simplex(c, A, b)
    print(f"Результат: x = {x}, z = {z}  (максимум 3x1 + 2x2 = {-z})")
    ref = linprog(c, A_ub=A, b_ub=b, method="highs")
    print(f"scipy:     x = {ref.x}, z = {ref.fun}")
