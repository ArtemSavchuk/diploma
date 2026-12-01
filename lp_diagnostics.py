"""
Універсальна діагностика лінійної програми.

    min  c^T x
    за   A_eq x  = b_eq
         A_ub x <= b_ub
         x >= 0

Аналізатор НЕ знає, що означають рядки (маргіналі, ворота, моменти...).
Він працює лише з матрицями і, за бажанням, з підписами рядків, щоб звіт
можна було прочитати. Усе, що він повідомляє, випливає з теорії LP:

  A. Лінійна алгебра рівнянь
       - rank(A_eq) < кількості рядків  -> є зайві рядки, які можна викинути;
       - rank([A_eq | b_eq]) > rank(A_eq) -> рівняння суперечні вже як лінійна
         система, навіть без x >= 0 (теорема Кронекера–Капеллі).
  B. Допустимість (фаза 1 симплекс-методу): чи існує хоч один x.
  Якщо НЕдопустима:
  C. Ступінь суперечності: мінімальне сумарне порушення "м'яких" обмежень
     (еластичне LP).
  D. Сертифікат Фаркаша: ваги y, з якими сума обмежень дає 0 <= (від'ємне число).
     Рядки з y != 0 — ті, що беруть участь у суперечності.
  E. IIS (irreducible infeasible subsystem): мінімальний набір м'яких обмежень,
     що вже суперечливий; без будь-якого з них решта сумісна.
     Додатково: чи кожне обмеження з IIS сумісне з базою окремо і попарно.
  Якщо допустима:
  F. Неявні рівності (нерівність, натягнута для ВСІХ допустимих x),
     зайві нерівності (їх видалення не змінює множину), змінні, що завжди 0,
     розмірність допустимої множини (кількість вільних ступенів свободи).
  G. Оптимум: вартість, кількість ненульових змінних проти межі з рангу,
     активні обмеження, двоїсті змінні (ціни), виродженість, єдиність.

"Жорсткі" (hard) рядки — база, яку не можна порушувати (наприклад, маргіналі).
"М'які" (soft) — обмеження, які досліджуємо. За замовчуванням усі м'які.
"""
import itertools
import numpy as np
from scipy.optimize import linprog

TOL = 1e-8


class LPDiagnostics:
    def __init__(self, c, A_eq=None, b_eq=None, A_ub=None, b_ub=None,
                 labels_eq=None, labels_ub=None, soft_eq=None, soft_ub=None):
        self.c = np.asarray(c, float)
        N = len(self.c)
        self.N = N
        self.A_eq = np.zeros((0, N)) if A_eq is None else np.asarray(A_eq, float)
        self.b_eq = np.zeros(0) if b_eq is None else np.asarray(b_eq, float)
        self.A_ub = np.zeros((0, N)) if A_ub is None else np.asarray(A_ub, float)
        self.b_ub = np.zeros(0) if b_ub is None else np.asarray(b_ub, float)
        me, mu = len(self.b_eq), len(self.b_ub)
        self.me, self.mu = me, mu
        self.lab_eq = labels_eq or [f"eq[{i}]" for i in range(me)]
        self.lab_ub = labels_ub or [f"ub[{i}]" for i in range(mu)]
        self.soft_eq = np.ones(me, bool) if soft_eq is None else np.asarray(soft_eq, bool)
        self.soft_ub = np.ones(mu, bool) if soft_ub is None else np.asarray(soft_ub, bool)

    # ------------------------------------------------------------ допоміжне
    def _solve(self, c, on_eq, on_ub, extra_ub=None):
        A_eq, b_eq = self.A_eq[on_eq], self.b_eq[on_eq]
        A_ub, b_ub = self.A_ub[on_ub], self.b_ub[on_ub]
        if extra_ub is not None:
            A_ub = np.vstack([A_ub, extra_ub[0]])
            b_ub = np.concatenate([b_ub, extra_ub[1]])
        return linprog(c, A_eq=A_eq if len(b_eq) else None, b_eq=b_eq if len(b_eq) else None,
                       A_ub=A_ub if len(b_ub) else None, b_ub=b_ub if len(b_ub) else None,
                       bounds=(0, None), method="highs")

    def _feasible(self, on_eq, on_ub):
        return self._solve(np.zeros(self.N), on_eq, on_ub).status == 0

    def _all(self):
        return np.ones(self.me, bool), np.ones(self.mu, bool)

    @staticmethod
    def _rank(M):
        return 0 if M.size == 0 else np.linalg.matrix_rank(M, tol=1e-9)

    # ------------------------------------------------------------ A
    def linear_algebra(self):
        A, b = self.A_eq, self.b_eq
        rA = self._rank(A)
        rAb = self._rank(np.c_[A, b]) if len(b) else 0
        kept, redundant, r = [], [], 0
        for i in range(self.me):              # жадібно: рядок потрібен, якщо збільшує ранг
            r_new = self._rank(A[kept + [i]])
            (kept if r_new > r else redundant).append(i)
            r = max(r, r_new)
        return dict(rank=rA, rank_aug=rAb, redundant=redundant,
                    linearly_consistent=(rA == rAb))

    # ------------------------------------------------------------ C
    def elastic(self):
        """min сума порушень м'яких рядків; жорсткі виконуються точно."""
        N, me, mu = self.N, self.me, self.mu
        se, su = np.where(self.soft_eq)[0], np.where(self.soft_ub)[0]
        k = 2 * len(se) + len(su)
        A_eq = np.zeros((me, N + k)); A_eq[:, :N] = self.A_eq
        for t, i in enumerate(se):
            A_eq[i, N + 2 * t] = 1.0          # e+
            A_eq[i, N + 2 * t + 1] = -1.0     # e-
        A_ub = np.zeros((mu, N + k)); A_ub[:, :N] = self.A_ub
        for t, i in enumerate(su):
            A_ub[i, N + 2 * len(se) + t] = -1.0
        obj = np.r_[np.zeros(N), np.ones(k)]
        res = linprog(obj, A_eq=A_eq if me else None, b_eq=self.b_eq if me else None,
                      A_ub=A_ub if mu else None, b_ub=self.b_ub if mu else None,
                      bounds=(0, None), method="highs")
        if res.status != 0:
            return None
        s = res.x[N:]
        viol = {}
        for t, i in enumerate(se):
            v = s[2 * t] + s[2 * t + 1]
            if v > TOL:
                viol[self.lab_eq[i]] = v
        for t, i in enumerate(su):
            v = s[2 * len(se) + t]
            if v > TOL:
                viol[self.lab_ub[i]] = v
        return res.fun, viol

    # ------------------------------------------------------------ D
    def farkas(self):
        """y_eq вільні, y_ub >= 0:  A_eq^T y_eq + A_ub^T y_ub >= 0,  b^T y = -1.
        Шукаємо найрозрідженіший (min сума |y|), щоб назвати мінімум винуватців."""
        N, me, mu = self.N, self.me, self.mu
        # змінні: p (me), q (me), w (mu), y_eq = p - q
        AT = np.c_[self.A_eq.T, -self.A_eq.T, self.A_ub.T]          # N x (2me+mu)
        A_ub = -AT                                                   # -(A^T y) <= 0
        A_eq = np.r_[self.b_eq, -self.b_eq, self.b_ub][None, :]
        res = linprog(np.ones(2 * me + mu), A_ub=A_ub, b_ub=np.zeros(N),
                      A_eq=A_eq, b_eq=[-1.0], bounds=(0, None), method="highs")
        if res.status != 0:
            return None
        y = res.x
        y_eq = y[:me] - y[me:2 * me]
        y_ub = y[2 * me:]
        cert = [(self.lab_eq[i], y_eq[i]) for i in range(me) if abs(y_eq[i]) > TOL]
        cert += [(self.lab_ub[i], y_ub[i]) for i in range(mu) if y_ub[i] > TOL]
        check_lhs = (self.A_eq.T @ y_eq + self.A_ub.T @ y_ub).min() if N else 0.0
        check_rhs = self.b_eq @ y_eq + self.b_ub @ y_ub
        return cert, check_lhs, check_rhs

    # ------------------------------------------------------------ E
    def iis(self):
        """Фільтр видалення: по черзі прибираємо м'які рядки, поки система лишається
        несумісною. Що лишилося — мінімальна несумісна підсистема."""
        on_eq, on_ub = self._all()
        hard_eq, hard_ub = ~self.soft_eq, ~self.soft_ub
        if not self._feasible(hard_eq, hard_ub):
            return None                       # несумісна вже сама база
        for i in np.where(self.soft_eq)[0]:
            on_eq[i] = False
            if self._feasible(on_eq, on_ub):
                on_eq[i] = True
        for i in np.where(self.soft_ub)[0]:
            on_ub[i] = False
            if self._feasible(on_eq, on_ub):
                on_ub[i] = True
        members = [("eq", i) for i in np.where(on_eq & self.soft_eq)[0]] + \
                  [("ub", i) for i in np.where(on_ub & self.soft_ub)[0]]

        def ok(subset):
            e, u = hard_eq.copy(), hard_ub.copy()
            for kind, i in subset:
                (e if kind == "eq" else u)[i] = True
            return self._feasible(e, u)

        singles = all(ok([s]) for s in members)
        pairs = all(ok(list(p)) for p in itertools.combinations(members, 2)) \
            if len(members) > 2 else None
        names = [(self.lab_eq if k == "eq" else self.lab_ub)[i] for k, i in members]
        return names, singles, pairs

    # ------------------------------------------------------------ F
    def structure(self):
        on_eq, on_ub = self._all()
        implicit, redundant = [], []
        for i in range(self.mu):
            a = self.A_ub[i]
            lo = self._solve(a, on_eq, on_ub)              # min a x на всій множині
            if lo.status == 0 and lo.fun >= self.b_ub[i] - 1e-7:
                implicit.append(i)
            mask = on_ub.copy(); mask[i] = False
            hi = self._solve(-a, on_eq, mask)              # max a x без цього рядка
            if hi.status == 0 and -hi.fun <= self.b_ub[i] + 1e-7:
                redundant.append(i)
        zero_vars = []
        for k in range(self.N):
            e = np.zeros(self.N); e[k] = -1
            r = self._solve(e, on_eq, on_ub)
            if r.status == 0 and -r.fun <= 1e-9:
                zero_vars.append(k)
        rows = [self.A_eq, self.A_ub[implicit], np.eye(self.N)[zero_vars]]
        M = np.vstack([r for r in rows if len(r)]) if any(len(r) for r in rows) else np.zeros((0, self.N))
        dim = self.N - self._rank(M)
        return dict(implicit=[self.lab_ub[i] for i in implicit],
                    redundant=[self.lab_ub[i] for i in redundant],
                    zero_vars=zero_vars, dim=dim)

    # ------------------------------------------------------------ G
    def optimum(self):
        on_eq, on_ub = self._all()
        res = self._solve(self.c, on_eq, on_ub)
        x = res.x
        nnz = int((x > TOL).sum())
        slack = self.b_ub - self.A_ub @ x if self.mu else np.zeros(0)
        active = np.where(slack < 1e-7)[0]
        r_eq = self._rank(self.A_eq)
        bound = self._rank(np.vstack([self.A_eq, self.A_ub[active]])) if (self.me or len(active)) else 0
        degenerate = nnz + (self.mu - len(active)) < r_eq + self.mu
        # єдиність: чи можна зробити додатною хоч одну нульову змінну, не здорожчавши
        zeros = x <= TOL
        unique = True
        if zeros.any():
            obj = -zeros.astype(float)
            r2 = self._solve(obj, on_eq, on_ub,
                             extra_ub=(self.c[None, :], [res.fun + 1e-7]))
            unique = not (r2.status == 0 and -r2.fun > 1e-6)
        duals = []
        if self.me:
            duals += [(self.lab_eq[i], v) for i, v in enumerate(res.eqlin.marginals) if abs(v) > TOL]
        if self.mu:
            duals += [(self.lab_ub[i], v) for i, v in enumerate(res.ineqlin.marginals) if abs(v) > TOL]
        return dict(cost=res.fun, x=x, nnz=nnz, bound=bound,
                    active=[self.lab_ub[i] for i in active],
                    degenerate=degenerate, unique=unique, duals=duals)

    # ------------------------------------------------------------ звіт
    def report(self, title=""):
        p = print
        p("=" * 78)
        p(title)
        p("=" * 78)
        p(f"Змінних: {self.N};  рівностей: {self.me};  нерівностей: {self.mu} "
          f"(м'яких: {int(self.soft_eq.sum()) + int(self.soft_ub.sum())})")

        la = self.linear_algebra()
        p(f"[A] rank(A_eq) = {la['rank']} з {self.me} рядків", end="")
        dep = [self.lab_eq[i] for i in la["redundant"]]
        if dep and la["linearly_consistent"]:
            p(f"  -> лінійно залежні рядки, їх можна викинути без зміни задачі: {dep}")
        elif dep:
            p(f"  -> лінійно залежні рядки: {dep}")
        else:
            p("  -> зайвих рядків немає")
        if not la["linearly_consistent"]:
            p(f"    rank([A_eq|b_eq]) = {la['rank_aug']} > rank(A_eq): рівняння суперечні "
              "вже як лінійна система (Кронекер–Капеллі);\n"
              "    викидати залежні рядки не можна: їхні праві частини не узгоджені з рештою")

        feas = self._feasible(*self._all())
        p(f"[B] Допустимість (фаза 1): {'ТАК' if feas else 'НІ — розв’язку не існує'}")

        if not feas:
            el = self.elastic()
            if el is None:
                p("[C] Несумісна вже сама база (жорсткі рядки) — м'які обмеження не винні")
            else:
                tot, viol = el
                p(f"[C] Ступінь суперечності: мінімальне сумарне порушення = {tot:.4f}")
                for k, v in viol.items():
                    p(f"      порушити «{k}» на {v:.4f}")
            fk = self.farkas()
            if fk:
                cert, lhs, rhs = fk
                p(f"[D] Сертифікат Фаркаша: min(A^T y) = {lhs:.2e} >= 0,  b^T y = {rhs:.4f} < 0")
                p("      обмеження з ненульовою вагою y (сума з цими вагами дає 0 <= від'ємне):")
                for k, v in cert:
                    p(f"        {v:+.3f} · «{k}»")
            ii = self.iis()
            if ii:
                names, singles, pairs = ii
                p(f"[E] Мінімальна несумісна підсистема (IIS) серед м'яких обмежень, {len(names)} шт.:")
                for k in names:
                    p(f"        «{k}»")
                p(f"      кожне з них окремо сумісне з базою: {'так' if singles else 'ні'}")
                if pairs is not None:
                    p(f"      кожна пара сумісна з базою: {'так' if pairs else 'ні'}")
            return

        st = self.structure()
        p(f"[F] Розмірність допустимої множини (вільні ступені свободи): {st['dim']}")
        p(f"      неявні рівності (натягнуті для всіх допустимих x): {st['implicit'] or '—'}")
        p(f"      зайві нерівності (видалення нічого не змінює):    {st['redundant'] or '—'}")
        p(f"      змінні, що завжди = 0: {len(st['zero_vars'])} з {self.N}")
        op = self.optimum()
        p(f"[G] Оптимальна вартість: {op['cost']:.4f}")
        p(f"      ненульових змінних: {op['nnz']}  (межа з рангу активних обмежень: {op['bound']})")
        p(f"      активні нерівності: {op['active'] or '—'}")
        p(f"      вироджений розв'язок: {'так (двоїсті змінні можуть бути неєдиними)' if op['degenerate'] else 'ні'}")
        p(f"      оптимум єдиний: {'так' if op['unique'] else 'ні (є інші плани з тією ж вартістю)'}")
        p("      двоїсті змінні (ціни) ненульові:")
        for k, v in op["duals"]:
            p(f"        «{k}»: {v:+.3f}")
