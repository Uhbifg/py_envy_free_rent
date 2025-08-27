from typing import List, Dict, Any, Tuple
import math

class EnvyFreeError(Exception):
    pass

def _hungarian_maximize(a: List[List[float]]) -> List[int]:
    """
    Венгерский алгоритм для максимизации суммы назначений.
    Возвращает perm p такой, что суммарно max sum_i a[i][p[i]].
    Реализация через классическую венгерскую схему, но на максимизацию
    (преобразуем к задаче минимизации, вычтя из максимума).
    """
    n = len(a)
    if n == 0 or any(len(row) != n for row in a):
        raise ValueError("bids must be a non-empty square matrix")
    maxv = max(max(row) for row in a)
    cost = [[maxv - a[i][j] for j in range(n)] for i in range(n)]

    # Венгерский (минимизация cost)
    u = [0.0]*(n+1)
    v = [0.0]*(n+1)
    p = [0]*(n+1)
    way = [0]*(n+1)
    for i in range(1, n+1):
        p[0] = i
        j0 = 0
        minv = [math.inf]*(n+1)
        used = [False]*(n+1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, n+1):
                if not used[j]:
                    cur = cost[i0-1][j-1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n+1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        # восстанавливаем паросочетание
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    # p[j] — строка, сопоставленная столбцу j
    # построим перестановку: для строки i найдём столбец j
    perm = [0]*n
    for j in range(1, n+1):
        if p[j] == 0:
            continue
        i = p[j]-1
        perm[i] = j-1
    return perm

def envy_free_final_prices(
    bids: List[List[float]],
    total_cost: float,
    assignment: List[int] = None,
) -> Dict[str, Any]:
    """
    Рассчитывает финальные цены (скидки и платежи) для беззавистного дележа
    по процедуре Haake–Raith–Su (ex-ante payments + равномерная раздача остатка).

    Вход:
        bids: n×n матрица оценок (деньги за пакеты). Строки — игроки, столбцы — пакеты.
        total_cost: суммарная стоимость проекта C.
        assignment: необязательная перестановка длины n: assignment[i] = столбец для игрока i.
                    Если не задано, будет найдено утилитарное назначение (макс. сумма диагонали).

    Выход (dict):
        {
          'assignment': List[int],   # перестановка столбцов (какой пакет у какого игрока)
          'initial_payments': List[float],  # стартовые платежи (диагональ после перестановки)
          'discounts': List[float],  # итоговые скидки (включая равномерный добросып)
          'final_costs': List[float],# финальные цены = initial - discounts
          'surplus': float,          # профицит до компенсаций = sum(initial) - total_cost
          'rounds': int,             # число компенсационных раундов
          'assessment_matrix': List[List[float]]  # финальная A после компенсаций и добросыпа
        }

    Замечания:
    - Предполагаются квазилинейные полезности, линейность по деньгам и «квалификация» игроков
      (сумма их оценок на все пакеты не меньше C), чтобы профицита хватило на компенсации.
    - Алгоритм делает ровно то, что описано в оригинальной статье: раунды компенсаций по максимуму зависти
      к не-завидующим, затем равное распределение остатка профицита. См. пример на 4×4 в статье.
    """
    n = len(bids)
    if n == 0 or any(len(row) != n for row in bids):
        raise ValueError("bids must be a non-empty square matrix")

    # 1) Утилитарное назначение
    if assignment is None:
        assignment = _hungarian_maximize(bids)
    if len(assignment) != n or sorted(assignment) != list(range(n)):
        raise ValueError("assignment must be a permutation of 0..n-1")

    # Переставим столбцы так, чтобы назначение стало диагональю
    # Сохраним исходные индексы столбцов для отчёта
    perm = assignment[:]  # столбец для i-й строки
    # постров матрицу в «диагональном виде» и обратное отображение col->pos
    col_to_pos = {perm[i]: i for i in range(n)}
    B = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            # столбец j в исходной матрице переезжает в позицию col_to_pos[j]
            B[i][col_to_pos[j]] = bids[i][j]

    # Теперь полезно договориться, что диагональ — это выбранные пакеты
    # Стартовые платежи — диагональные заявки выбранных игроков
    initial = [B[i][i] for i in range(n)]
    M = sum(initial)
    surplus = M - total_cost

    if surplus < -1e-9:
        raise EnvyFreeError(
            f"Недостаточно средств: сумма заявок {M:.6g} меньше C={total_cost:.6g}"
        )

    # 2) Матрица оценок «пакет минус цена» с учётом скидок
    discounts = [0.0]*n  # d_j
    # A[i][j] = B[i][j] - price_j ; price_j = initial[j] - discounts[j]
    def compute_assessment():
        A = [[0.0]*n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                A[i][j] = B[i][j] - (initial[j] - discounts[j])
        return A

    A = compute_assessment()

    # Вспомогательные: кто «не завидует» сейчас?
    # «Не завидует» = в своей строке максимум достигается на диагонали (разрешаем равенство)
    def non_envious_rows(A) -> List[bool]:
        res = [False]*n
        for i in range(n):
            row = A[i]
            m = max(row)
            res[i] = (abs(row[i] - m) <= 1e-12)
        return res

    rounds = 0
    # 3–4) Компенсационные раунды
    # В каждом раунде находим всех i, чей argmax — j, где j «не завидует».
    # Выдаём Δ_i = A[i][j] - A[i][i] (сделать ничью) одномоментно всем в наборе.
    while True:
        ne = non_envious_rows(A)
        if all(ne):
            break
        # индексы не завидующих (к ним можно «прижиматься»)
        NE = {j for j, flag in enumerate(ne) if flag}
        # кандидаты на компенсацию в этом раунде
        to_compensate: List[Tuple[int, int, float]] = []
        for i in range(n):
            row = A[i]
            j_star = max(range(n), key=lambda j: row[j])
            if j_star != i and j_star in NE:
                delta = row[j_star] - row[i]
                if delta > 1e-12:
                    to_compensate.append((i, j_star, delta))

        if not to_compensate:
            # Теоретически такого быть не должно (всегда есть хотя бы один NE),
            # но если все завидуют завидующим — сделаем один «слой» компенсаций
            # к тем, кто имеет локальный максимум.
            # Однако корректная процедура говорит: таких не будет.
            # Бросим информативное исключение.
            raise EnvyFreeError("Не удалось найти корректный набор для компенсации в раунде.")

        # Выдаём всем сразу
        for (i, j_star, delta) in to_compensate:
            discounts[i] += delta

        A = compute_assessment()
        rounds += 1
        if rounds > n-1 + n+5:
            # Очень консервативный предохранитель (теор. максимум n-1).
            raise EnvyFreeError("Слишком много раундов компенсаций — проверьте входные данные.")

    # 5) Равномерное распределение остатка профицита
    spent = sum(discounts)
    remaining = surplus - spent
    if remaining < -1e-9:
        # Теорема 4 гарантирует, что при квалификации игроков этого не случится
        raise EnvyFreeError(
            f"Компенсации превысили профицит на {-(remaining):.6g}. "
            "Нарушена квалификация (суммы оценок по столбцам должны быть ≥ C)."
        )
    add = 0.0
    if remaining > 1e-12:
        add = remaining / n
        for j in range(n):
            discounts[j] += add
        A = compute_assessment()

    final_costs = [initial[j] - discounts[j] for j in range(n)]

    # Возврат в исходную нумерацию столбцов (пакетов)
    # Сейчас диагональ соответствует позициям 0..n-1; позиция k — это исходный столбец col,
    # такой что col_to_pos[col] = k. Нам важно сообщить assignment в исходных индексах.
    # Мы уже храним assignment как «исходный столбец для i-ой строки».
    result = {
        "assignment": assignment[:],
        "initial_payments": initial,
        "discounts": discounts,
        "final_costs": final_costs,
        "surplus": surplus,
        "rounds": rounds,
        "assessment_matrix": A,
    }
    return result

    # Демо из статьи (Табл. 1): 4 игрока, C = 100
bids = np.array([
    [690, 640, 680, 510],   # B
    [634, 634, 700, 534],   # K
    [700, 637, 673, 490],   # C
    [690, 613, 654, 543]    # Г
])

C = 2500
out = envy_free_final_prices(bids, C)  # assignment подберётся автоматически
names = {0: "В", 1: "К", 2: "С", 3: "Г"}
rooms = {0: "solo", 1: "norm", 2: "big", 3: "soft"}

print("Распределение комнат:")
for player, room in enumerate(out["assignment"]):
    print(f"Игрок {names[player]} получает комнату {rooms[room]}")

print("\nПлатежи по шагам:")
for player in range(len(out["assignment"])):
    print(
        f"Игрок {names[player]} ({rooms[out['assignment'][player]]}): "
        f"начальная цена = {out['initial_payments'][player]}, "
        f"скидка = {out['discounts'][player]}, "
        f"финальная цена = {out['final_costs'][player]}"
    )

print(f"\nСуммарный профицит: {out['surplus']}")
print(f"Число раундов компенсаций: {out['rounds']}")

