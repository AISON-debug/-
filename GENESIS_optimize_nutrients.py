import csv
import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np


NUTRIENT_ORDER: tuple[str, ...] = (
    'proteins',
    'saturated',
    'unsaturated',
    'simple',
    'complex',
    'soluble',
    'insoluble',
)
CALORIE_KEY = 'calories'
DEFAULT_CSV_PATH = 'Nutrients DB.csv'
FIBER_KCAL_PER_GRAM = 1.5

# Порядок нутриентов, который учитывается при расчётах (включая калории).
NUTRIENT_VECTOR_KEYS: tuple[str, ...] = (*NUTRIENT_ORDER, CALORIE_KEY)

# Веса нутриентов (относительная значимость).
# Используются в ядре оптимизации и при расчёте RMSE как множители для квадрата ошибки:
#   sum(weight_i * diff_i^2)
# Для калорий отдельный weight не задаём: калории являются производной величиной
# от макроэлементов (с учётом коэффициента для клетчатки) и не должны получать
# отдельную значимость.
RMSE_WEIGHTS: Dict[str, float] = {
    # Приоритеты (по убыванию): белки > простые углеводы > жиры > клетчатка > сложные.
    'proteins': 3.0,
    'simple': 2.5,
    # Жиры представлены двумя измерениями (насыщенные/ненасыщенные),
    # поэтому задаём одинаковую значимость для обоих.
    'saturated': 2.0,
    'unsaturated': 2.0,
    # Клетчатка также разделена на растворимую/нерастворимую.
    'soluble': 1.5,
    'insoluble': 1.5,
    'complex': 1.0,
}
MAX_OPTIMISATION_ROUNDS = 10
NEGATIVE_TOLERANCE = 1e-9


@dataclass
class OptimizationProduct:
    """Представление продукта для расчёта рациона."""

    name: str
    nutrients: Dict[str, float]
    step: float
    max_weight: float
    fix_weight: bool = False
    fixed_weight: float = 0.0

    def resolved_fixed_weight(self) -> float:
        """Вернуть вес для фиксированного продукта, ограниченный допустимыми границами."""
        if not self.fix_weight or self.max_weight <= 0:
            return 0.0
        weight = self.fixed_weight if self.fixed_weight > 0 else self.max_weight
        weight = max(0.0, min(weight, self.max_weight))
        return weight

    def nutrient_value(self, key: str) -> float:
        """Получить содержание нутриента в 100 г продукта."""
        if key == CALORIE_KEY:
            value = self.nutrients.get('calories')
            if value is None:
                value = self.nutrients.get('kcal')
            if value is None:
                value = _compute_calories_from_macros(self.nutrients)
            return float(value or 0.0)
        return float(self.nutrients.get(key, 0.0) or 0.0)


def compute_calories(nutrients: Iterable[float]) -> float:
    """Calculate calories from macronutrient amounts.

    Supports two input layouts:
    - (proteins, fats, digestible_carbs)
    - (proteins, fats, digestible_carbs, fiber_total)
    """
    values = [float(v or 0.0) for v in nutrients]
    if len(values) == 3:
        protein, fat, carbs = values
        return protein * 4 + fat * 9 + carbs * 4
    if len(values) == 4:
        protein, fat, carbs, fiber = values
        return protein * 4 + fat * 9 + carbs * 4 + fiber * FIBER_KCAL_PER_GRAM
    raise ValueError('Expected 3 or 4 nutrient values to compute calories.')


def _compute_calories_from_macros(nutrients: Mapping[str, float]) -> float:
    protein = float(nutrients.get('proteins', 0.0) or 0.0)
    fats = float(nutrients.get('saturated', 0.0) or 0.0) + float(
        nutrients.get('unsaturated', 0.0) or 0.0
    )
    digestible_carbs = float(nutrients.get('simple', 0.0) or 0.0) + float(
        nutrients.get('complex', 0.0) or 0.0
    )
    fiber_total = float(nutrients.get('soluble', 0.0) or 0.0) + float(
        nutrients.get('insoluble', 0.0) or 0.0
    )
    return compute_calories((protein, fats, digestible_carbs, fiber_total))


def _parse_float(value: Optional[str]) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _parse_bool(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'y', 'on'}
    return default


def _residual_share_sequence(start_fraction: float) -> List[float]:
    """Построить последовательность долей остатка с шагом 1% до 100%."""

    try:
        fraction = float(start_fraction or 0.0)
    except (TypeError, ValueError):
        fraction = 0.0

    if not math.isfinite(fraction):
        fraction = 0.0

    fraction = max(0.0, min(1.0, fraction))
    start_percent = fraction * 100.0
    shares: List[float] = []
    seen: set[float] = set()

    def add_share(value: float) -> None:
        key = round(value, 6)
        if key not in seen:
            seen.add(key)
            shares.append(value)

    add_share(fraction)
    next_percent = math.ceil(start_percent)
    for percent in range(int(next_percent), 101):
        share_value = percent / 100.0
        if share_value < fraction:
            continue
        add_share(share_value)

    if not shares:
        shares.append(1.0)

    return shares


def load_product_database(csv_path: str = DEFAULT_CSV_PATH) -> Dict[str, Dict[str, float]]:
    """Загрузить базу продуктов из CSV и вернуть словарь с ключами нутриентов."""
    products: Dict[str, Dict[str, float]] = {}
    with open(csv_path, newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_name = (row.get('Продукт') or '').strip().replace('\ufeff', '')
            if not raw_name:
                continue
            proteins = _parse_float(row.get('Белки'))
            saturated = _parse_float(row.get('Насыщенные'))
            unsaturated = _parse_float(row.get('НЕнасыщенные'))
            simple = _parse_float(row.get('Простые'))
            complex_carbs = _parse_float(row.get('Сложные перевариваемые'))
            soluble = _parse_float(row.get('Растворимая'))
            insoluble = _parse_float(row.get('Нерастворимая'))
            kcal = _parse_float(row.get('ККал'))
            if kcal <= 0:
                kcal = _compute_calories_from_macros(
                    {
                        'proteins': proteins,
                        'saturated': saturated,
                        'unsaturated': unsaturated,
                        'simple': simple,
                        'complex': complex_carbs,
                        'soluble': soluble,
                        'insoluble': insoluble,
                    }
                )
            products[raw_name] = {
                'proteins': proteins,
                'saturated': saturated,
                'unsaturated': unsaturated,
                'simple': simple,
                'complex': complex_carbs,
                'soluble': soluble,
                'insoluble': insoluble,
                'kcal': kcal,
                'calories': kcal,
            }
    return products


def _quantize_to_step(value: float, step: float, maximum: float) -> float:
    if maximum <= 0:
        return 0.0
    value = max(0.0, min(value, maximum))
    if step <= 0:
        return value
    rounded = round(value / step) * step
    if rounded > maximum:
        rounded = math.floor(maximum / step) * step
    return max(0.0, min(rounded, maximum))


def _normalise_targets(raw: Mapping[str, float]) -> Dict[str, float]:
    result = {}
    for key in NUTRIENT_VECTOR_KEYS:
        try:
            result[key] = float(raw.get(key, 0.0) or 0.0)
        except (TypeError, ValueError):
            result[key] = 0.0
    return result


def _prepare_product(entry: Mapping[str, object], product_db: Mapping[str, Dict[str, float]]) -> OptimizationProduct:
    if not isinstance(entry, Mapping):
        raise ValueError('Некорректные данные продукта.')
    name = str(entry.get('name') or '').strip()
    if not name:
        raise ValueError('Не указано название продукта.')

    nutrients_data = entry.get('nutrients')
    if isinstance(nutrients_data, Mapping):
        nutrients = {
            'proteins': _parse_float(nutrients_data.get('proteins')),
            'saturated': _parse_float(nutrients_data.get('saturated')),
            'unsaturated': _parse_float(nutrients_data.get('unsaturated')),
            'simple': _parse_float(nutrients_data.get('simple')),
            'complex': _parse_float(nutrients_data.get('complex')),
            'soluble': _parse_float(nutrients_data.get('soluble')),
            'insoluble': _parse_float(nutrients_data.get('insoluble')),
            'kcal': _parse_float(nutrients_data.get('kcal')),
        }
    else:
        if name not in product_db:
            raise ValueError(f'Продукт "{name}" отсутствует в базе.')
        nutrients = dict(product_db[name])

    if nutrients.get('calories') is None:
        calories = nutrients.get('kcal')
        if not calories or calories <= 0:
            calories = _compute_calories_from_macros(nutrients)
        nutrients['calories'] = float(calories or 0.0)
    else:
        nutrients['calories'] = float(nutrients['calories'] or 0.0)

    step = _parse_float(entry.get('step'))
    max_weight = max(0.0, _parse_float(entry.get('max_weight')))
    fix_weight = _parse_bool(entry.get('fix_weight'))
    fixed_weight = _parse_float(entry.get('fixed_weight'))
    if fix_weight and fixed_weight <= 0:
        fixed_weight = max_weight

    return OptimizationProduct(
        name=name,
        nutrients=nutrients,
        step=max(0.0, step),
        max_weight=max_weight,
        fix_weight=fix_weight,
        fixed_weight=fixed_weight,
    )


def _minimum_variable_weight(product: OptimizationProduct) -> float:
    if product.max_weight <= 0:
        return 0.0
    step = product.step
    if step > 0:
        minimum = min(step, product.max_weight)
    else:
        minimum = min(product.max_weight, 1.0)
    if minimum <= 0:
        return 0.0
    return max(0.0, min(minimum, product.max_weight))


def _build_per_gram_map(products: Sequence[OptimizationProduct]) -> Dict[int, np.ndarray]:
    per_gram: Dict[int, np.ndarray] = {}
    for idx, product in enumerate(products):
        values = [product.nutrient_value(key) / 100.0 for key in NUTRIENT_VECTOR_KEYS]
        per_gram[idx] = np.array(values, dtype=float)
    return per_gram


def _accumulate_totals(
    totals: Dict[str, float],
    per_gram_vector: np.ndarray,
    grams: float,
) -> None:
    for pos, key in enumerate(NUTRIENT_VECTOR_KEYS):
        totals[key] = totals.get(key, 0.0) + float(per_gram_vector[pos] * grams)


def _weighted_rmse(
    totals: Mapping[str, float],
    targets: Mapping[str, float],
) -> float:
    error_sum = 0.0
    count = 0
    for key in NUTRIENT_VECTOR_KEYS:
        if key == CALORIE_KEY:
            # Calories are a derived value (from macros + fiber) and should not
            # influence the optimisation score / RMSE.
            continue
        weight = RMSE_WEIGHTS.get(key, 1.0)
        diff = float(targets.get(key, 0.0) - totals.get(key, 0.0))
        error_sum += weight * diff * diff
        count += 1
    if count == 0:
        return 0.0
    return math.sqrt(error_sum / count)

def _solve_non_negative_system(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    size = vector.shape[0]
    if size == 0:
        return np.zeros(0, dtype=float)

    matrix_active = np.array(matrix, dtype=float)
    vector_active = np.array(vector, dtype=float)
    active_indices = list(range(size))
    solution = np.zeros(size, dtype=float)

    while active_indices:
        if matrix_active.size == 0:
            break
        matrix_to_solve = matrix_active + np.eye(matrix_active.shape[0]) * 1e-12
        try:
            sol_active = np.linalg.solve(matrix_to_solve, vector_active)
        except np.linalg.LinAlgError:
            sol_active = np.linalg.lstsq(matrix_to_solve, vector_active, rcond=None)[0]

        if sol_active.size == 0:
            break

        neg_indices = [i for i, val in enumerate(sol_active) if val < -NEGATIVE_TOLERANCE]
        if not neg_indices:
            sol_active = np.where(sol_active < 0, 0.0, sol_active)
            for idx, val in zip(active_indices, sol_active):
                solution[idx] = float(val)
            return solution

        if len(neg_indices) == len(active_indices):
            return solution

        keep_mask = [i for i in range(len(active_indices)) if i not in neg_indices]
        if not keep_mask:
            return solution

        active_indices = [active_indices[i] for i in keep_mask]
        matrix_active = matrix_active[np.ix_(keep_mask, keep_mask)]
        vector_active = vector_active[keep_mask]

    return solution


def _run_iterative_optimisation(
    ordered_indices: Sequence[int],
    per_gram_map: Mapping[int, np.ndarray],
    residual: Mapping[str, float],
    capacities: Mapping[int, float],
    steps: Mapping[int, float],
    residual_fraction: float,
) -> Dict[int, float]:
    if not ordered_indices:
        return {}

    residual_vec = {key: float(residual.get(key, 0.0)) for key in NUTRIENT_VECTOR_KEYS}
    additions = {idx: 0.0 for idx in ordered_indices}
    active = list(ordered_indices)
    iteration = 0
    weight_vector = np.array([RMSE_WEIGHTS.get(key, 1.0) for key in NUTRIENT_VECTOR_KEYS], dtype=float)

    while active and iteration < MAX_OPTIMISATION_ROUNDS:
        filtered: List[int] = []
        for idx in active:
            step = steps.get(idx, 0.0)
            remaining = max(0.0, capacities.get(idx, 0.0) - additions[idx])
            if step > 0 and remaining >= step / 2:
                filtered.append(idx)
        active = filtered
        if not active:
            break

        per_gram_matrix = np.stack([per_gram_map[idx] for idx in active])
        target_scaled = np.array(
            [residual_vec[key] * residual_fraction for key in NUTRIENT_VECTOR_KEYS],
            dtype=float,
        )
        weighted_matrix = np.nan_to_num(per_gram_matrix * weight_vector, nan=0.0, posinf=0.0, neginf=0.0)
        target_scaled = np.nan_to_num(target_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        b_vec = np.sum(weighted_matrix * target_scaled, axis=1)
        gram_matrix = np.nan_to_num(weighted_matrix @ per_gram_matrix.T, nan=0.0, posinf=0.0, neginf=0.0)

        solution = _solve_non_negative_system(gram_matrix, b_vec)
        if solution.size == 0:
            break

        any_positive = False
        for position, idx in enumerate(active):
            grams = float(solution[position])
            if not math.isfinite(grams) or grams <= 0:
                continue
            remaining_capacity = max(0.0, capacities.get(idx, 0.0) - additions[idx])
            if remaining_capacity <= 0:
                continue
            if grams > remaining_capacity:
                grams = remaining_capacity

            step = steps.get(idx, 0.0)
            if step > 0:
                grams = _quantize_to_step(grams, step, remaining_capacity)
            else:
                grams = max(0.0, min(grams, remaining_capacity))

            if grams <= 0:
                continue

            additions[idx] += grams
            any_positive = True

            per_gram_vector = per_gram_map[idx]
            for pos, key in enumerate(NUTRIENT_VECTOR_KEYS):
                residual_vec[key] -= float(per_gram_vector[pos] * grams)

        if not any_positive:
            break

        iteration += 1

    return {idx: additions[idx] for idx in ordered_indices if additions[idx] > 0}


def optimise_diet(
    products: Sequence[OptimizationProduct],
    targets: Mapping[str, float],
    run_count: int,
    residual_share: float,
    allow_zero_weights: bool = True,
) -> Dict[str, object]:
    if not products:
        raise ValueError('Список продуктов для оптимизации пуст.')
    if run_count <= 0:
        raise ValueError('Количество прогонов должно быть положительным.')

    targets_map = _normalise_targets(targets)
    per_gram_map = _build_per_gram_map(products)

    base_totals = {key: 0.0 for key in NUTRIENT_VECTOR_KEYS}
    base_weights: Dict[int, float] = {}
    capacities: Dict[int, float] = {}
    steps: Dict[int, float] = {}
    variable_indices: List[int] = []

    for idx, product in enumerate(products):
        step_value = max(0.0, product.step)
        steps[idx] = step_value
        max_weight = max(0.0, product.max_weight)
        base_weight = 0.0
        if product.fix_weight:
            base_weight = product.resolved_fixed_weight()
        elif not allow_zero_weights:
            base_weight = _minimum_variable_weight(product)
        base_weight = max(0.0, min(base_weight, max_weight))
        base_weights[idx] = base_weight
        remaining_capacity = max(0.0, max_weight - base_weight)
        capacities[idx] = remaining_capacity
        if base_weight > 0:
            _accumulate_totals(base_totals, per_gram_map[idx], base_weight)
        if not product.fix_weight and remaining_capacity > 0:
            variable_indices.append(idx)

    residual_vector = {
        key: targets_map.get(key, 0.0) - base_totals.get(key, 0.0)
        for key in NUTRIENT_VECTOR_KEYS
    }
    residual_sequence = _residual_share_sequence(residual_share)

    best_totals = dict(base_totals)
    best_score = _weighted_rmse(best_totals, targets_map)
    best_run = 0
    best_share = residual_sequence[0] if residual_sequence else 1.0
    best_additions: Dict[int, float] = {}
    best_run_base_jitter: Dict[int, float] = {}

    history_entries: List[Dict[str, object]] = []

    def build_weight_vector(run_base_jitter: Mapping[int, float], additions: Mapping[int, float]) -> List[float]:
        weights = []
        for idx, product in enumerate(products):
            total_weight = (
                base_weights.get(idx, 0.0)
                + float(run_base_jitter.get(idx, 0.0) or 0.0)
                + float(additions.get(idx, 0.0) or 0.0)
            )
            weights.append(min(max(0.0, total_weight), product.max_weight))
        return weights

    def record_history(
        share_value: float,
        run_index: int,
        score_value: float,
        run_base_jitter: Optional[Mapping[int, float]] = None,
        additions: Optional[Mapping[int, float]] = None,
    ) -> None:
        weight_vector = build_weight_vector(run_base_jitter or {}, additions or {})
        history_entries.append(
            {
                'residual_share': round(float(max(0.0, min(1.0, share_value))), 6),
                'run': int(run_index),
                'rmse': round(float(score_value), 6),
                'cell_weights': [round(float(value), 6) for value in weight_vector],
            }
        )

    initial_share = residual_sequence[0] if residual_sequence else max(0.0, min(1.0, residual_share))
    record_history(initial_share, 0, best_score, {}, {})

    def apply_random_start(
        run_totals: Dict[str, float],
        run_residual: Dict[str, float],
        run_capacities: Dict[int, float],
        rng: random.Random,
    ) -> Dict[int, float]:
        """Слегка рандомизировать стартовые условия для прогона.

        Исторически run_count отличался только shuffle-ом списка продуктов, но текущий
        мат. метод почти инвариантен к порядку, поэтому RMSE по прогонам получается
        «плоским». Чтобы run_count действительно означал разные сценарии, добавляем
        маленькую стартовую «затравку» (несколько шагов веса) для случайных продуктов.
        """
        if not variable_indices:
            return {}

        # Небольшая, контролируемая затравка: максимум 3 продукта по 1 шагу каждый.
        candidates = list(variable_indices)
        rng.shuffle(candidates)
        k = min(3, len(candidates))
        if k <= 0:
            return {}

        jitter: Dict[int, float] = {}
        for idx in candidates[:k]:
            step = steps.get(idx, 0.0)
            if step <= 0:
                continue
            remaining = max(0.0, run_capacities.get(idx, 0.0))
            grams = min(step, remaining)
            if grams <= 0:
                continue
            jitter[idx] = jitter.get(idx, 0.0) + grams
            run_capacities[idx] = max(0.0, remaining - grams)

            per_gram_vector = per_gram_map[idx]
            _accumulate_totals(run_totals, per_gram_vector, grams)
            for pos, key in enumerate(NUTRIENT_VECTOR_KEYS):
                run_residual[key] -= float(per_gram_vector[pos] * grams)

        return jitter

    if variable_indices:
        rng = random.Random()
        for share in residual_sequence:
            share = max(0.0, min(1.0, share))
            for run_index in range(1, run_count + 1):
                # Для каждого прогона создаём копии стартового состояния и слегка
                # меняем их, чтобы прогон реально давал другой сценарий.
                run_totals = dict(base_totals)
                run_residual = dict(residual_vector)
                run_capacities = dict(capacities)
                # Первый прогон (run_index=1) оставляем детерминированным: это важно,
                # чтобы run_count=1 сохранял прежнее поведение и чтобы "рандомизация"
                # не могла ухудшить качество при любом run_count.
                run_base_jitter: Dict[int, float] = {}
                if run_index > 1:
                    run_base_jitter = apply_random_start(run_totals, run_residual, run_capacities, rng)

                shuffled = list(variable_indices)
                if run_index > 1:
                    rng.shuffle(shuffled)
                additions = _run_iterative_optimisation(
                    shuffled,
                    per_gram_map,
                    run_residual,
                    run_capacities,
                    steps,
                    share,
                )
                totals = dict(run_totals)
                for idx, grams in additions.items():
                    _accumulate_totals(totals, per_gram_map[idx], grams)
                score = _weighted_rmse(totals, targets_map)
                record_history(share, run_index, score, run_base_jitter, additions)
                if score + 1e-9 < best_score:
                    best_score = score
                    best_run = run_index
                    best_share = share
                    best_totals = totals
                    best_additions = additions
                    best_run_base_jitter = run_base_jitter

    weight_summary = []
    for idx, product in enumerate(products):
        total_weight = (
            base_weights.get(idx, 0.0)
            + best_run_base_jitter.get(idx, 0.0)
            + best_additions.get(idx, 0.0)
        )
        total_weight = min(total_weight, product.max_weight)
        weight_summary.append({'name': product.name, 'weight': round(total_weight, 2)})

    result_totals = {key: round(best_totals.get(key, 0.0), 4) for key in NUTRIENT_VECTOR_KEYS}

    return {
        'rmse': round(float(best_score), 6),
        'run': best_run,
        'residual_share': round(float(best_share), 6),
        'weights': weight_summary,
        'totals': result_totals,
        'history': history_entries,
    }


def _totals_from_weights(weights: Sequence[float], per_gram_map: Mapping[int, np.ndarray]) -> Dict[str, float]:
    totals = {key: 0.0 for key in NUTRIENT_VECTOR_KEYS}
    for idx, grams in enumerate(weights):
        if grams <= 0:
            continue
        _accumulate_totals(totals, per_gram_map[idx], grams)
    return totals


def _weighted_rmse_vector(totals_vec: np.ndarray, targets_vec: np.ndarray) -> float:
    error_sum = 0.0
    count = 0
    for pos, key in enumerate(NUTRIENT_VECTOR_KEYS):
        if key == CALORIE_KEY:
            continue
        diff = float(targets_vec[pos] - totals_vec[pos])
        weight = RMSE_WEIGHTS.get(key, 1.0)
        error_sum += weight * diff * diff
        count += 1
    if count == 0:
        return 0.0
    return math.sqrt(error_sum / count)


def smart_round_from_continuous(
    x_cont: Sequence[float],
    products: Sequence[OptimizationProduct],
    per_gram_map: Mapping[int, np.ndarray],
    targets_map: Mapping[str, float],
    top_M: int = 15,
    beam_K: int = 200,
) -> List[float]:
    if not x_cont:
        return []

    start = [float(v or 0.0) for v in x_cont]
    for idx, product in enumerate(products):
        start[idx] = min(max(0.0, start[idx]), max(0.0, product.max_weight))

    free_indices = [idx for idx, product in enumerate(products) if not product.fix_weight and product.max_weight > 0]
    free_indices.sort(key=lambda idx: abs(start[idx]), reverse=True)
    selected = free_indices[: max(1, top_M)] if free_indices else []

    if not selected:
        return start

    targets_vec = np.array([float(targets_map.get(key, 0.0)) for key in NUTRIENT_VECTOR_KEYS], dtype=float)
    states: List[tuple[float, List[float], np.ndarray]] = []
    totals = _totals_from_weights(start, per_gram_map)
    totals_vec = np.array([totals.get(key, 0.0) for key in NUTRIENT_VECTOR_KEYS], dtype=float)
    states.append((_weighted_rmse_vector(totals_vec, targets_vec), list(start), totals_vec))

    for idx in selected:
        product = products[idx]
        step = max(0.0, float(product.step or 0.0))
        max_weight = max(0.0, float(product.max_weight or 0.0))
        if step <= 0 or max_weight <= 0:
            continue

        ratio = start[idx] / step
        candidate_values = {
            min(max_weight, max(0.0, math.floor(ratio) * step)),
            min(max_weight, max(0.0, round(ratio) * step)),
            min(max_weight, max(0.0, math.ceil(ratio) * step)),
        }

        expanded: List[tuple[float, List[float], np.ndarray]] = []
        for _, weights_state, totals_state in states:
            old_weight = weights_state[idx]
            for candidate in candidate_values:
                if abs(candidate - old_weight) <= 1e-12:
                    new_weights = list(weights_state)
                    new_totals = np.array(totals_state, copy=True)
                else:
                    delta = candidate - old_weight
                    new_weights = list(weights_state)
                    new_weights[idx] = candidate
                    new_totals = totals_state + per_gram_map[idx] * delta
                score = _weighted_rmse_vector(new_totals, targets_vec)
                expanded.append((score, new_weights, new_totals))

        expanded.sort(key=lambda item: item[0])
        states = expanded[: max(1, beam_K)]

    return list(states[0][1])


def local_search_discrete(
    start_grams: Sequence[float],
    products: Sequence[OptimizationProduct],
    per_gram_map: Mapping[int, np.ndarray],
    targets_map: Mapping[str, float],
    max_iter: int = 500,
    max_neighbors: int = 300,
    enable_swap: bool = True,
    tabu_size: int = 200,
) -> tuple[List[float], List[Dict[str, float]]]:
    if not start_grams:
        return [], []

    current = [float(v or 0.0) for v in start_grams]
    totals = _totals_from_weights(current, per_gram_map)
    totals_vec = np.array([totals.get(key, 0.0) for key in NUTRIENT_VECTOR_KEYS], dtype=float)
    targets_vec = np.array([float(targets_map.get(key, 0.0)) for key in NUTRIENT_VECTOR_KEYS], dtype=float)

    best = list(current)
    best_totals_vec = np.array(totals_vec, copy=True)
    best_rmse = _weighted_rmse_vector(totals_vec, targets_vec)
    iteration_history: List[Dict[str, float]] = [{'iter': 0, 'rmse': round(float(best_rmse), 6)}]

    free_indices = [idx for idx, product in enumerate(products) if not product.fix_weight]
    tabu_moves: List[str] = []
    tabu_set: set[str] = set()

    for iteration in range(1, max_iter + 1):
        best_candidate = None
        best_candidate_rmse = best_rmse
        neighbors_checked = 0

        for idx in free_indices:
            step = max(0.0, float(products[idx].step or 0.0))
            if step <= 0:
                continue
            for delta in (-step, step):
                move_key = f"s:{idx}:{delta:.6f}"
                if move_key in tabu_set:
                    continue
                candidate = current[idx] + delta
                if candidate < -1e-9 or candidate > products[idx].max_weight + 1e-9:
                    continue
                candidate = min(max(0.0, candidate), products[idx].max_weight)
                delta_applied = candidate - current[idx]
                if abs(delta_applied) <= 1e-12:
                    continue
                totals_candidate = totals_vec + per_gram_map[idx] * delta_applied
                rmse_candidate = _weighted_rmse_vector(totals_candidate, targets_vec)
                neighbors_checked += 1
                if rmse_candidate + 1e-12 < best_candidate_rmse:
                    best_candidate_rmse = rmse_candidate
                    best_candidate = ('single', idx, delta_applied, totals_candidate, move_key)
                if neighbors_checked >= max_neighbors:
                    break
            if neighbors_checked >= max_neighbors:
                break

        if enable_swap and neighbors_checked < max_neighbors:
            for i_pos, idx_i in enumerate(free_indices):
                step_i = max(0.0, float(products[idx_i].step or 0.0))
                if step_i <= 0:
                    continue
                for idx_j in free_indices[i_pos + 1 :]:
                    step_j = max(0.0, float(products[idx_j].step or 0.0))
                    if step_j <= 0:
                        continue
                    for dir_i, dir_j in ((step_i, -step_j), (-step_i, step_j)):
                        move_key = f"w:{idx_i}:{idx_j}:{dir_i:.6f}:{dir_j:.6f}"
                        if move_key in tabu_set:
                            continue
                        cand_i = current[idx_i] + dir_i
                        cand_j = current[idx_j] + dir_j
                        if cand_i < -1e-9 or cand_i > products[idx_i].max_weight + 1e-9:
                            continue
                        if cand_j < -1e-9 or cand_j > products[idx_j].max_weight + 1e-9:
                            continue
                        delta_i = min(max(0.0, cand_i), products[idx_i].max_weight) - current[idx_i]
                        delta_j = min(max(0.0, cand_j), products[idx_j].max_weight) - current[idx_j]
                        if abs(delta_i) <= 1e-12 and abs(delta_j) <= 1e-12:
                            continue
                        totals_candidate = totals_vec + per_gram_map[idx_i] * delta_i + per_gram_map[idx_j] * delta_j
                        rmse_candidate = _weighted_rmse_vector(totals_candidate, targets_vec)
                        neighbors_checked += 1
                        if rmse_candidate + 1e-12 < best_candidate_rmse:
                            best_candidate_rmse = rmse_candidate
                            best_candidate = ('swap', idx_i, idx_j, delta_i, delta_j, totals_candidate, move_key)
                        if neighbors_checked >= max_neighbors:
                            break
                    if neighbors_checked >= max_neighbors:
                        break
                if neighbors_checked >= max_neighbors:
                    break

        if best_candidate is None:
            break

        if best_candidate[0] == 'single':
            _, idx, delta, totals_new, move_key = best_candidate
            current[idx] += delta
            totals_vec = totals_new
        else:
            _, idx_i, idx_j, delta_i, delta_j, totals_new, move_key = best_candidate
            current[idx_i] += delta_i
            current[idx_j] += delta_j
            totals_vec = totals_new

        tabu_moves.append(move_key)
        tabu_set.add(move_key)
        if len(tabu_moves) > tabu_size:
            oldest = tabu_moves.pop(0)
            tabu_set.discard(oldest)

        current_rmse = _weighted_rmse_vector(totals_vec, targets_vec)
        iteration_history.append({'iter': iteration, 'rmse': round(float(current_rmse), 6)})
        if current_rmse + 1e-12 < best_rmse:
            best_rmse = current_rmse
            best = list(current)
            best_totals_vec = np.array(totals_vec, copy=True)
        else:
            break

    _ = best_totals_vec
    return best, iteration_history


def apply_variant_b_to_solution(
    baseline_solution: Sequence[float],
    products: Sequence[OptimizationProduct],
    per_gram_map: Mapping[int, np.ndarray],
    targets_map: Mapping[str, float],
) -> tuple[List[float], float, List[Dict[str, float]]]:
    baseline_weights = [float(v or 0.0) for v in baseline_solution]
    baseline_totals = _totals_from_weights(baseline_weights, per_gram_map)
    baseline_rmse = _weighted_rmse(baseline_totals, targets_map)

    rounded = smart_round_from_continuous(
        baseline_weights,
        products,
        per_gram_map,
        targets_map,
        top_M=15,
        beam_K=200,
    )
    improved_weights, local_history = local_search_discrete(
        rounded,
        products,
        per_gram_map,
        targets_map,
        max_iter=500,
        max_neighbors=300,
        enable_swap=True,
        tabu_size=200,
    )

    improved_totals = _totals_from_weights(improved_weights, per_gram_map)
    improved_rmse = _weighted_rmse(improved_totals, targets_map)
    if improved_rmse <= baseline_rmse + 1e-12:
        return improved_weights, improved_rmse, local_history
    return baseline_weights, baseline_rmse, [{'iter': 0, 'rmse': round(float(baseline_rmse), 6)}]


def optimize_from_payload_compare(
    payload: Dict[str, object],
    product_db: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, object]:
    baseline = optimize_from_payload(payload, product_db=product_db)

    targets_map = _normalise_targets(baseline.get('targets', {}))
    products_payload = payload.get('products') if isinstance(payload, dict) else None
    if not isinstance(products_payload, list) or not products_payload:
        raise ValueError('Список продуктов пуст.')
    if product_db is None:
        product_db = load_product_database()
    products = [_prepare_product(item, product_db) for item in products_payload]
    per_gram_map = _build_per_gram_map(products)

    name_to_index = {product.name: idx for idx, product in enumerate(products)}
    base_weights = [0.0] * len(products)
    for row in baseline.get('weights', []):
        if not isinstance(row, Mapping):
            continue
        name = str(row.get('name', ''))
        idx = name_to_index.get(name)
        if idx is None:
            continue
        base_weights[idx] = float(row.get('weight', 0.0) or 0.0)

    history_entries = baseline.get('history', []) if isinstance(baseline.get('history'), list) else []
    if not history_entries:
        history_entries = [
            {
                'residual_share': baseline.get('residual_share', 0.0),
                'run': baseline.get('run', 0),
                'rmse': baseline.get('rmse', 0.0),
                'cell_weights': list(base_weights),
            }
        ]
    variant_history: List[Dict[str, object]] = []
    variant_local_history: List[Dict[str, object]] = []

    best_variant_rmse = float(baseline.get('rmse', 0.0) or 0.0)
    best_variant_weights = list(base_weights)
    best_variant_entry = {'run': baseline.get('run', 0), 'residual_share': baseline.get('residual_share', 0.0)}

    for entry in history_entries:
        share = float(entry.get('residual_share', 0.0) or 0.0) if isinstance(entry, Mapping) else 0.0
        run_value = int(entry.get('run', 0) or 0) if isinstance(entry, Mapping) else 0
        entry_weights = list(base_weights)
        if isinstance(entry, Mapping) and isinstance(entry.get('cell_weights'), list):
            raw = entry.get('cell_weights')
            if len(raw) == len(products):
                entry_weights = [float(v or 0.0) for v in raw]
        improved_weights, rmse_b, local_hist = apply_variant_b_to_solution(
            entry_weights,
            products,
            per_gram_map,
            targets_map,
        )
        variant_history.append(
            {
                'residual_share': round(float(max(0.0, min(1.0, share))), 6),
                'run': int(run_value),
                'rmse': round(float(rmse_b), 6),
            }
        )
        variant_local_history.append(
            {
                'residual_share': round(float(max(0.0, min(1.0, share))), 6),
                'run': int(run_value),
                'iterations': local_hist,
            }
        )
        if rmse_b + 1e-12 < best_variant_rmse:
            best_variant_rmse = rmse_b
            best_variant_weights = improved_weights
            best_variant_entry = {'run': run_value, 'residual_share': share}

    variant_totals = _totals_from_weights(best_variant_weights, per_gram_map)
    variant_weights_summary = [
        {'name': product.name, 'weight': round(float(best_variant_weights[idx]), 2)}
        for idx, product in enumerate(products)
    ]
    variant_result = {
        'rmse': round(float(best_variant_rmse), 6),
        'run': int(best_variant_entry.get('run', 0)),
        'residual_share': round(float(best_variant_entry.get('residual_share', 0.0) or 0.0), 6),
        'weights': variant_weights_summary,
        'totals': {key: round(float(variant_totals.get(key, 0.0)), 4) for key in NUTRIENT_VECTOR_KEYS},
        'history': variant_history,
        'history_b': variant_local_history,
        'targets': targets_map,
        'allow_zero_weights': baseline.get('allow_zero_weights', True),
    }

    if variant_result['rmse'] > baseline.get('rmse', variant_result['rmse']) + 1e-9:
        variant_result['rmse'] = baseline['rmse']
        variant_result['run'] = baseline.get('run', 0)
        variant_result['residual_share'] = baseline.get('residual_share', 0.0)
        variant_result['weights'] = baseline.get('weights', [])
        variant_result['totals'] = baseline.get('totals', {})

    return {
        'baseline': baseline,
        'variant_b': variant_result,
    }


def optimize_from_payload(
    payload: Dict[str, object],
    product_db: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, object]:
    if not isinstance(payload, dict):
        raise ValueError('Некорректные данные запроса.')

    if product_db is None:
        product_db = load_product_database()

    targets_raw = payload.get('targets')
    if not isinstance(targets_raw, Mapping):
        raise ValueError('Целевые значения не переданы.')
    targets = _normalise_targets(targets_raw)

    try:
        run_count = int(payload.get('run_count', 10))
    except (TypeError, ValueError):
        run_count = 10
    if run_count <= 0:
        raise ValueError('Количество прогонов должно быть положительным.')

    residual_share = payload.get('residual_share', 0.0)
    try:
        residual_share = float(residual_share)
    except (TypeError, ValueError):
        residual_share = 0.0

    allow_zero_weights = _parse_bool(payload.get('allow_zero_weights'), default=True)

    products_payload = payload.get('products')
    if not isinstance(products_payload, list) or not products_payload:
        raise ValueError('Список продуктов пуст.')

    products = [_prepare_product(item, product_db) for item in products_payload]

    result = optimise_diet(
        products,
        targets,
        run_count=run_count,
        residual_share=residual_share,
        allow_zero_weights=allow_zero_weights,
    )
    result['targets'] = targets
    result['allow_zero_weights'] = allow_zero_weights
    return result


def main() -> None:
    sample_products = [
        OptimizationProduct(
            name='Sample Product',
            nutrients={
                'proteins': 20,
                'saturated': 5,
                'unsaturated': 5,
                'simple': 10,
                'complex': 40,
                'soluble': 5,
                'insoluble': 5,
                'kcal': 350,
                'calories': 350,
            },
            step=10,
            max_weight=200,
        )
    ]
    sample_targets = {key: 50 for key in NUTRIENT_ORDER}
    sample_targets[CALORIE_KEY] = 2000
    result = optimise_diet(sample_products, sample_targets, run_count=5, residual_share=0.5)
    print(result)


if __name__ == '__main__':
    main()
