import json
import shutil
from pathlib import Path
import importlib

import pytest

FIELDNAMES = ["Продукт","Белки","Насыщенные","НЕнасыщенные","Простые",
              "Сложные перевариваемые","Растворимая","Нерастворимая",
              "ККал","Макс. порций","Шаг"]
INPUT_FIELDS = [f for f in FIELDNAMES if f != "ККал"]


def calc_kcal(data: dict) -> float:
    g = lambda k: float(data[k])
    return round(
        g("Белки") * 4
        + (g("Насыщенные") + g("НЕнасыщенные")) * 9
        + (g("Простые") + g("Сложные перевариваемые")) * 4
        + (g("Растворимая") + g("Нерастворимая")) * 1.5,
        2,
    )

@pytest.fixture
def client(tmp_path, monkeypatch):
    src = Path(__file__).with_name('Nutrients DB.csv')
    dst = tmp_path / 'db.csv'
    shutil.copy(src, dst)
    monkeypatch.setenv('NUTRIENTS_DB', str(dst))
    import app
    importlib.reload(app)
    return app.app.test_client()


def sample_product(name):
    return {fn: '1' for fn in INPUT_FIELDS} | {"Продукт": name}


def test_crud_flow(client):
    resp = client.get('/api/products')
    assert resp.status_code == 200
    data = resp.get_json()
    base_count = len(data)

    new_prod = sample_product('Тест')
    resp = client.post('/api/products', json=new_prod)
    assert resp.status_code == 201

    resp = client.get('/api/products')
    products = resp.get_json()
    assert len(products) == base_count + 1
    created = next(p for p in products if p['Продукт'] == 'Тест')
    assert created['ККал'] == f"{calc_kcal(new_prod):.2f}"

    updated = sample_product('Тест')
    updated['Белки'] = '2'
    resp = client.put('/api/products/Тест', json=updated)
    assert resp.status_code == 200

    resp = client.get('/api/products')
    products = resp.get_json()
    edited = next(p for p in products if p['Продукт'] == 'Тест')
    assert edited['ККал'] == f"{calc_kcal(updated):.2f}"

    resp = client.delete('/api/products/Тест')
    assert resp.status_code == 200

    resp = client.get('/api/products')
    assert len(resp.get_json()) == base_count


def _compare_payload():
    return {
        'residual_share': 0.4,
        'run_count': 3,
        'allow_zero_weights': True,
        'targets': {
            'proteins': 60,
            'saturated': 15,
            'unsaturated': 20,
            'simple': 30,
            'complex': 80,
            'soluble': 12,
            'insoluble': 18,
            'calories': 1800,
        },
        'products': [
            {
                'name': 'P1',
                'step': 10,
                'max_weight': 300,
                'fix_weight': False,
                'fixed_weight': 0,
                'nutrients': {
                    'proteins': 25,
                    'saturated': 3,
                    'unsaturated': 5,
                    'simple': 4,
                    'complex': 15,
                    'soluble': 2,
                    'insoluble': 3,
                    'kcal': 220,
                },
            },
            {
                'name': 'P2',
                'step': 5,
                'max_weight': 250,
                'fix_weight': False,
                'fixed_weight': 0,
                'nutrients': {
                    'proteins': 10,
                    'saturated': 1,
                    'unsaturated': 10,
                    'simple': 12,
                    'complex': 40,
                    'soluble': 4,
                    'insoluble': 6,
                    'kcal': 310,
                },
            },
            {
                'name': 'P3',
                'step': 20,
                'max_weight': 200,
                'fix_weight': True,
                'fixed_weight': 40,
                'nutrients': {
                    'proteins': 5,
                    'saturated': 0.5,
                    'unsaturated': 1.5,
                    'simple': 8,
                    'complex': 20,
                    'soluble': 2,
                    'insoluble': 3,
                    'kcal': 140,
                },
            },
        ],
    }


def test_variant_b_not_worse():
    from optimize_nutrients import optimize_from_payload_compare

    result = optimize_from_payload_compare(_compare_payload(), product_db={})
    baseline_rmse = float(result['baseline']['rmse'])
    variant_rmse = float(result['variant_b']['rmse'])
    assert variant_rmse <= baseline_rmse + 1e-9


def test_history_shapes_equal():
    from optimize_nutrients import optimize_from_payload_compare

    result = optimize_from_payload_compare(_compare_payload(), product_db={})
    baseline_history = result['baseline']['history']
    variant_history = result['variant_b']['history']

    assert len(baseline_history) == len(variant_history)
    baseline_axes = {(entry['run'], entry['residual_share']) for entry in baseline_history}
    variant_axes = {(entry['run'], entry['residual_share']) for entry in variant_history}
    assert baseline_axes == variant_axes
