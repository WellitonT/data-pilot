"""Gera um conjunto de dados sintético realista de vendas (data/raw/sales.csv).

Inclui propositalmente inconsistências comuns de planilhas reais (status com
grafias variadas, espaços extras, datas em formatos mistos e pedidos duplicados)
para que o pipeline em ``src/data_prep.py`` demonstre a etapa de limpeza.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "sales.csv"

CATALOG = {
    "Eletrônicos": [
        ("Fone Bluetooth", 189.90, 249.90),
        ("Teclado Mecânico", 299.00, 389.90),
        ("Monitor 24\"", 799.00, 949.00),
        ("Mouse Sem Fio", 89.90, 139.90),
        ("Webcam Full HD", 219.90, 279.90),
    ],
    "Casa e Cozinha": [
        ("Cafeteira Elétrica", 179.90, 259.90),
        ("Air Fryer 4L", 349.90, 449.00),
        ("Jogo de Panelas", 289.00, 399.90),
        ("Liquidificador Turbo", 149.90, 199.90),
    ],
    "Esportes": [
        ("Tênis de Corrida", 259.90, 399.90),
        ("Kit Halteres 10kg", 159.90, 219.00),
        ("Tapete de Yoga", 79.90, 119.90),
        ("Garrafa Térmica 1L", 69.90, 99.90),
    ],
    "Livros": [
        ("Python para Análise de Dados", 89.90, 119.90),
        ("Storytelling com Dados", 74.90, 99.90),
        ("Arquitetura Limpa", 79.90, 109.90),
        ("Estatística Prática", 94.90, 129.90),
    ],
    "Moda": [
        ("Jaqueta Corta-Vento", 189.90, 249.90),
        ("Mochila Executiva", 149.90, 229.90),
        ("Camiseta Algodão", 59.90, 89.90),
        ("Relógio Casual", 219.00, 329.00),
    ],
}

CITIES = [
    ("São Paulo", 26),
    ("Rio de Janeiro", 18),
    ("Belo Horizonte", 13),
    ("Curitiba", 11),
    ("Porto Alegre", 8),
    ("Brasília", 7),
    ("Campinas", 6),
    ("Salvador", 5),
    ("Recife", 3),
    ("Florianópolis", 3),
]

STATUS_VARIANTS = {
    "concluido": ["Concluído", "concluido", " CONCLUIDO ", "Concluida", "concluído "],
    "cancelado": ["Cancelado", "cancelado ", " CANCELADO ", "Cancelada"],
    "pendente": ["Pendente", "pendente", " PENDENTE "],
}


def _weighted_choice(rng: random.Random, items: list[tuple[str, int]]) -> str:
    labels = [label for label, _ in items]
    weights = [weight for _, weight in items]
    return rng.choices(labels, weights=weights, k=1)[0]


def generate_raw_sales(output_path: Path = RAW_DATA_PATH, total_orders: int = 240, seed: int = 42) -> int:
    """Gera o arquivo CSV cru e retorna a quantidade total de linhas escritas."""
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    start_date = date(2025, 1, 5)
    end_date = date(2025, 12, 28)
    span_days = (end_date - start_date).days

    customers = [f"CLI-{i:03d}" for i in range(1, 96)]
    categories = list(CATALOG.keys())
    category_weights = [28, 22, 18, 16, 16]

    rows: list[dict[str, str]] = []
    for idx in range(1, total_orders + 1):
        order_id = f"PED-{1000 + idx}"

        # Leve sazonalidade: mais pedidos no segundo semestre (especialmente nov/dez)
        raw_offset = int(rng.betavariate(1.25, 1.0) * span_days)
        order_date = start_date + timedelta(days=min(raw_offset, span_days))
        # Mistura formatos YYYY-MM-DD e DD/MM/YYYY para exercitar a limpeza
        if rng.random() < 0.22:
            date_str = order_date.strftime("%d/%m/%Y")
        else:
            date_str = order_date.strftime("%Y-%m-%d")

        category = rng.choices(categories, weights=category_weights, k=1)[0]
        product, min_price, max_price = rng.choice(CATALOG[category])
        price = round(rng.uniform(min_price, max_price), 2)
        quantity = rng.choices([1, 2, 3, 4], weights=[55, 27, 12, 6], k=1)[0]
        city = _weighted_choice(rng, CITIES)
        customer_id = rng.choice(customers)

        canonical_status = rng.choices(
            ["concluido", "cancelado", "pendente"],
            weights=[78, 13, 9],
            k=1,
        )[0]
        status = rng.choice(STATUS_VARIANTS[canonical_status])

        # Adiciona alguns espaços extras ocasionais em texto
        if rng.random() < 0.12:
            category = f" {category} "
        if rng.random() < 0.10:
            city = f" {city} "

        rows.append(
            {
                "order_id": order_id,
                "data": date_str,
                "cliente_id": customer_id,
                "categoria": category,
                "produto": product,
                "cidade": city,
                "quantidade": str(quantity),
                "preco_unitario": f"{price:.2f}",
                "status": status,
            }
        )

    # Insere 12 registros duplicados propositais (mesmo order_id)
    duplicates = rng.sample(rows, k=12)
    for dup in duplicates:
        rows.append(dict(dup))

    rng.shuffle(rows)

    fieldnames = [
        "order_id",
        "data",
        "cliente_id",
        "categoria",
        "produto",
        "cidade",
        "quantidade",
        "preco_unitario",
        "status",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


if __name__ == "__main__":
    count = generate_raw_sales()
    print(f"Arquivo gerado em {RAW_DATA_PATH} com {count} linhas (incluindo duplicados propositais).")
