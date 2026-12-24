"""Camada 2: cálculo determinístico das métricas de negócio.

Todas as métricas financeiras e de clientes consideram exclusivamente pedidos
com ``status == 'concluido'``. A única exceção é a taxa de cancelamento, que
compara pedidos cancelados sobre o total de pedidos no recorte filtrado.
"""

from __future__ import annotations

import unicodedata
from typing import Any

import pandas as pd


def _strip_accents_lower(value: str) -> str:
    cleaned = value.strip().lower()
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", cleaned) if not unicodedata.combining(ch)
    )


def format_brl(value: float) -> str:
    """Formata um número em reais no padrão brasileiro (ex.: R$ 12.345,67)."""
    formatted = f"{value:,.2f}"
    return "R$ " + formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def filter_sales(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> pd.DataFrame:
    """Aplica filtros opcionais de categoria e período (datas em YYYY-MM-DD)."""
    filtered = df.copy()

    if categoria and categoria.strip() and _strip_accents_lower(categoria) not in {"todas", "all"}:
        target = _strip_accents_lower(categoria)
        matches = filtered["categoria"].astype(str).map(_strip_accents_lower) == target
        filtered = filtered.loc[matches]

    start_dt = None
    end_dt = None
    if data_inicio:
        start_dt = pd.to_datetime(data_inicio, format="%Y-%m-%d", errors="coerce")
        if pd.isna(start_dt):
            raise ValueError(f"data_inicio inválida ('{data_inicio}'). Use o formato YYYY-MM-DD.")
    if data_fim:
        end_dt = pd.to_datetime(data_fim, format="%Y-%m-%d", errors="coerce")
        if pd.isna(end_dt):
            raise ValueError(f"data_fim inválida ('{data_fim}'). Use o formato YYYY-MM-DD.")
    if start_dt is not None and end_dt is not None and start_dt > end_dt:
        raise ValueError(
            f"Período inválido: data_inicio ({data_inicio}) é posterior a data_fim ({data_fim})."
        )

    if start_dt is not None:
        filtered = filtered.loc[filtered["data"] >= start_dt]
    if end_dt is not None:
        filtered = filtered.loc[filtered["data"] <= end_dt]

    return filtered


def _completed_only(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["status"] == "concluido"]


def _filters_metadata(
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    return {
        "categoria": categoria if categoria else "Todas",
        "data_inicio": data_inicio,
        "data_fim": data_fim,
    }


def get_available_categories(df: pd.DataFrame) -> list[str]:
    """Lista as categorias disponíveis em ordem alfabética."""
    return sorted(df["categoria"].dropna().astype(str).unique().tolist())


def get_date_bounds(df: pd.DataFrame) -> tuple[str, str]:
    """Retorna a menor e maior data do dataset no formato YYYY-MM-DD."""
    min_date = df["data"].min().strftime("%Y-%m-%d")
    max_date = df["data"].max().strftime("%Y-%m-%d")
    return min_date, max_date


def get_total_revenue(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Calcula a receita total considerando apenas pedidos concluídos."""
    subset = _completed_only(filter_sales(df, categoria, data_inicio, data_fim))
    revenue = round(float(subset["receita"].sum()), 2)
    return {
        "metrica": "receita_total",
        "valor": revenue,
        "valor_formatado": format_brl(revenue),
        "pedidos_concluidos": int(subset["order_id"].nunique()),
        "filtros": _filters_metadata(categoria, data_inicio, data_fim),
    }


def get_total_orders(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Conta a quantidade de pedidos concluídos."""
    subset = _completed_only(filter_sales(df, categoria, data_inicio, data_fim))
    total = int(subset["order_id"].nunique())
    return {
        "metrica": "pedidos_concluidos",
        "valor": total,
        "filtros": _filters_metadata(categoria, data_inicio, data_fim),
    }


def get_average_ticket(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Calcula o ticket médio (receita total / pedidos concluídos)."""
    subset = _completed_only(filter_sales(df, categoria, data_inicio, data_fim))
    orders = int(subset["order_id"].nunique())
    revenue = float(subset["receita"].sum())
    ticket = round(revenue / orders, 2) if orders > 0 else 0.0
    return {
        "metrica": "ticket_medio",
        "valor": ticket,
        "valor_formatado": format_brl(ticket),
        "pedidos_concluidos": orders,
        "receita_total": round(revenue, 2),
        "filtros": _filters_metadata(categoria, data_inicio, data_fim),
    }


def get_unique_customers(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Conta clientes únicos com pelo menos um pedido concluído."""
    subset = _completed_only(filter_sales(df, categoria, data_inicio, data_fim))
    customers = int(subset["cliente_id"].nunique())
    return {
        "metrica": "clientes_unicos",
        "valor": customers,
        "filtros": _filters_metadata(categoria, data_inicio, data_fim),
    }


def get_average_revenue_per_customer(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Métrica evolutiva: calcula a receita média por cliente único (pedidos concluídos)."""
    subset = _completed_only(filter_sales(df, categoria, data_inicio, data_fim))
    customers = int(subset["cliente_id"].nunique())
    revenue = float(subset["receita"].sum())
    avg_per_customer = round(revenue / customers, 2) if customers > 0 else 0.0
    return {
        "metrica": "receita_media_por_cliente",
        "valor": avg_per_customer,
        "valor_formatado": format_brl(avg_per_customer),
        "clientes_unicos": customers,
        "receita_total": round(revenue, 2),
        "filtros": _filters_metadata(categoria, data_inicio, data_fim),
    }


def get_cancellation_rate(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Calcula a taxa de cancelamento (% de pedidos cancelados sobre o total)."""
    subset = filter_sales(df, categoria, data_inicio, data_fim)
    total_orders = int(subset["order_id"].nunique())
    cancelled_orders = int(subset.loc[subset["status"] == "cancelado", "order_id"].nunique())
    rate = round((cancelled_orders / total_orders) * 100, 2) if total_orders > 0 else 0.0
    return {
        "metrica": "taxa_cancelamento_percentual",
        "valor": rate,
        "valor_formatado": f"{rate:.2f}%".replace(".", ","),
        "pedidos_cancelados": cancelled_orders,
        "total_pedidos": total_orders,
        "filtros": _filters_metadata(categoria, data_inicio, data_fim),
    }


def get_revenue_by_month(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> pd.DataFrame:
    """Retorna DataFrame mensal (mes, receita, pedidos) para pedidos concluídos."""
    subset = _completed_only(filter_sales(df, categoria, data_inicio, data_fim))
    if subset.empty:
        return pd.DataFrame(columns=["mes", "receita", "pedidos"])

    monthly = (
        subset.assign(mes=subset["data"].dt.to_period("M").astype(str))
        .groupby("mes", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("order_id", "nunique"))
        .sort_values("mes")
        .reset_index(drop=True)
    )
    monthly["receita"] = monthly["receita"].round(2)
    return monthly


def get_top_cities(
    df: pd.DataFrame,
    top_n: int = 5,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> pd.DataFrame:
    """Gráfico evolutivo: ranking das cidades com maior receita em pedidos concluídos."""
    subset = _completed_only(filter_sales(df, categoria, data_inicio, data_fim))
    if subset.empty:
        return pd.DataFrame(columns=["cidade", "receita", "pedidos"])

    limit = max(1, min(int(top_n), 20))
    cities = (
        subset.groupby("cidade", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("order_id", "nunique"))
        .sort_values(["receita", "cidade"], ascending=[False, True])
        .head(limit)
        .reset_index(drop=True)
    )
    cities["receita"] = cities["receita"].round(2)
    return cities


def get_revenue_by_category(
    df: pd.DataFrame,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> pd.DataFrame:
    """Receita e pedidos concluídos agrupados por categoria."""
    subset = _completed_only(filter_sales(df, None, data_inicio, data_fim))
    if subset.empty:
        return pd.DataFrame(columns=["categoria", "receita", "pedidos"])

    grouped = (
        subset.groupby("categoria", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("order_id", "nunique"))
        .sort_values(["receita", "categoria"], ascending=[False, True])
        .reset_index(drop=True)
    )
    grouped["receita"] = grouped["receita"].round(2)
    return grouped


def get_sales_summary_by_period(
    df: pd.DataFrame,
    data_inicio: str,
    data_fim: str,
    categoria: str | None = None,
) -> dict[str, Any]:
    """Ferramenta evolutiva: resumo consolidado de vendas em um período de datas."""
    revenue = get_total_revenue(df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim)
    orders = get_total_orders(df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim)
    ticket = get_average_ticket(df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim)
    customers = get_unique_customers(df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim)
    avg_per_customer = get_average_revenue_per_customer(
        df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim
    )
    cancellation = get_cancellation_rate(df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim)
    return {
        "metrica": "resumo_periodo",
        "periodo": {"data_inicio": data_inicio, "data_fim": data_fim},
        "categoria": categoria if categoria else "Todas",
        "receita_total": revenue["valor"],
        "receita_total_formatada": revenue["valor_formatado"],
        "pedidos_concluidos": orders["valor"],
        "ticket_medio": ticket["valor"],
        "ticket_medio_formatado": ticket["valor_formatado"],
        "clientes_unicos": customers["valor"],
        "receita_media_por_cliente": avg_per_customer["valor"],
        "receita_media_por_cliente_formatada": avg_per_customer["valor_formatado"],
        "taxa_cancelamento_percentual": cancellation["valor"],
        "taxa_cancelamento_formatada": cancellation["valor_formatado"],
        "pedidos_cancelados": cancellation["pedidos_cancelados"],
        "total_pedidos": cancellation["total_pedidos"],
    }
