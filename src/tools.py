"""Camada 5: catálogo de ferramentas (JSON Schema) e executor Python.

O modelo de linguagem recebe apenas a descrição das ferramentas em ``TOOLS`` e
escolhe qual chamar pelo nome. A execução real acontece aqui, em Python puro,
reaproveitando exatamente as funções de ``src/metrics.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from src import metrics

ToolHandler = Callable[[pd.DataFrame, dict[str, Any]], dict[str, Any]]

_OPTIONAL_FILTER_PROPERTIES = {
    "categoria": {
        "type": "string",
        "description": (
            "Filtro opcional por categoria de produto (ex.: 'Eletrônicos', "
            "'Casa e Cozinha', 'Esportes', 'Livros', 'Moda'). Omita para todas."
        ),
    },
    "data_inicio": {
        "type": "string",
        "description": "Data inicial opcional no formato YYYY-MM-DD (ex.: '2025-01-01').",
    },
    "data_fim": {
        "type": "string",
        "description": "Data final opcional no formato YYYY-MM-DD (ex.: '2025-03-31').",
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_total_revenue",
            "description": (
                "Retorna a receita total (faturamento) em reais apenas de pedidos concluídos. "
                "Use quando o usuário perguntar quanto foi vendido, faturamento ou receita total."
            ),
            "parameters": {
                "type": "object",
                "properties": _OPTIONAL_FILTER_PROPERTIES,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_total_orders",
            "description": (
                "Retorna a quantidade total de pedidos concluídos. "
                "Use para perguntas como 'quantos pedidos concluídos tivemos?'."
            ),
            "parameters": {
                "type": "object",
                "properties": _OPTIONAL_FILTER_PROPERTIES,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_average_ticket",
            "description": (
                "Retorna o ticket médio (receita total dividida pelo número de pedidos concluídos). "
                "Não confunda com receita média por cliente."
            ),
            "parameters": {
                "type": "object",
                "properties": _OPTIONAL_FILTER_PROPERTIES,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_unique_customers",
            "description": (
                "Retorna a quantidade de clientes únicos que possuem pelo menos um pedido concluído."
            ),
            "parameters": {
                "type": "object",
                "properties": _OPTIONAL_FILTER_PROPERTIES,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_average_revenue_per_customer",
            "description": (
                "Retorna a receita média por cliente único (receita total dividida pelos clientes "
                "únicos com pedidos concluídos). Use quando perguntarem quanto cada cliente gasta em média."
            ),
            "parameters": {
                "type": "object",
                "properties": _OPTIONAL_FILTER_PROPERTIES,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cancellation_rate",
            "description": (
                "Retorna a taxa de cancelamento em percentual (pedidos cancelados divididos pelo "
                "total de pedidos no recorte). Use para perguntas sobre cancelamentos."
            ),
            "parameters": {
                "type": "object",
                "properties": _OPTIONAL_FILTER_PROPERTIES,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_revenue_by_month",
            "description": (
                "Retorna a série de receita e quantidade de pedidos concluídos agrupada por mês "
                "(YYYY-MM). Use para perguntas sobre evolução mensal, melhor mês ou pior mês."
            ),
            "parameters": {
                "type": "object",
                "properties": _OPTIONAL_FILTER_PROPERTIES,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_cities",
            "description": (
                "Retorna o ranking das cidades que mais vendem (maior receita em pedidos concluídos). "
                "Use para perguntas sobre melhores cidades ou top N cidades."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "integer",
                        "description": "Quantidade de cidades no ranking (padrão: 5, máximo: 20).",
                        "default": 5,
                    },
                    **_OPTIONAL_FILTER_PROPERTIES,
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_revenue_by_category",
            "description": (
                "Retorna a receita e quantidade de pedidos concluídos por categoria de produto, "
                "em ordem decrescente. Use para comparar categorias ou descobrir qual categoria vende mais."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "data_inicio": _OPTIONAL_FILTER_PROPERTIES["data_inicio"],
                    "data_fim": _OPTIONAL_FILTER_PROPERTIES["data_fim"],
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sales_summary_by_period",
            "description": (
                "Retorna um resumo completo (receita, pedidos concluídos, ticket médio, clientes "
                "únicos, receita média por cliente e taxa de cancelamento) para um intervalo específico "
                "de datas. Use quando o usuário pedir uma visão geral de um período fechado (ex.: trimestre, "
                "primeiro semestre ou intervalo entre duas datas)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "data_inicio": {
                        "type": "string",
                        "description": "Data inicial obrigatória no formato YYYY-MM-DD.",
                    },
                    "data_fim": {
                        "type": "string",
                        "description": "Data final obrigatória no formato YYYY-MM-DD.",
                    },
                    "categoria": _OPTIONAL_FILTER_PROPERTIES["categoria"],
                },
                "required": ["data_inicio", "data_fim"],
                "additionalProperties": False,
            },
        },
    },
]


def _extract_filters(args: dict[str, Any]) -> dict[str, str | None]:
    return {
        "categoria": args.get("categoria") or None,
        "data_inicio": args.get("data_inicio") or None,
        "data_fim": args.get("data_fim") or None,
    }


def _handle_revenue_by_month(df: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    filters = _extract_filters(args)
    monthly_df = metrics.get_revenue_by_month(df, **filters)
    rows = [
        {
            "mes": row["mes"],
            "receita": float(row["receita"]),
            "receita_formatada": metrics.format_brl(float(row["receita"])),
            "pedidos": int(row["pedidos"]),
        }
        for _, row in monthly_df.iterrows()
    ]
    return {
        "metrica": "receita_por_mes",
        "meses": rows,
        "filtros": {
            "categoria": filters["categoria"] or "Todas",
            "data_inicio": filters["data_inicio"],
            "data_fim": filters["data_fim"],
        },
    }


def _handle_top_cities(df: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    filters = _extract_filters(args)
    top_n = args.get("top_n", 5)
    cities_df = metrics.get_top_cities(df, top_n=int(top_n), **filters)
    rows = [
        {
            "posicao": idx + 1,
            "cidade": row["cidade"],
            "receita": float(row["receita"]),
            "receita_formatada": metrics.format_brl(float(row["receita"])),
            "pedidos": int(row["pedidos"]),
        }
        for idx, row in cities_df.iterrows()
    ]
    return {
        "metrica": "top_cidades",
        "top_n": int(top_n),
        "cidades": rows,
        "filtros": {
            "categoria": filters["categoria"] or "Todas",
            "data_inicio": filters["data_inicio"],
            "data_fim": filters["data_fim"],
        },
    }


def _handle_revenue_by_category(df: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    data_inicio = args.get("data_inicio") or None
    data_fim = args.get("data_fim") or None
    cat_df = metrics.get_revenue_by_category(df, data_inicio=data_inicio, data_fim=data_fim)
    rows = [
        {
            "categoria": row["categoria"],
            "receita": float(row["receita"]),
            "receita_formatada": metrics.format_brl(float(row["receita"])),
            "pedidos": int(row["pedidos"]),
        }
        for _, row in cat_df.iterrows()
    ]
    return {
        "metrica": "receita_por_categoria",
        "categorias": rows,
        "filtros": {"data_inicio": data_inicio, "data_fim": data_fim},
    }


TOOL_REGISTRY: dict[str, ToolHandler] = {
    "get_total_revenue": lambda df, args: metrics.get_total_revenue(df, **_extract_filters(args)),
    "get_total_orders": lambda df, args: metrics.get_total_orders(df, **_extract_filters(args)),
    "get_average_ticket": lambda df, args: metrics.get_average_ticket(df, **_extract_filters(args)),
    "get_unique_customers": lambda df, args: metrics.get_unique_customers(
        df, **_extract_filters(args)
    ),
    "get_average_revenue_per_customer": lambda df, args: metrics.get_average_revenue_per_customer(
        df, **_extract_filters(args)
    ),
    "get_cancellation_rate": lambda df, args: metrics.get_cancellation_rate(
        df, **_extract_filters(args)
    ),
    "get_revenue_by_month": _handle_revenue_by_month,
    "get_top_cities": _handle_top_cities,
    "get_revenue_by_category": _handle_revenue_by_category,
    "get_sales_summary_by_period": lambda df, args: metrics.get_sales_summary_by_period(
        df,
        data_inicio=str(args.get("data_inicio", "")),
        data_fim=str(args.get("data_fim", "")),
        categoria=args.get("categoria") or None,
    ),
}


def get_tools_catalog() -> list[dict[str, str]]:
    """Lista resumida das ferramentas disponíveis para exibição no painel e documentação."""
    return [
        {
            "nome": item["function"]["name"],
            "descricao": item["function"]["description"],
            "parametros": ", ".join(item["function"]["parameters"].get("properties", {}).keys())
            or "nenhum",
        }
        for item in TOOLS
    ]


def execute_tool(name: str, arguments: dict[str, Any] | None, df: pd.DataFrame) -> dict[str, Any]:
    """Executa com segurança a ferramenta solicitada pelo modelo."""
    handler = TOOL_REGISTRY.get(name)
    if handler is None:
        return {
            "erro": f"Ferramenta desconhecida: '{name}'.",
            "ferramentas_disponiveis": sorted(TOOL_REGISTRY.keys()),
        }

    safe_args = arguments if isinstance(arguments, dict) else {}
    try:
        return handler(df, safe_args)
    except (ValueError, TypeError) as exc:
        return {"erro": f"Parâmetros inválidos para '{name}': {exc}"}
