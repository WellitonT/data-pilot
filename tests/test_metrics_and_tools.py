"""Testes unitários e de consistência do Data Pilot.

Execute com:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from src import metrics
from src.agent import AgentError, run_agent
from src.data_prep import clean_sales_dataframe, load_clean_sales, prepare_sales_data
from src.tools import execute_tool


def _sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "order_id": "PED-1",
                "data": pd.Timestamp("2025-01-10"),
                "cliente_id": "CLI-1",
                "categoria": "Eletrônicos",
                "produto": "Fone",
                "cidade": "São Paulo",
                "quantidade": 2,
                "preco_unitario": 100.00,
                "status": "concluido",
                "receita": 200.00,
            },
            {
                "order_id": "PED-2",
                "data": pd.Timestamp("2025-01-15"),
                "cliente_id": "CLI-1",
                "categoria": "Eletrônicos",
                "produto": "Mouse",
                "cidade": "São Paulo",
                "quantidade": 1,
                "preco_unitario": 100.00,
                "status": "concluido",
                "receita": 100.00,
            },
            {
                "order_id": "PED-3",
                "data": pd.Timestamp("2025-02-20"),
                "cliente_id": "CLI-2",
                "categoria": "Livros",
                "produto": "Python",
                "cidade": "Curitiba",
                "quantidade": 1,
                "preco_unitario": 90.00,
                "status": "concluido",
                "receita": 90.00,
            },
            {
                "order_id": "PED-4",
                "data": pd.Timestamp("2025-02-25"),
                "cliente_id": "CLI-3",
                "categoria": "Livros",
                "produto": "Dados",
                "cidade": "Recife",
                "quantidade": 1,
                "preco_unitario": 50.00,
                "status": "cancelado",
                "receita": 50.00,
            },
        ]
    )


class DataPrepTests(unittest.TestCase):
    def test_clean_dataframe_normalizes_and_deduplicates(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "order_id": "PED-10",
                    "data": "10/03/2025",
                    "cliente_id": " CLI-1 ",
                    "categoria": " Eletrônicos ",
                    "produto": "Teclado",
                    "cidade": " São Paulo ",
                    "quantidade": "2",
                    "preco_unitario": "150,50",
                    "status": " CONCLUIDO ",
                },
                {
                    "order_id": "PED-10",
                    "data": "2025-03-10",
                    "cliente_id": "CLI-1",
                    "categoria": "Eletrônicos",
                    "produto": "Teclado",
                    "cidade": "São Paulo",
                    "quantidade": "2",
                    "preco_unitario": "150.50",
                    "status": "Concluído",
                },
                {
                    "order_id": "PED-11",
                    "data": "2025-03-12",
                    "cliente_id": "CLI-2",
                    "categoria": "Livros",
                    "produto": "Livro A",
                    "cidade": "Curitiba",
                    "quantidade": "1",
                    "preco_unitario": "80.00",
                    "status": "Cancelada",
                },
            ]
        )

        clean_df, dupes, invalid = clean_sales_dataframe(raw)
        self.assertEqual(dupes, 1)
        self.assertEqual(invalid, 0)
        self.assertEqual(len(clean_df), 2)
        self.assertEqual(clean_df.loc[0, "status"], "concluido")
        self.assertEqual(clean_df.loc[1, "status"], "cancelado")
        self.assertAlmostEqual(float(clean_df.loc[0, "receita"]), 301.00)

    def test_csv_roundtrip_uses_semicolon_and_comma(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = Path(tmpdir) / "sales.csv"
            clean_path = Path(tmpdir) / "sales_clean.csv"
            raw_path.write_text(
                "order_id,data,cliente_id,categoria,produto,cidade,quantidade,preco_unitario,status\n"
                "PED-1,2025-05-01,CLI-1,Moda,Camiseta,Rio de Janeiro,2,59.90,Concluído\n",
                encoding="utf-8",
            )
            prepare_sales_data(raw_path=raw_path, output_path=clean_path)

            raw_text = clean_path.read_text(encoding="utf-8")
            self.assertIn(";", raw_text)
            self.assertIn("59,9", raw_text)

            loaded = load_clean_sales(clean_path=clean_path, raw_path=raw_path, auto_prepare=False)
            self.assertEqual(len(loaded), 1)
            self.assertAlmostEqual(float(loaded.loc[0, "receita"]), 119.80)


class MetricsAndToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.df = _sample_dataframe()

    def test_core_metrics_only_count_completed_orders(self) -> None:
        self.assertAlmostEqual(metrics.get_total_revenue(self.df)["valor"], 390.00)
        self.assertEqual(metrics.get_total_orders(self.df)["valor"], 3)
        self.assertAlmostEqual(metrics.get_average_ticket(self.df)["valor"], 130.00)
        self.assertEqual(metrics.get_unique_customers(self.df)["valor"], 2)
        self.assertAlmostEqual(metrics.get_average_revenue_per_customer(self.df)["valor"], 195.00)
        self.assertAlmostEqual(metrics.get_cancellation_rate(self.df)["valor"], 25.00)

    def test_accent_insensitive_category_filter(self) -> None:
        result = metrics.get_total_revenue(self.df, categoria="eletronicos")
        self.assertAlmostEqual(result["valor"], 300.00)
        self.assertEqual(result["pedidos_concluidos"], 2)

    def test_top_cities_and_monthly_series(self) -> None:
        cities = metrics.get_top_cities(self.df, top_n=5)
        self.assertEqual(cities.loc[0, "cidade"], "São Paulo")
        self.assertAlmostEqual(float(cities.loc[0, "receita"]), 300.00)

        monthly = metrics.get_revenue_by_month(self.df)
        self.assertEqual(monthly["mes"].tolist(), ["2025-01", "2025-02"])
        self.assertAlmostEqual(float(monthly.loc[0, "receita"]), 300.00)
        self.assertAlmostEqual(float(monthly.loc[1, "receita"]), 90.00)

    def test_period_summary_and_consistency_with_tools(self) -> None:
        direct = metrics.get_sales_summary_by_period(self.df, "2025-01-01", "2025-01-31")
        via_tool = execute_tool(
            "get_sales_summary_by_period",
            {"data_inicio": "2025-01-01", "data_fim": "2025-01-31"},
            self.df,
        )
        self.assertEqual(direct, via_tool)
        self.assertAlmostEqual(via_tool["receita_total"], 300.00)
        self.assertEqual(via_tool["taxa_cancelamento_percentual"], 0.0)

    def test_invalid_inputs_return_structured_error(self) -> None:
        unknown = execute_tool("ferramenta_inexistente", {}, self.df)
        self.assertIn("erro", unknown)

        bad_range = execute_tool(
            "get_sales_summary_by_period",
            {"data_inicio": "2025-06-01", "data_fim": "2025-01-01"},
            self.df,
        )
        self.assertIn("erro", bad_range)

    def test_agent_executes_tool_call_and_returns_trace(self) -> None:
        first_response = MagicMock(status_code=200)
        first_response.json.return_value = {
            "model": "openrouter/free",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_average_revenue_per_customer",
                                    "arguments": json.dumps({}),
                                },
                            }
                        ],
                    }
                }
            ],
        }
        second_response = MagicMock(status_code=200)
        second_response.json.return_value = {
            "model": "openrouter/free",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "A receita média por cliente foi de R$ 195,00.",
                    }
                }
            ],
        }

        with patch("src.agent.requests.post", side_effect=[first_response, second_response]) as mock_post:
            result = run_agent(
                user_message="Qual é a receita média por cliente?",
                chat_history=[],
                df=self.df,
                api_key="sk-or-test-key",
                model="openrouter/free",
            )

        self.assertEqual(mock_post.call_count, 2)
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(result.tool_calls[0].name, "get_average_revenue_per_customer")
        self.assertAlmostEqual(result.tool_calls[0].result["valor"], 195.00)
        self.assertIn("195,00", result.answer)

    def test_agent_requires_configured_api_key(self) -> None:
        with self.assertRaises(AgentError):
            run_agent(
                user_message="Qual a receita total?",
                chat_history=[],
                df=self.df,
                api_key="sua_chave_openrouter_aqui",
            )


if __name__ == "__main__":
    unittest.main()
