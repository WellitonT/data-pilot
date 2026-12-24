"""Camada 1: preparação e limpeza do dataset de vendas com pandas.

Lê o CSV cru (``data/raw/sales.csv``), converte datas, padroniza o status,
remove duplicados, cria a coluna ``receita`` e salva o arquivo limpo usando
``;`` como separador e ``,`` como separador decimal.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "sales.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "sales_clean.csv"

REQUIRED_COLUMNS = (
    "order_id",
    "data",
    "cliente_id",
    "categoria",
    "produto",
    "cidade",
    "quantidade",
    "preco_unitario",
    "status",
)

STATUS_MAP = {
    "concluido": "concluido",
    "concluida": "concluido",
    "completed": "concluido",
    "entregue": "concluido",
    "pago": "concluido",
    "paid": "concluido",
    "done": "concluido",
    "finalizado": "concluido",
    "finalizada": "concluido",
    "cancelado": "cancelado",
    "cancelada": "cancelado",
    "cancelled": "cancelado",
    "canceled": "cancelado",
    "estornado": "cancelado",
    "pendente": "pendente",
    "pending": "pendente",
    "aguardando": "pendente",
    "em processamento": "pendente",
}


@dataclass(frozen=True)
class PrepReport:
    """Resumo da execução do pipeline de limpeza."""

    raw_rows: int
    duplicates_removed: int
    invalid_rows_removed: int
    clean_rows: int
    output_path: Path


def _normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def _normalize_status(value: object) -> str:
    cleaned = _normalize_text(value).lower()
    ascii_text = "".join(
        ch for ch in unicodedata.normalize("NFKD", cleaned) if not unicodedata.combining(ch)
    )
    return STATUS_MAP.get(ascii_text, ascii_text or "desconhecido")


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Converte datas aceitando formatos YYYY-MM-DD e DD/MM/YYYY."""
    text = series.astype(str).str.strip()
    iso_parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    br_parsed = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    fallback = pd.to_datetime(text, dayfirst=True, errors="coerce")
    return iso_parsed.fillna(br_parsed).fillna(fallback)


def _parse_numeric(series: pd.Series) -> pd.Series:
    """Converte colunas numéricas aceitando ponto ou vírgula como decimal."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    normalized = series.astype(str).str.strip()
    # Caso tenha vírgula e ponto (ex.: 1.234,56), remove separador de milhar
    has_both = normalized.str.contains(".", regex=False) & normalized.str.contains(",", regex=False)
    normalized = normalized.where(~has_both, normalized.str.replace(".", "", regex=False))
    normalized = normalized.str.replace(",", ".", regex=False)
    return pd.to_numeric(normalized, errors="coerce")


def clean_sales_dataframe(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Aplica as regras de limpeza e devolve (df_limpo, duplicados_removidos, invalidos_removidos)."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df_raw.columns]
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes em sales.csv: {', '.join(missing)}")

    df = df_raw.copy()
    initial_rows = len(df)

    for col in ("order_id", "cliente_id", "categoria", "produto", "cidade"):
        df[col] = df[col].map(_normalize_text)

    df["status"] = df["status"].map(_normalize_status)
    df["data"] = _parse_mixed_dates(df["data"])
    df["quantidade"] = _parse_numeric(df["quantidade"])
    df["preco_unitario"] = _parse_numeric(df["preco_unitario"])

    # Remove duplicados exatos e depois duplicados pelo identificador do pedido
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["order_id"], keep="first")
    duplicates_removed = initial_rows - len(df)

    # Remove registros com campos essenciais inválidos ou valores impossíveis
    valid_mask = (
        df["order_id"].ne("")
        & df["cliente_id"].ne("")
        & df["categoria"].ne("")
        & df["data"].notna()
        & df["quantidade"].notna()
        & (df["quantidade"] > 0)
        & df["preco_unitario"].notna()
        & (df["preco_unitario"] >= 0)
    )
    df = df.loc[valid_mask].copy()
    invalid_rows_removed = (initial_rows - duplicates_removed) - len(df)

    df["quantidade"] = df["quantidade"].astype(int)
    df["preco_unitario"] = df["preco_unitario"].round(2)
    df["receita"] = (df["quantidade"] * df["preco_unitario"]).round(2)

    ordered_cols = [*REQUIRED_COLUMNS, "receita"]
    df = df[ordered_cols].sort_values(["data", "order_id"]).reset_index(drop=True)
    return df, duplicates_removed, invalid_rows_removed


def prepare_sales_data(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = CLEAN_DATA_PATH,
) -> PrepReport:
    """Executa o pipeline completo e salva ``sales_clean.csv`` (``;`` e ``,``)."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Arquivo cru não encontrado em {raw_path}. "
            "Coloque seu sales.csv em data/raw/sales.csv ou rode python -m src.generate_sample_data."
        )

    df_raw = pd.read_csv(raw_path, encoding="utf-8")
    df_clean, duplicates_removed, invalid_rows_removed = clean_sales_dataframe(df_raw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(
        output_path,
        sep=";",
        decimal=",",
        index=False,
        encoding="utf-8",
        date_format="%Y-%m-%d",
    )

    return PrepReport(
        raw_rows=len(df_raw),
        duplicates_removed=duplicates_removed,
        invalid_rows_removed=invalid_rows_removed,
        clean_rows=len(df_clean),
        output_path=output_path,
    )


def load_clean_sales(
    clean_path: Path = CLEAN_DATA_PATH,
    raw_path: Path = RAW_DATA_PATH,
    auto_prepare: bool = True,
) -> pd.DataFrame:
    """Lê o arquivo limpo usando ``;`` como separador e ``,`` como decimal."""
    if not clean_path.exists():
        if auto_prepare and raw_path.exists():
            prepare_sales_data(raw_path=raw_path, output_path=clean_path)
        else:
            raise FileNotFoundError(
                f"Arquivo limpo não encontrado em {clean_path}. "
                "Execute: python -m src.data_prep"
            )

    df = pd.read_csv(clean_path, sep=";", decimal=",", encoding="utf-8")
    df["data"] = pd.to_datetime(df["data"], format="%Y-%m-%d", errors="coerce")
    df["quantidade"] = pd.to_numeric(df["quantidade"], errors="coerce").astype(int)
    df["preco_unitario"] = pd.to_numeric(df["preco_unitario"], errors="coerce").round(2)
    df["receita"] = pd.to_numeric(df["receita"], errors="coerce").round(2)
    return df


if __name__ == "__main__":
    report = prepare_sales_data()
    print("Pipeline concluído com sucesso!")
    print(f"  Linhas cruas:        {report.raw_rows}")
    print(f"  Duplicados removidos:{report.duplicates_removed}")
    print(f"  Inválidos removidos: {report.invalid_rows_removed}")
    print(f"  Linhas limpas:       {report.clean_rows}")
    print(f"  Saída (sep=';', dec=','): {report.output_path}")
