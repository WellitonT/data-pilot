"""Camada 4/5: agente conversacional via OpenRouter (sem framework de agentes).

Usa apenas a API REST compatível com OpenAI do OpenRouter (via ``requests``),
passando o catálogo de ferramentas definido em ``src/tools.py``. A regra de ouro:
o Python calcula todos os números, e o modelo apenas escolhe a ferramenta certa
e explica o resultado em português.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from src import metrics
from src.tools import TOOLS, execute_tool

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openrouter/free"


class AgentError(RuntimeError):
    """Erro amigável retornado quando a chamada ao OpenRouter falha."""


@dataclass(frozen=True)
class ToolCallTrace:
    """Registro de uma chamada de ferramenta feita durante uma resposta."""

    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class AgentResponse:
    """Resposta final do agente + trilha das ferramentas acionadas."""

    answer: str
    tool_calls: list[ToolCallTrace]
    model_used: str


def load_openrouter_config() -> dict[str, str]:
    """Carrega variáveis de ambiente do ``.env`` para o OpenRouter."""
    load_dotenv()
    return {
        "api_key": os.getenv("OPENROUTER_API_KEY", "").strip(),
        "model": os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        "site_url": os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501").strip(),
        "app_name": os.getenv("OPENROUTER_APP_NAME", "Data Pilot").strip(),
    }


def _build_system_prompt(df: pd.DataFrame) -> str:
    categories = ", ".join(metrics.get_available_categories(df))
    min_date, max_date = metrics.get_date_bounds(df)
    return (
        "Você é o Data Pilot, um assistente analítico de vendas que responde sempre "
        "em português do Brasil de forma clara, objetiva e profissional.\n\n"
        "REGRAS INEGOCIÁVEIS:\n"
        "1. NUNCA invente, estime ou calcule números por conta própria.\n"
        "2. Sempre que a pergunta envolver métricas, valores, contagens, rankings, "
        "evolução mensal ou períodos, CHAME a ferramenta adequada primeiro.\n"
        "3. Explique apenas os dados retornados pelas ferramentas em Python.\n"
        "4. Formate valores monetários no padrão brasileiro (ex.: R$ 12.345,67) e "
        "percentuais com vírgula (ex.: 12,50%).\n"
        "5. Se o usuário perguntar algo fora do escopo dos dados de vendas disponíveis, "
        "diga educadamente que só responde com base na base de vendas.\n\n"
        f"Contexto da base carregada:\n"
        f"- Período disponível: {min_date} até {max_date}\n"
        f"- Categorias disponíveis: {categories}\n"
        "- Status padronizados: concluido, cancelado, pendente\n"
        "- Regra de negócio: métricas de receita, pedidos, ticket médio, clientes únicos "
        "e receita média por cliente usam somente pedidos concluídos. "
        "A taxa de cancelamento divide pedidos cancelados pelo total de pedidos."
    )


def _call_openrouter(
    messages: list[dict[str, Any]],
    api_key: str,
    model: str,
    site_url: str,
    app_name: str,
    timeout: int = 45,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": site_url,
        "X-Title": app_name,
    }
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.1,
    }

    try:
        response = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=timeout)
    except requests.Timeout as exc:
        raise AgentError(
            "Tempo esgotado ao consultar o OpenRouter. Modelos gratuitos variam de velocidade; "
            "tente novamente em alguns segundos."
        ) from exc
    except requests.RequestException as exc:
        raise AgentError(f"Erro de conexão com o OpenRouter: {exc}") from exc

    if response.status_code == 401:
        raise AgentError(
            "Chave OPENROUTER_API_KEY inválida ou não autorizada. Verifique seu arquivo .env."
        )
    if response.status_code == 429:
        raise AgentError(
            "Limite de uso atingido no modelo gratuito do OpenRouter (HTTP 429). "
            "Aguarde alguns instantes e tente novamente."
        )
    if response.status_code >= 400:
        detail = ""
        try:
            err_json = response.json()
            detail = err_json.get("error", {}).get("message", "")
        except ValueError:
            detail = response.text[:250]
        raise AgentError(
            f"Erro do OpenRouter (HTTP {response.status_code}): {detail or 'falha na requisição.'} "
            "Se trocou o modelo no .env, confira se ele suporta chamada de ferramentas (tool calling)."
        )

    try:
        return response.json()
    except ValueError as exc:
        raise AgentError("O OpenRouter retornou uma resposta JSON inválida.") from exc


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def run_agent(
    user_message: str,
    chat_history: list[dict[str, str]],
    df: pd.DataFrame,
    max_tool_rounds: int = 4,
    api_key: str | None = None,
    model: str | None = None,
) -> AgentResponse:
    """Executa uma rodada completa de conversa com tool calling manual."""
    config = load_openrouter_config()
    resolved_key = (api_key if api_key is not None else config["api_key"]).strip()
    resolved_model = (model if model is not None else config["model"]).strip() or DEFAULT_MODEL

    if not resolved_key or resolved_key == "sua_chave_openrouter_aqui":
        raise AgentError(
            "OPENROUTER_API_KEY não configurada. Copie .env.example para .env e adicione sua chave "
            "gratuita do OpenRouter (https://openrouter.ai/keys)."
        )

    messages: list[dict[str, Any]] = [{"role": "system", "content": _build_system_prompt(df)}]
    # Mantém apenas as últimas mensagens de texto para economizar contexto no modelo gratuito
    for item in chat_history[-8:]:
        role = item.get("role")
        content = item.get("content")
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_message})

    traces: list[ToolCallTrace] = []
    model_used = resolved_model

    for _ in range(max_tool_rounds):
        data = _call_openrouter(
            messages=messages,
            api_key=resolved_key,
            model=resolved_model,
            site_url=config["site_url"],
            app_name=config["app_name"],
        )
        model_used = data.get("model") or resolved_model
        choices = data.get("choices") or []
        if not choices:
            raise AgentError("O OpenRouter não retornou nenhuma resposta (choices vazio).")

        assistant_msg = choices[0].get("message") or {}
        tool_calls = assistant_msg.get("tool_calls") or []

        if not tool_calls:
            content = (assistant_msg.get("content") or "").strip()
            if not content:
                raise AgentError(
                    "O modelo devolveu uma resposta vazia. Como o modelo gratuito oscila, tente novamente."
                )
            return AgentResponse(answer=content, tool_calls=traces, model_used=model_used)

        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.get("content") or "",
                "tool_calls": tool_calls,
            }
        )

        for call in tool_calls:
            call_id = call.get("id", "call_0")
            func_info = call.get("function") or {}
            tool_name = str(func_info.get("name", "")).strip()
            parsed_args = _parse_tool_arguments(func_info.get("arguments"))

            result = execute_tool(tool_name, parsed_args, df)
            traces.append(ToolCallTrace(name=tool_name, arguments=parsed_args, result=result))

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    raise AgentError(
        "O modelo excedeu o limite de rodadas de chamadas de ferramentas. "
        "Tente reformular a pergunta de forma mais direta."
    )
