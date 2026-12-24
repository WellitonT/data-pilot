"""Data Pilot — Painel de Vendas e Chat com Ferramentas (Streamlit + OpenRouter)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

from src import metrics
from src.agent import AgentError, load_openrouter_config, run_agent
from src.data_prep import CLEAN_DATA_PATH, load_clean_sales
from src.tools import get_tools_catalog

st.set_page_config(
    page_title="Data Pilot — Painel e Chat de Vendas",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo leve para cards de KPI e visual executivo
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.88rem;
        color: #475569;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_sales_data() -> pd.DataFrame:
    return load_clean_sales(auto_prepare=True)


def _format_brl_hover(values: pd.Series) -> list[str]:
    return [metrics.format_brl(float(v)) for v in values]


def render_dashboard(df: pd.DataFrame) -> None:
    """Menu 1: Painel interativo de vendas."""
    st.title("📊 Painel de Vendas")
    st.caption(
        "Métricas financeiras e de clientes calculadas apenas sobre **pedidos concluídos**. "
        "A taxa de cancelamento considera todos os pedidos no recorte selecionado."
    )

    categories = ["Todas", *metrics.get_available_categories(df)]
    min_str, max_str = metrics.get_date_bounds(df)
    min_dt = date.fromisoformat(min_str)
    max_dt = date.fromisoformat(max_str)

    col_cat, col_period = st.columns([1.2, 1.5])
    with col_cat:
        selected_category = st.selectbox(
            "Filtrar por categoria",
            options=categories,
            index=0,
        )
    with col_period:
        selected_dates = st.date_input(
            "Filtrar por período",
            value=(min_dt, max_dt),
            min_value=min_dt,
            max_value=max_dt,
            format="DD/MM/YYYY",
        )

    cat_param = None if selected_category == "Todas" else selected_category
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_str = selected_dates[0].isoformat()
        end_str = selected_dates[1].isoformat()
    else:
        start_str, end_str = min_str, max_str

    revenue_info = metrics.get_total_revenue(df, cat_param, start_str, end_str)
    orders_info = metrics.get_total_orders(df, cat_param, start_str, end_str)
    ticket_info = metrics.get_average_ticket(df, cat_param, start_str, end_str)
    customers_info = metrics.get_unique_customers(df, cat_param, start_str, end_str)
    rev_per_customer_info = metrics.get_average_revenue_per_customer(
        df, cat_param, start_str, end_str
    )
    cancel_info = metrics.get_cancellation_rate(df, cat_param, start_str, end_str)

    row1 = st.columns(3)
    row1[0].metric("Receita Total", revenue_info["valor_formatado"])
    row1[1].metric("Pedidos Concluídos", f"{orders_info['valor']}")
    row1[2].metric("Ticket Médio", ticket_info["valor_formatado"])

    row2 = st.columns(3)
    row2[0].metric("Clientes Únicos", f"{customers_info['valor']}")
    row2[1].metric(
        "Receita Média por Cliente",
        rev_per_customer_info["valor_formatado"],
        help="Métrica evolutiva: receita total ÷ clientes únicos com pedidos concluídos.",
    )
    row2[2].metric(
        "Taxa de Cancelamento",
        cancel_info["valor_formatado"],
        help=f"{cancel_info['pedidos_cancelados']} cancelados de {cancel_info['total_pedidos']} pedidos.",
    )

    st.divider()

    chart_left, chart_right = st.columns([1.45, 1.0])

    with chart_left:
        st.subheader("Receita por Mês")
        monthly_df = metrics.get_revenue_by_month(df, cat_param, start_str, end_str)
        if monthly_df.empty:
            st.info("Não há pedidos concluídos para os filtros selecionados.")
        else:
            monthly_df = monthly_df.copy()
            monthly_df["receita_fmt"] = _format_brl_hover(monthly_df["receita"])
            fig_month = px.bar(
                monthly_df,
                x="mes",
                y="receita",
                text="receita_fmt",
                custom_data=["pedidos", "receita_fmt"],
                labels={"mes": "Mês", "receita": "Receita (R$)"},
                color_discrete_sequence=["#2563EB"],
            )
            fig_month.update_traces(
                texttemplate="%{text}",
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Receita: %{customdata[1]}<br>Pedidos concluídos: %{customdata[0]}<extra></extra>",
            )
            fig_month.update_layout(
                height=390,
                margin=dict(l=16, r=16, t=24, b=16),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                yaxis_title="Receita (R$)",
                xaxis_title="",
                uniformtext_minsize=8,
                uniformtext_mode="hide",
            )
            fig_month.update_xaxes(type="category")
            st.plotly_chart(fig_month, width="stretch")

    with chart_right:
        st.subheader("Top 5 Cidades que Mais Vendem")
        cities_df = metrics.get_top_cities(df, top_n=5, categoria=cat_param, data_inicio=start_str, data_fim=end_str)
        if cities_df.empty:
            st.info("Sem dados de cidades para este filtro.")
        else:
            cities_plot = cities_df.sort_values("receita", ascending=True).copy()
            cities_plot["receita_fmt"] = _format_brl_hover(cities_plot["receita"])
            fig_cities = px.bar(
                cities_plot,
                x="receita",
                y="cidade",
                orientation="h",
                text="receita_fmt",
                custom_data=["pedidos", "receita_fmt"],
                labels={"receita": "Receita (R$)", "cidade": "Cidade"},
                color="receita",
                color_continuous_scale=["#93C5FD", "#1D4ED8"],
            )
            fig_cities.update_traces(
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Receita: %{customdata[1]}<br>Pedidos concluídos: %{customdata[0]}<extra></extra>",
            )
            fig_cities.update_layout(
                height=390,
                margin=dict(l=16, r=48, t=24, b=16),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                coloraxis_showscale=False,
                xaxis_title="Receita (R$)",
                yaxis_title="",
            )
            st.plotly_chart(fig_cities, width="stretch")

    with st.expander("Visualizar dados limpos (sales_clean.csv)"):
        preview_df = metrics.filter_sales(df, cat_param, start_str, end_str)
        st.dataframe(preview_df, width="stretch", hide_index=True)
        csv_bytes = preview_df.to_csv(
            sep=";",
            decimal=",",
            index=False,
            date_format="%Y-%m-%d",
        ).encode("utf-8")
        st.download_button(
            label="Baixar CSV filtrado (separador ';' e decimal ',')",
            data=csv_bytes,
            file_name="sales_clean_filtrado.csv",
            mime="text/csv",
        )


def _render_tool_traces(traces: list[dict]) -> None:
    if not traces:
        return
    with st.expander(f"Ferramentas Python executadas ({len(traces)})"):
        for idx, trace in enumerate(traces, start=1):
            st.markdown(f"**{idx}. `{trace['name']}`**")
            st.json({"argumentos": trace["arguments"], "retorno_python": trace["result"]})


def render_chat(df: pd.DataFrame) -> None:
    """Menu 2: Conversa com os dados usando tool calling no OpenRouter."""
    st.title("💬 Conversa com os Dados")
    st.caption(
        "**Regra de ouro:** o Python calcula, a IA só explica. "
        "O modelo escolhe qual ferramenta chamar e responde apenas com os números retornados pelo código."
    )

    config = load_openrouter_config()
    key_ok = bool(config["api_key"] and config["api_key"] != "sua_chave_openrouter_aqui")
    if not key_ok:
        st.warning(
            "A chave `OPENROUTER_API_KEY` ainda não está configurada no arquivo `.env`. "
            "Copie `.env.example` para `.env`, adicione sua chave gratuita do "
            "[OpenRouter](https://openrouter.ai/keys) e recarregue a página."
        )

    with st.expander("Ver ferramentas disponíveis para o modelo"):
        st.dataframe(
            pd.DataFrame(get_tools_catalog()),
            width="stretch",
            hide_index=True,
        )

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Olá! Eu sou o **Data Pilot**. Pergunte em português sobre receita, pedidos, "
                    "ticket médio, clientes únicos, receita média por cliente, cancelamentos, "
                    "ranking de cidades ou um período específico de datas."
                ),
                "tool_calls": [],
                "model_used": "",
            }
        ]

    # Sugestões rápidas de perguntas
    st.markdown("**Exemplos de perguntas:**")
    suggestions = [
        "Qual foi a receita total?",
        "Qual a receita média por cliente?",
        "Quais as 5 cidades que mais vendem?",
        "Faça um resumo entre 2025-01-01 e 2025-03-31",
        "Qual categoria vende mais?",
        "Qual a taxa de cancelamento?",
    ]
    pending_prompt = None
    cols = st.columns(3)
    for idx, text in enumerate(suggestions):
        if cols[idx % 3].button(text, key=f"sug_{idx}", width="stretch"):
            pending_prompt = text

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_tool_traces(msg.get("tool_calls", []))
                if msg.get("model_used"):
                    st.caption(f"Modelo: `{msg['model_used']}`")

    typed_prompt = st.chat_input("Pergunte algo sobre as vendas em português...")
    prompt = pending_prompt or typed_prompt

    if prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consultando o modelo e executando ferramentas Python..."):
                try:
                    history_for_api = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state["chat_messages"][:-1]
                    ]
                    response = run_agent(
                        user_message=prompt,
                        chat_history=history_for_api,
                        df=df,
                    )
                    serialized_traces = [
                        {"name": t.name, "arguments": t.arguments, "result": t.result}
                        for t in response.tool_calls
                    ]
                    st.markdown(response.answer)
                    _render_tool_traces(serialized_traces)
                    st.caption(f"Modelo: `{response.model_used}`")
                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": response.answer,
                            "tool_calls": serialized_traces,
                            "model_used": response.model_used,
                        }
                    )
                except AgentError as exc:
                    error_text = f"⚠️ {exc}"
                    st.error(error_text)
                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": error_text,
                            "tool_calls": [],
                            "model_used": "",
                        }
                    )


def main() -> None:
    try:
        df = get_sales_data()
    except Exception as exc:
        st.error(f"Não foi possível carregar os dados de vendas: {exc}")
        st.stop()

    config = load_openrouter_config()
    key_ok = bool(config["api_key"] and config["api_key"] != "sua_chave_openrouter_aqui")
    min_date, max_date = metrics.get_date_bounds(df)

    with st.sidebar:
        st.title("Data Pilot")
        st.caption("Painel de vendas em Python + chat com ferramentas via OpenRouter.")
        menu = st.radio(
            "Navegação",
            options=["📊 Painel de Vendas", "💬 Conversa com os Dados"],
            index=0,
        )

        st.divider()
        st.markdown("**Status da Base**")
        st.write(f"Registros limpos: **{len(df)}**")
        st.write(f"Período: **{min_date}** a **{max_date}**")
        st.caption(f"Fonte: `{CLEAN_DATA_PATH.name}` (`;` / `,`)")

        st.divider()
        st.markdown("**Status da IA**")
        st.write(f"Modelo: `{config['model']}`")
        if key_ok:
            st.success("Chave OpenRouter configurada")
        else:
            st.warning("Chave `.env` pendente")

        if menu == "💬 Conversa com os Dados":
            if st.button("Limpar conversa", width="stretch"):
                st.session_state.pop("chat_messages", None)
                st.rerun()

    if menu == "📊 Painel de Vendas":
        render_dashboard(df)
    else:
        render_chat(df)


if __name__ == "__main__":
    main()
