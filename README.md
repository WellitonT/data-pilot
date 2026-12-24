# Data Pilot

Painel de vendas em Python (**Streamlit** + **Plotly**) integrado a um **chat com agente de IA via OpenRouter** usando chamada de ferramentas (*tool calling*) sem frameworks de agentes.

> **Regra de ouro:** o **Python calcula**, a **IA só explica**. O modelo de linguagem nunca recebe a tabela crua para fazer contas de cabeça — ele escolhe qual função Python chamar e responde em português apenas com os números exatos devolvidos pelo código.

---

## O Que o Data Pilot Faz

A aplicação possui dois menus na barra lateral:

1. **Painel de Vendas**
   - Indicadores (cards) com **Receita Total**, **Pedidos Concluídos**, **Ticket Médio**, **Clientes Únicos**, **Receita Média por Cliente** e **Taxa de Cancelamento**.
   - Filtro por **categoria** (ex.: Eletrônicos, Casa e Cozinha, Esportes, Livros, Moda) e por **período de datas**.
   - Gráfico interativo de **Receita por Mês** (Plotly).
   - Gráfico interativo de **Top 5 Cidades que Mais Vendem** (Plotly).
   - Prévia da base limpa (`sales_clean.csv`) com opção de download no formato `;` / `,`.

2. **Conversa com os Dados**
   - Chat em português conectado ao modelo gratuito `openrouter/free` pelo OpenRouter.
   - O modelo decide sozinho qual ferramenta Python acionar a partir das descrições e parâmetros em JSON Schema.
   - Cada resposta exibe um expander **"Ferramentas Python executadas"** mostrando o nome da função chamada, os argumentos e o JSON exato devolvido pelo Python — permitindo auditar que os números do chat batem com os do painel.
   - Tratamento de erros comuns do modelo gratuito (chave ausente/inválida, HTTP 429 de limite de uso, timeout e resposta vazia).

---

## Origem dos Dados e Pipeline de Limpeza

Para que o projeto funcione imediatamente de ponta a ponta e seja reprodutível, os dados em [`data/raw/sales.csv`](data/raw/sales.csv) são **sintéticos** e gerados pelo script [`src/generate_sample_data.py`](src/generate_sample_data.py) (`seed=42`).

> Você pode substituir `data/raw/sales.csv` pela planilha original da aula mantendo as colunas: `order_id`, `data`, `cliente_id`, `categoria`, `produto`, `cidade`, `quantidade`, `preco_unitario` e `status`.

A camada de preparação ([`src/data_prep.py`](src/data_prep.py)):
1. Lê `data/raw/sales.csv` com `pandas`.
2. Converte datas em formatos mistos (`YYYY-MM-DD` e `DD/MM/YYYY`).
3. Padroniza a coluna `status` (remove espaços/acentos e converte variações para `concluido`, `cancelado` ou `pendente`).
4. Remove registros duplicados (linhas idênticas e `order_id` repetidos).
5. Cria a coluna `receita = quantidade * preco_unitario`.
6. Salva [`data/processed/sales_clean.csv`](data/processed/sales_clean.csv) usando `;` como separador e `,` como separador decimal — e lê o arquivo exatamente da mesma forma.

Resumo da execução atual:
- Linhas cruas: **252** (12 duplicados propositais)
- Linhas limpas: **240** (`2025-01-08` a `2025-12-27`)

---

## Arquitetura em Camadas

```text
data-pilot/
├── .env.example                 # Modelo das variáveis de ambiente (sem segredos)
├── .gitignore                   # Garante que .env e arquivos temporários não sejam versionados
├── .streamlit/
│   └── config.toml              # Tema visual do painel
├── app.py                       # Interface Streamlit (Painel + Chat)
├── requirements.txt             # Dependências Python
├── data/
│   ├── raw/
│   │   └── sales.csv            # Planilha crua (com inconsistências para limpeza)
│   └── processed/
│       └── sales_clean.csv      # Planilha limpa (separador ';' e decimal ',')
├── src/
│   ├── __init__.py
│   ├── generate_sample_data.py  # Gerador reprodutível do dataset sintético
│   ├── data_prep.py             # Camada 1: limpeza e padronização com pandas
│   ├── metrics.py               # Camada 2: cálculo determinístico das métricas
│   ├── tools.py                 # Definição JSON Schema + despachante Python
│   └── agent.py                 # Camada 4/5: chamada REST ao OpenRouter com tool calling
└── tests/
    └── test_metrics_and_tools.py # Testes unitários, consistência painel ↔ chat e mock do agente
```

---

## Regra de Negócio das Métricas

Todas as métricas financeiras e de clientes consideram **somente pedidos com `status == "concluido"`**.  
A única exceção é a **taxa de cancelamento**, que divide pedidos `cancelado` pelo total de pedidos no recorte filtrado.

Valores de referência da base atual (sem filtros):

| Métrica | Valor |
|---|---|
| Receita Total | R$ 75.374,27 |
| Pedidos Concluídos | 196 |
| Ticket Médio | R$ 384,56 |
| Clientes Únicos | 83 |
| Receita Média por Cliente | R$ 908,12 |
| Taxa de Cancelamento | 10,83% (26 de 240 pedidos) |

---

## Ferramentas Disponíveis para o Modelo

Definidas em [`src/tools.py`](src/tools.py) e executadas reaproveitando exatamente as funções de [`src/metrics.py`](src/metrics.py):

| Ferramenta | O que calcula | Parâmetros |
|---|---|---|
| `get_total_revenue` | Receita total de pedidos concluídos | `categoria`, `data_inicio`, `data_fim` |
| `get_total_orders` | Quantidade de pedidos concluídos | `categoria`, `data_inicio`, `data_fim` |
| `get_average_ticket` | Ticket médio (receita ÷ pedidos concluídos) | `categoria`, `data_inicio`, `data_fim` |
| `get_unique_customers` | Clientes únicos com pedido concluído | `categoria`, `data_inicio`, `data_fim` |
| `get_average_revenue_per_customer` | Receita média por cliente único *(melhoria)* | `categoria`, `data_inicio`, `data_fim` |
| `get_cancellation_rate` | Percentual de pedidos cancelados sobre o total | `categoria`, `data_inicio`, `data_fim` |
| `get_revenue_by_month` | Série mensal de receita e pedidos concluídos | `categoria`, `data_inicio`, `data_fim` |
| `get_top_cities` | Ranking das cidades com maior receita *(melhoria)* | `top_n`, `categoria`, `data_inicio`, `data_fim` |
| `get_revenue_by_category` | Comparativo de receita por categoria | `data_inicio`, `data_fim` |
| `get_sales_summary_by_period` | Resumo completo para um período de datas *(melhoria)* | `data_inicio`*, `data_fim`*, `categoria` |

`*` parâmetros obrigatórios.

---

## Melhorias Implementadas

Além do fluxo base do desafio, o projeto entrega os quatro caminhos de evolução:

1. **Nova métrica:** *Receita Média por Cliente* (`get_average_revenue_per_customer`), exibida no painel e disponível no chat.
2. **Novo gráfico:** *Top 5 Cidades que Mais Vendem* (`get_top_cities`), em barras horizontais no Plotly, também consultável pelo chat.
3. **Nova intenção com parâmetros:** *Resumo por período de datas* (`get_sales_summary_by_period`), exigindo `data_inicio` e `data_fim` (`YYYY-MM-DD`) e aceitando `categoria` opcional — além de filtros opcionais de categoria (sem sensibilidade a acentos) e datas nas demais ferramentas.
4. **Portfólio e qualidade:** este `README.md` completo, `.env.example`, `.gitignore`, tema configurado em `.streamlit/config.toml` e suíte de testes automatizados em [`tests/test_metrics_and_tools.py`](tests/test_metrics_and_tools.py).

---

## Como Instalar, Configurar e Rodar

### 1. Pré-requisitos
- Python 3.10+
- Conta gratuita no [OpenRouter](https://openrouter.ai/) para gerar uma API Key

### 2. Instale as dependências
```bash
pip install -r requirements.txt
```

### 3. Configure o arquivo `.env`
Copie `.env.example` para `.env` e preencha sua chave:

```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

Conteúdo esperado do `.env`:
```env
OPENROUTER_API_KEY=sk-or-v1-sua-chave-aqui
OPENROUTER_MODEL=openrouter/free
OPENROUTER_SITE_URL=http://localhost:8501
OPENROUTER_APP_NAME=Data Pilot
```

> **Dica:** o modelo `openrouter/free` tem limite de uso e pode oscilar em velocidade. Caso escolha outro modelo no OpenRouter, confirme na página dele se há suporte a **tool calling**.

### 4. (Opcional) Regere os dados e execute o pipeline de limpeza
```bash
python -m src.generate_sample_data
python -m src.data_prep
```

### 5. Execute o painel com Streamlit
Rode sempre com `streamlit run` (e não como script Python comum):

```bash
streamlit run app.py
```

### 6. Execute os testes automatizados
```bash
python -m unittest discover -s tests -v
```

---

## Checklist Antes de Publicar no GitHub

- [x] `.env` está no `.gitignore` e apenas `.env.example` foi versionado
- [x] Números do chat vêm das mesmas funções Python usadas no painel
- [x] Todo arquivo e pasta citado neste README existe e tem conteúdo
- [x] Nome do repositório legível, em minúsculas e sem acento (`data-pilot`)
- [ ] Adicionar prints do painel e de uma conversa respondida ao publicar seu portfólio
- [ ] Enviar no desafio o link do repositório público (ex.: `https://github.com/SEU-USUARIO/data-pilot`)
