import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# CONFIGURAÇÕES
PASTA_BASE = os.path.dirname(os.path.abspath(__file__))

# Bases utilizadas
ARQUIVO_CLIENTES = os.path.join(PASTA_BASE, r"C:\Users\onlys\PycharmProjects\analise_varejo\base_dados\clientes.csv")
ARQUIVO_PRODUTOS = os.path.join(PASTA_BASE, r"C:\Users\onlys\PycharmProjects\analise_varejo\base_dados\produtos.csv")
ARQUIVO_VENDAS = os.path.join(PASTA_BASE, r"C:\Users\onlys\PycharmProjects\analise_varejo\base_dados\vendas.csv")

PASTA_SAIDA = os.path.join(PASTA_BASE, "resultado_analise")
PASTA_GRAFICOS = os.path.join(PASTA_SAIDA, "graficos")

os.makedirs(PASTA_GRAFICOS, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s")

logger = logging.getLogger("analise_varejo")
sns.set_theme(style="whitegrid")

# FUNÇÕES DE IMPORTAÇÃO E VALIDAÇÃO

def carregar_dados():
    """Lê os três arquivos CSV e retorna os DataFrames."""

    clientes = pd.read_csv(ARQUIVO_CLIENTES)
    produtos = pd.read_csv(ARQUIVO_PRODUTOS)
    vendas = pd.read_csv(ARQUIVO_VENDAS)

    logger.info("Clientes carregados: %d registros", len(clientes))
    logger.info("Produtos carregados: %d registros", len(produtos))
    logger.info("Vendas carregadas: %d registros", len(vendas))

    return clientes, produtos, vendas

def mostrar_resumo(df, nome):
    """Exibe estrutura, tipos, nulos e duplicidades."""

    print("\n" + "=" * 70)
    print(f"RESUMO DA TABELA: {nome.upper()}")
    print("=" * 70)

    print(f"\nDimensão: {df.shape[0]} linhas x {df.shape[1]} colunas")

    print("\nTipos de dados:")
    print(df.dtypes)

    print("\nValores ausentes:")
    print(df.isna().sum())

    print(f"\nLinhas duplicadas: {df.duplicated().sum()}")

    print("\nPrimeiras cinco linhas:")
    print(df.head())

# LIMPEZA E PREPARAÇÃO
def padronizar_colunas(df):
    """Padroniza nomes das colunas."""

    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False))

    return df

def limpar_textos(df):
    """Remove espaços extras e padroniza campos de texto."""

    df = df.copy()
    for coluna in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        df[coluna] = (
            df[coluna]
            .astype("string")
            .str.strip()
            .replace("", pd.NA))

    return df

def preparar_dados(clientes, produtos, vendas):
    """
    Limpa e padroniza as três tabelas.

    Tratamentos realizados:
        - Padronização dos nomes das colunas;
        - Remoção de espaços extras;
        - Remoção de duplicidades;
        - Conversão de data;
        - Conversão de campos numéricos;
        - Tratamento de valores ausentes;
        - Correção de valores negativos.
    """

    clientes = limpar_textos(padronizar_colunas(clientes))

    produtos = limpar_textos(padronizar_colunas(produtos))

    vendas = limpar_textos(padronizar_colunas(vendas))

    # Remove linhas totalmente duplicadas.
    clientes = clientes.drop_duplicates()
    produtos = produtos.drop_duplicates()
    vendas = vendas.drop_duplicates()

    # Padronização das datas.
    clientes["cadastro"] = pd.to_datetime(
        clientes["cadastro"],
        errors="coerce")

    vendas["data_venda"] = pd.to_datetime(
        vendas["data_venda"],
        errors="coerce")

    # Conversão dos campos numéricos.
    colunas_clientes = ["cliente_id", "idade"]

    colunas_produtos = [
        "produto_id",
        "preco",
        "estoque"]

    colunas_vendas = [
        "venda_id",
        "cliente_id",
        "produto_id",
        "quantidade",
        "preco_unitario",
        "desconto",
        "valor_total"]

    for coluna in colunas_clientes:
        clientes[coluna] = pd.to_numeric(
            clientes[coluna],
            errors="coerce")

    for coluna in colunas_produtos:
        produtos[coluna] = pd.to_numeric(
            produtos[coluna],
            errors="coerce")

    for coluna in colunas_vendas:
        vendas[coluna] = pd.to_numeric(
            vendas[coluna],
            errors="coerce")

    # Valores ausentes numéricos.
    clientes["idade"] = (
        clientes["idade"]
        .fillna(clientes["idade"].median()))

    produtos["preco"] = (
        produtos["preco"]
        .fillna(produtos["preco"].median()))

    produtos["estoque"] = (
        produtos["estoque"]
        .fillna(0))

    for coluna in [
        "quantidade",
        "preco_unitario",
        "desconto",
        "valor_total"]:
        vendas[coluna] = vendas[coluna].fillna(0)

    # Valores negativos são inconsistentes nesses campos.
    clientes["idade"] = clientes["idade"].clip(
        lower=0,
        upper=120)

    produtos["preco"] = produtos["preco"].clip(lower=0)

    produtos["estoque"] = produtos["estoque"].clip(lower=0)

    vendas["quantidade"] = vendas["quantidade"].clip(lower=0)

    vendas["preco_unitario"] = (
        vendas["preco_unitario"]
        .clip(lower=0))

    vendas["desconto"] = vendas["desconto"].clip(lower=0 )

    vendas["valor_total"] = (
        vendas["valor_total"]
        .clip(lower=0))

    # Padronização de categorias.
    clientes["sexo"] = (
        clientes["sexo"]
        .str.upper())

    clientes["uf"] = (
        clientes["uf"]
        .str.upper())

    produtos["categoria"] = (
        produtos["categoria"]
        .str.title())

    produtos["marca"] = (
        produtos["marca"]
        .str.title() )

    vendas["canal"] = (
        vendas["canal"]
        .str.title())

    # Remove registros sem identificadores essenciais.
    clientes = clientes.dropna(
        subset=["cliente_id"])

    produtos = produtos.dropna(
        subset=["produto_id"])

    vendas = vendas.dropna(
        subset=[
            "venda_id",
            "cliente_id",
            "produto_id",
            "data_venda" ])

    # Converte IDs para inteiros.
    for coluna in ["cliente_id", "idade"]:
        clientes[coluna] = (
            clientes[coluna]
            .astype("int64"))

    produtos["produto_id"] = (
        produtos["produto_id"]
        .astype("int64"))

    for coluna in [
        "venda_id",
        "cliente_id",
        "produto_id"]:
        vendas[coluna] = (
            vendas[coluna]
            .astype("int64"))

    return clientes, produtos, vendas

# COLUNAS DERIVADAS
def criar_colunas_derivadas(clientes, produtos,vendas):

    """
    Cria novas colunas para ampliar a análise.

    Colunas criadas:
    1. ano_venda
    2. mes_venda
    3. nome_mes
    4. faturamento_bruto
    5. ticket_medio_item
    6. faixa_etaria
    7. valor_estoque
    """

    clientes = clientes.copy()
    produtos = produtos.copy()
    vendas = vendas.copy()

    # Colunas derivadas da data.
    vendas["ano_venda"] = (
        vendas["data_venda"].dt.year )

    vendas["mes_venda"] = (
        vendas["data_venda"].dt.month)

    vendas["nome_mes"] = (
        vendas["data_venda"]
        .dt.month_name(locale="pt_BR"))

    # Valor antes do desconto.
    vendas["faturamento_bruto"] = (
        vendas["quantidade"]
        * vendas["preco_unitario"])

    # Valor médio por unidade.
    vendas["ticket_medio_item"] = np.where(
        vendas["quantidade"] > 0,
        vendas["valor_total"]
        / vendas["quantidade"],
        0)

    # Faixas etárias dos clientes.
    clientes["faixa_etaria"] = pd.cut(
        clientes["idade"],
        bins=[0, 24, 39, 59, 120],
        labels=[
            "Até 24 anos",
            "25 a 39 anos",
            "40 a 59 anos",
            "60 anos ou mais"
        ],
        include_lowest=True)

    # Valor financeiro aproximado do estoque.
    produtos["valor_estoque"] = (
        produtos["preco"]
        * produtos["estoque"])

    return clientes, produtos, vendas

# INTEGRAÇÃO DAS TABELAS
def criar_base_analitica(clientes, produtos, vendas):

    """
    Relaciona as tabelas por:
    vendas.cliente_id -> clientes.cliente_id
    vendas.produto_id -> produtos.produto_id
    """

    base = vendas.merge(
        clientes,
        on="cliente_id",
        how="left",
        suffixes=("", "_cliente")
    )

    base = base.merge(
        produtos,
        on="produto_id",
        how="left",
        suffixes=("", "_produto"))

    return base

# ANÁLISES EXPLORATÓRIAS
def executar_analises(base, clientes, produtos):
    """
    Executa pelo menos cinco análises:

    1. Estatísticas descritivas;
    2. Distribuição do faturamento;
    3. Correlação entre variáveis numéricas;
    4. Identificação de outliers;
    5. Evolução temporal;
    6. Ranking de categorias;
    7. Análise por canal.
    """

    resultados = {}

    # 1. Média, mediana, mínimo e máximo.
    estatisticas = (
        base[
            [
                "quantidade",
                "preco_unitario",
                "desconto",
                "valor_total"
            ]
        ]
        .describe()
        .T)

    estatisticas["mediana"] = (
        base[
            [
                "quantidade",
                "preco_unitario",
                "desconto",
                "valor_total"
            ]
        ]
        .median())

    resultados["estatisticas"] = estatisticas

    # 2. Distribuição do faturamento.
    resultados["distribuicao"] = (
        base["valor_total"].describe())

    # 3. Correlação.
    colunas_numericas = [
        "quantidade",
        "preco_unitario",
        "desconto",
        "valor_total",
        "idade"]

    resultados["correlacao"] = (
        base[colunas_numericas]
        .corr(numeric_only=True))

    # 4. Outliers pelo método IQR.
    q1 = base["valor_total"].quantile(0.25)
    q3 = base["valor_total"].quantile(0.75)

    iqr = q3 - q1

    limite_inferior = q1 - 1.5 * iqr
    limite_superior = q3 + 1.5 * iqr

    outliers = base[
        (base["valor_total"] < limite_inferior)
        |
        (base["valor_total"] > limite_superior)]

    resultados["outliers"] = outliers

    # 5. Evolução mensal.
    resultados["vendas_mensais"] = (
        base
        .groupby(
            base["data_venda"].dt.to_period("M")
        )["valor_total"]
        .sum()
        .reset_index())

    resultados["vendas_mensais"][
        "data_venda"
    ] = (
        resultados["vendas_mensais"]
        ["data_venda"]
        .astype(str))

    # 6. Categorias.
    resultados["categoria"] = (
        base
        .groupby(
            "categoria",
            as_index=False
        )
        .agg(
            faturamento=(
                "valor_total",
                "sum" ),
            quantidade_vendida=(
                "quantidade",
                "sum"))
        .sort_values(
            "faturamento",
            ascending=False ) )

    # 7. Canais.
    resultados["canal"] = (
        base
        .groupby(
            "canal",
            as_index=False)
        .agg(
            faturamento=(
                "valor_total",
                "sum" ),
            vendas=(
                "venda_id",
                "count"))
        .sort_values(
            "faturamento",
            ascending=False))

    # Indicadores principais.
    resultados["kpis"] = {
        "faturamento_total":
            base["valor_total"].sum(),

        "quantidade_vendas":
            base["venda_id"].nunique(),

        "clientes_ativos":
            base["cliente_id"].nunique(),

        "produtos_vendidos":
            base["produto_id"].nunique(),

        "ticket_medio":
            base.groupby(
                "venda_id"
            )["valor_total"].sum().mean(),

        "quantidade_outliers":
            len(outliers)}

    return resultados

# VISUALIZAÇÕES
def criar_visualizacoes(base, resultados):
    """
    Cria visualizações diferentes:

    1. Histograma;
    2. Gráfico de linha;
    3. Gráfico de barras;
    4. Gráfico de dispersão;
    5. Mapa de calor;
    6. Gráfico de pizza;
    7. Tabela analítica.
    """

    # 1. Histograma.
    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=base,
        x="valor_total",
        bins=30,
        kde=True)

    plt.title("Distribuição do Valor Total das Vendas")
    plt.xlabel("Valor total da venda (R$)")
    plt.ylabel("Quantidade de registros")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PASTA_GRAFICOS,
            "01_histograma_valor_vendas.png"), dpi=300)

    plt.show()
    plt.close()

    plt.close()

    # 2. Linha temporal.
    mensal = resultados["vendas_mensais"]

    plt.figure(figsize=(12, 6))

    plt.plot(
        mensal["data_venda"],
        mensal["valor_total"],
        marker="o")

    plt.title("Evolução Mensal do Faturamento")
    plt.xlabel("Mês")
    plt.ylabel("Faturamento (R$)")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PASTA_GRAFICOS,
            "02_linha_faturamento_mensal.png"), dpi=300)

    plt.show()
    plt.close()

    plt.close()

    # 3. Barras por categoria.
    categoria = resultados["categoria"]

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=categoria,
        x="faturamento",
        y="categoria")

    plt.title("Faturamento por Categoria de Produto" )
    plt.xlabel("Faturamento (R$)")
    plt.ylabel("Categoria")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PASTA_GRAFICOS,
            "03_barras_categoria.png"), dpi=300)

    plt.show()
    plt.close()

    plt.close()

    # 4. Dispersão.
    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=base,
        x="quantidade",
        y="valor_total",
        hue="canal",
        alpha=0.7)

    plt.title( "Relação entre Quantidade e Valor Total")
    plt.xlabel("Quantidade de itens")
    plt.ylabel("Valor total (R$)")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PASTA_GRAFICOS,
            "04_dispersao_quantidade_valor.png"), dpi=300)

    plt.show()
    plt.close()

    plt.close()

    # 5. Mapa de calor.
    correlacao = resultados["correlacao"]
    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlacao,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0)

    plt.title( "Correlação entre Variáveis Numéricas")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PASTA_GRAFICOS,
            "05_mapa_calor_correlacao.png" ), dpi=300)

    plt.show()
    plt.close()

    plt.close()

    # 6. Pizza por canal.
    canal = resultados["canal"]

    plt.figure(figsize=(8, 8))

    plt.pie(
        canal["faturamento"],
        labels=canal["canal"],
        autopct="%1.1f%%",
        startangle=90)

    plt.title( "Participação do Faturamento por Canal")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PASTA_GRAFICOS,
            "06_pizza_canal.png"), dpi=300)

    plt.show()
    plt.close()

    plt.close()

    # 7. Tabela de categorias.
    tabela = resultados["categoria"].copy()

    tabela["faturamento"] = (
        tabela["faturamento"]
        .map(
            lambda valor:
            f"R$ {valor:,.2f}"
            .replace(
                ",",
                "X"
            )
            .replace(
                ".",
                ","
            )
            .replace(
                "X",
                "."
            )
        )
    )

    tabela.to_csv(
        os.path.join(
            PASTA_SAIDA,
            "tabela_faturamento_categoria.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # Gráfico interativo 1.
    grafico_interativo = px.line(
        mensal,
        x="data_venda",
        y="valor_total",
        markers=True,
        title="Evolução Interativa do Faturamento Mensal",
        labels={
            "data_venda": "Mês",
            "valor_total": "Faturamento (R$)"
        }
    )

    grafico_interativo.write_html(
        os.path.join(
            PASTA_GRAFICOS,
            "07_linha_interativa.html"
        )
    )

    # Gráfico interativo 2.
    barras_interativas = px.bar(
        categoria,
        x="categoria",
        y="faturamento",
        color="categoria",
        title="Faturamento Interativo por Categoria",
        labels={
            "categoria": "Categoria",
            "faturamento": "Faturamento (R$)"
        }
    )

    barras_interativas.write_html(
        os.path.join(
            PASTA_GRAFICOS,
            "08_barras_interativas.html"
        )
    )

    # Gráfico interativo 3.
    dispersao_interativa = px.scatter(
        base,
        x="quantidade",
        y="valor_total",
        color="canal",
        hover_data=[
            "nome_produto",
            "categoria",
            "nome"
        ],
        title=(
            "Relação Interativa entre "
            "Quantidade e Valor"
        ),
        labels={
            "quantidade":
                "Quantidade",

            "valor_total":
                "Valor total (R$)",

            "canal":
                "Canal de venda"
        }
    )

    dispersao_interativa.write_html(
        os.path.join(
            PASTA_GRAFICOS,
            "09_dispersao_interativa.html"
        )
    )

# RELATÓRIO NO CONSOLE

def formatar_moeda(valor):
    """Formata valores no padrão brasileiro."""

    texto = f"{valor:,.2f}"

    return (
        "R$ "
        + texto
        .replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )


def gerar_relatorio(
    base,
    resultados
):
    """Gera relatório HTML com os principais insights."""

    kpis = resultados["kpis"]

    categoria_top = (
        resultados["categoria"]
        .iloc[0]
    )

    canal_top = (
        resultados["canal"]
        .iloc[0]
    )

    relatorio = f"""
<!DOCTYPE html>
<html lang="pt-BR">

<head>

<meta charset="UTF-8">

<title>
Relatório de Análise de Varejo
</title>

<style>

body {{
    font-family: Arial, sans-serif;
    margin: 40px;
    color: #222;
    background: #f5f7fa;
}}

h1 {{
    color: #17365d;
}}

h2 {{
    color: #24527a;
    margin-top: 35px;
}}

.card {{
    display: inline-block;
    width: 220px;
    margin: 10px;
    padding: 20px;
    background: white;
    border-radius: 10px;
    box-shadow: 0 2px 8px #bbb;
}}

.valor {{
    font-size: 24px;
    font-weight: bold;
    color: #0b6e4f;
}}

img {{
    max-width: 100%;
    margin-top: 20px;
    border: 1px solid #ddd;
}}

</style>

</head>

<body>

<h1>
Relatório — Análise de Vendas do Varejo
</h1>

<p>
Este relatório apresenta os resultados da análise
exploratória, do tratamento dos dados e das
visualizações produzidas a partir das tabelas
de clientes, produtos e vendas.
</p>

<h2>
Indicadores principais
</h2>

<div class="card">
Faturamento total
<div class="valor">
{formatar_moeda(kpis["faturamento_total"])}
</div>
</div>

<div class="card">
Quantidade de vendas
<div class="valor">
{kpis["quantidade_vendas"]}
</div>
</div>

<div class="card">
Clientes ativos
<div class="valor">
{kpis["clientes_ativos"]}
</div>
</div>

<div class="card">
Produtos vendidos
<div class="valor">
{kpis["produtos_vendidos"]}
</div>
</div>

<div class="card">
Ticket médio
<div class="valor">
{formatar_moeda(kpis["ticket_medio"])}
</div>
</div>

<h2>
Principais insights
</h2>

<ul>

<li>
A categoria com maior faturamento foi
<strong>{categoria_top["categoria"]}</strong>,
com {formatar_moeda(categoria_top["faturamento"])}.
</li>

<li>
O canal com maior faturamento foi
<strong>{canal_top["canal"]}</strong>,
com {formatar_moeda(canal_top["faturamento"])}.
</li>

<li>
Foram identificados
<strong>{kpis["quantidade_outliers"]}</strong>
registros classificados como possíveis outliers
pelo método do intervalo interquartil (IQR).
</li>

<li>
A análise de correlação permite avaliar a
relação entre quantidade, preço, desconto,
valor total e idade do cliente.
</li>

<li>
A evolução mensal permite identificar períodos
de crescimento, redução e possíveis padrões
sazonais nas vendas.
</li>

</ul>

<h2>
Tratamentos realizados
</h2>

<ul>

<li>
Padronização dos nomes das colunas.
</li>

<li>
Remoção de espaços extras em campos textuais.
</li>

<li>
Conversão de datas e campos numéricos.
</li>

<li>
Tratamento de valores ausentes.
</li>

<li>
Remoção de registros duplicados.
</li>

<li>
Correção de valores negativos em campos
que não podem apresentar números negativos.
</li>

<li>
Criação de colunas derivadas temporais,
financeiras e demográficas.
</li>

</ul>

<h2>
Conclusão
</h2>

<p>
A integração das tabelas permitiu analisar
o comportamento das vendas considerando
clientes, produtos, categorias e canais.
Os indicadores e visualizações fornecem
uma visão organizada do desempenho comercial
e podem apoiar decisões relacionadas a
estoque, campanhas, canais de venda e
priorização de produtos.
</p>

</body>

</html>
"""

    caminho = os.path.join(
        PASTA_SAIDA,
        "relatorio_analise_varejo.html"
    )

    with open(
        caminho,
        "w",
        encoding="utf-8"
    ) as arquivo:

        arquivo.write(relatorio)


# ============================================================
# SALVAMENTO DAS BASES TRATADAS
# ============================================================

def salvar_bases(
    clientes,
    produtos,
    vendas,
    base
):
    """Salva os dados tratados e a base integrada."""

    clientes.to_csv(
        os.path.join(
            PASTA_SAIDA,
            "clientes_tratados.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    produtos.to_csv(
        os.path.join(
            PASTA_SAIDA,
            "produtos_tratados.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    vendas.to_csv(
        os.path.join(
            PASTA_SAIDA,
            "vendas_tratadas.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    base.to_csv(
        os.path.join(
            PASTA_SAIDA,
            "base_analitica_varejo.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

# FUNÇÃO PRINCIPAL
def main():

    print(
        "\nINICIANDO O PROJETO "
        "DE ANÁLISE DE VAREJO\n")

    # 1. Importação.
    clientes, produtos, vendas = (
        carregar_dados())

    # 2. Análise inicial.
    mostrar_resumo(
        clientes,
        "Clientes - dados brutos")

    mostrar_resumo(
        produtos,
        "Produtos - dados brutos")

    mostrar_resumo(
        vendas,
        "Vendas - dados brutos" )

    # 3. Limpeza.
    clientes, produtos, vendas = (
        preparar_dados(
            clientes,
            produtos,
            vendas
        ) )

    # 4. Colunas derivadas.
    clientes, produtos, vendas = (
        criar_colunas_derivadas(
            clientes,
            produtos,
            vendas
        ) )

    # 5. Integração.
    base = criar_base_analitica(
        clientes,
        produtos,
        vendas)

    # 6. Análises exploratórias.
    resultados = executar_analises(
        base,
        clientes,
        produtos )

    print(
        "\nESTATÍSTICAS DESCRITIVAS\n" )

    print(
        resultados["estatisticas"])

    print(
        "\nMATRIZ DE CORRELAÇÃO\n" )

    print(
        resultados["correlacao"])

    print(
        "\nPOSSÍVEIS OUTLIERS: "
        f"{len(resultados['outliers'])}")

    # 7. Visualizações.
    criar_visualizacoes(
        base,
        resultados )

    # 8. Salvamento.
    salvar_bases(
        clientes,
        produtos,
        vendas,
        base)

    # 9. Relatório.
    gerar_relatorio(
        base,
        resultados)

    print(
        "\nPROJETO CONCLUÍDO!")

    print(
        f"\nArquivos salvos em:\n"
        f"{PASTA_SAIDA}")

# PONTO DE ENTRADA
if __name__ == "__main__":
    main()
