from pathlib import Path
import pandas as pd


# =========================
# CONFIGURAÇÕES BÁSICAS
# =========================

BASE_DIR = Path(__file__).resolve().parent
LANDING_DIR = BASE_DIR / "landing"
DW_DIR = BASE_DIR / "dw"


def carregar_bronze() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Lê os arquivos da camada BRONZE (dados crus) a partir da pasta landing/.
    Espera:
      - landing/vendas_raw.csv
      - landing/clientes_raw.csv
    """
    vendas_path = LANDING_DIR / "vendas_raw.csv"
    clientes_path = LANDING_DIR / "clientes_raw.csv"

    if not vendas_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {vendas_path}")
    if not clientes_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {clientes_path}")

    vendas = pd.read_csv(vendas_path)
    clientes = pd.read_csv(clientes_path)

    print(f"[BRONZE] vendas_raw: {vendas.shape[0]} linhas")
    print(f"[BRONZE] clientes_raw: {clientes.shape[0]} linhas")

    return vendas, clientes


def tratar_silver(vendas: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica regras de qualidade mínimas na camada SILVER:
      - Remove vendas duplicadas
      - Remove vendas com valor negativo
      - Remove registros sem id_cliente ou data_venda
      - Ajusta tipos de data e valor
    """
    vendas = (
        vendas
        .drop_duplicates(subset=["id_venda"])
        .query("valor_venda >= 0")
        .dropna(subset=["id_cliente", "data_venda"])
        .copy()
    )

    vendas["data_venda"] = pd.to_datetime(vendas["data_venda"])
    vendas["valor_venda"] = pd.to_numeric(vendas["valor_venda"], errors="coerce")

    # Remove linhas onde valor_venda virou NaN após conversão
    vendas = vendas.dropna(subset=["valor_venda"])

    print(f"[SILVER] silver_vendas: {vendas.shape[0]} linhas após tratamento")

    return vendas


def modelar_dim_cliente(clientes: pd.DataFrame) -> pd.DataFrame:
    """
    Cria a dimensão de clientes:
      - Deriva flag 'ativo' a partir da coluna status
      - Mantém apenas colunas relevantes
      - Remove duplicados por id_cliente
    """
    dim = (
        clientes
        .assign(
            ativo=lambda df: df["status"].eq("ATIVO").astype(int)
        )[["id_cliente", "nome", "cidade", "segmento", "ativo"]]
        .drop_duplicates(subset=["id_cliente"])
        .copy()
    )

    print(f"[DIM] dim_cliente: {dim.shape[0]} linhas")

    return dim


def modelar_fato_vendas(vendas: pd.DataFrame, dim_cliente: pd.DataFrame) -> pd.DataFrame:
    """
    Cria o fato de vendas:
      - Faz join com a dimensão de cliente
      - Define ano_mes (periodicidade mensal)
      - Escolhe uma coluna de segmento consistente
    """
    fato = vendas.merge(
        dim_cliente,
        on="id_cliente",
        how="left",
        suffixes=("_venda", "_cliente"),
    )

    # Cria a coluna de período (ano-mês)
    fato["ano_mes"] = fato["data_venda"].dt.to_period("M")

    # Usa o segmento vindo da dimensão cliente, se existir
    if "segmento_cliente" in fato.columns:
        fato["segmento"] = fato["segmento_cliente"]
    elif "segmento_venda" in fato.columns:
        fato["segmento"] = fato["segmento_venda"]

    cols_saida = [
        "id_venda",
        "id_cliente",
        "data_venda",
        "ano_mes",
        "segmento",
        "valor_venda",
    ]

    fato = fato[cols_saida].copy()

    print(f"[FATO] fato_vendas: {fato.shape[0]} linhas")

    return fato


def calcular_kpis_mensais(fato: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega KPIs mensais a partir do fato_vendas:
      - receita_total
      - qtd_vendas
      - clientes_unicos
      - ticket_medio
      - receita_por_cliente
      - queda_receita_perc (mês contra mês)
    """
    kpi = (
        fato
        .groupby("ano_mes")
        .agg(
            receita_total=("valor_venda", "sum"),
            qtd_vendas=("id_venda", "count"),
            clientes_unicos=("id_cliente", "nunique"),
        )
        .reset_index()
    )

    # Evita divisão por zero
    kpi["ticket_medio"] = kpi["receita_total"] / kpi["qtd_vendas"].where(
        kpi["qtd_vendas"] != 0, other=pd.NA
    )
    kpi["receita_por_cliente"] = kpi["receita_total"] / kpi["clientes_unicos"].where(
        kpi["clientes_unicos"] != 0, other=pd.NA
    )

    # Lag de receita para cálculo de queda
    kpi["receita_lag"] = kpi["receita_total"].shift(1)

    # Calcula % de queda somente quando houver base de comparação
    kpi["queda_receita_perc"] = (
        (kpi["receita_total"] - kpi["receita_lag"]) / kpi["receita_lag"] * 100
    )

    print(f"[KPI] kpi_mensal: {kpi.shape[0]} linhas")

    return kpi


def salvar_parquet(df: pd.DataFrame, path: str) -> None:
    """
    Salva o DataFrame em formato Parquet no caminho informado.
    Cria as pastas, se necessário.
    """
    output_path = DW_DIR / path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"[SALVO] {output_path}")


def pipeline_dw() -> None:
    """
    Orquestra o pipeline completo:
      BRONZE → SILVER → DIM/FATO → KPI → PARQUET
    """
    print(">>> Iniciando pipeline DW (BRONZE → SILVER → DIM/FATO → KPI)")

    vendas_raw, clientes_raw = carregar_bronze()

    silver_vendas = tratar_silver(vendas_raw)
    dim_cliente = modelar_dim_cliente(clientes_raw)
    fato_vendas = modelar_fato_vendas(silver_vendas, dim_cliente)
    kpis = calcular_kpis_mensais(fato_vendas)

    salvar_parquet(dim_cliente, "dim_cliente.parquet")
    salvar_parquet(fato_vendas, "fato_vendas.parquet")
    salvar_parquet(kpis, "kpi_mensal.parquet")

    print("✔ Pipeline DW executado com sucesso.")
    print("Arquivos gerados na pasta 'dw/' para consumo por BI, Analytics ou reporting executivo.")


if __name__ == "__main__":
    pipeline_dw()
