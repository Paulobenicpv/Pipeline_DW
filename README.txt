Pipeline DW de Exemplo (BRONZE → SILVER → DIM/FATO → KPI)

Arquivos principais:
- pipeline.py -> Código principal do pipeline
- landing/vendas_raw.csv -> Dados de vendas (camada BRONZE)
- landing/clientes_raw.csv -> Dados de clientes (camada BRONZE)
- dw/ -> Saída em formato Parquet (gerada após execução)

Como executar:
1) Instale as dependências:
   pip install pandas pyarrow

2) Execute o pipeline:
   python pipeline.py

Os arquivos Parquet serão gerados dentro da pasta dw/.
