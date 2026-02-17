"""
Script para filtrar registros do CNEFE (35_SP.csv) 
mantendo apenas os municípios presentes na tabela Tab_RMSP.xlsx
"""

import pandas as pd

# Caminhos dos arquivos
arquivo_cnefe = r"C:\Users\andre\Documents\Andre\Bases\IBGE\CNEFE\35_SP.csv"
arquivo_rmsp = r"C:\Users\andre\Documents\Andre\Doutorado\Desenvolvimento\Capitulos\Capitulo3\Dados\Tab_RMSP.xlsx"
arquivo_saida = r"C:\Users\andre\Documents\Andre\Bases\IBGE\CNEFE\35_SP_RMSP.csv"

print("Carregando tabela de municípios da RMSP...")
df_rmsp = pd.read_excel(arquivo_rmsp)
print(f"Municípios na RMSP: {len(df_rmsp)}")

# Obter lista de códigos IBGE dos municípios da RMSP
codigos_rmsp = df_rmsp['CD_IBGE'].astype(str).tolist()
print(f"Códigos IBGE encontrados: {codigos_rmsp[:5]}...")  # Mostra os primeiros 5

print("\nCarregando arquivo CNEFE (pode demorar devido ao tamanho)...")
# Tenta diferentes encodings comuns em arquivos do IBGE
encodings = ['utf-8', 'latin-1', 'cp1252']
separadores = [';', ',']

df_cnefe = None
for enc in encodings:
    for sep in separadores:
        try:
            df_cnefe = pd.read_csv(arquivo_cnefe, encoding=enc, sep=sep, dtype=str, low_memory=False)
            if len(df_cnefe.columns) > 1:  # Verifica se separou corretamente
                print(f"Arquivo carregado com encoding={enc}, separador='{sep}'")
                break
        except:
            continue
    if df_cnefe is not None and len(df_cnefe.columns) > 1:
        break

if df_cnefe is None:
    print("Erro ao carregar o arquivo CSV. Verifique o encoding e separador.")
    exit()

print(f"Total de registros no CNEFE: {len(df_cnefe):,}")
print(f"Colunas encontradas: {list(df_cnefe.columns)}")

# Verifica se a coluna COD_MUNICIPIO existe
if 'COD_MUNICIPIO' not in df_cnefe.columns:
    print("\nColuna 'COD_MUNICIPIO' não encontrada.")
    print("Colunas disponíveis:", list(df_cnefe.columns))
    # Tenta encontrar coluna similar
    colunas_similares = [col for col in df_cnefe.columns if 'MUNIC' in col.upper() or 'COD' in col.upper()]
    if colunas_similares:
        print(f"Colunas similares encontradas: {colunas_similares}")
    exit()

# Garante que o código do município está como string para comparação
df_cnefe['COD_MUNICIPIO'] = df_cnefe['COD_MUNICIPIO'].astype(str)

# Filtra os registros
print("\nFiltrando registros dos municípios da RMSP...")
df_filtrado = df_cnefe[df_cnefe['COD_MUNICIPIO'].isin(codigos_rmsp)]

print(f"Registros após filtro: {len(df_filtrado):,}")

# Mostra quantos registros por município
print("\nRegistros por município:")
contagem = df_filtrado['COD_MUNICIPIO'].value_counts()
print(contagem.head(10))

# Salva o arquivo filtrado
print(f"\nSalvando arquivo filtrado em: {arquivo_saida}")
df_filtrado.to_csv(arquivo_saida, index=False, encoding='utf-8', sep=';')

print("\nProcessamento concluído!")
print(f"Arquivo salvo: {arquivo_saida}")