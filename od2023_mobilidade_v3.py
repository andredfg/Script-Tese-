# -*- coding: utf-8 -*-
"""
===============================================================================
OD 2023 - INDICADORES DE MOBILIDADE E IMOBILIDADE (VERSÃO CORRIGIDA)
===============================================================================

CORREÇÃO IMPORTANTE:
  - IM e IM_móvel usam Fe_via (fator de expansão da VIAGEM) no numerador
  - IIM e TM usam fe_pess (fator de expansão da PESSOA)
  
Isso resulta em:
  - IM = 1,68 (conforme relatório oficial)
  - IIM = 36,53% (conforme relatório oficial)

INDICADORES NÚCLEO (metodologia corrigida):
  - IIM: Índice de Imobilidade = pop_imovel(fe_pess) / pop_total(fe_pess)
  - TM:  Taxa de Mobilidade = 1 - IIM
  - IM:  Índice de Mobilidade = viagens(Fe_via) / pop_total(fe_pess)
  - IM_movel: Intensidade dos móveis = viagens(Fe_via) / pop_movel(fe_pess)

Uso:
  python od2023_mobilidade_v3.py

Requisitos:
  pip install pandas openpyxl

Autor: André (Doutorado)
Data: Janeiro/2025
===============================================================================
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime

# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

CAMINHO_CSV = r"C:\Users\andre\Documents\Andre\Doutorado\Desenvolvimento\Capitulos\Capitulo3\Bases_carto\Metro\OD_23\Site_190225_PesquisaOD2023\Site_190225\Banco2023_divulgacao_190225.csv"

PASTA_SAIDA = r"C:\Users\andre\Documents\Andre\Doutorado\Desenvolvimento\Capitulos\Capitulo3\Bases_carto\Metro\OD_23\saidas_mobilidade_v3"

SALARIO_MINIMO_2023 = 1302.00
AMOSTRA_MINIMA = 30

# =============================================================================
# COLUNAS DO CSV
# =============================================================================

COL_ID_PESSOA = "id_pess"
COL_FE_PESSOA = "fe_pess"        # Fator de expansão da PESSOA
COL_FE_VIAGEM = "Fe_via"         # Fator de expansão da VIAGEM
COL_N_VIAG = "n_viag"
COL_TOT_VIAG = "tot_viag"
COL_ZONA_RESID = "zona"
COL_RENDA_FAM = "renda_fa"
COL_NO_MORAF = "no_moraf"
COL_RACA = "raça"
COL_SEXO = "sexo"
COL_IDADE = "idade"
COL_ATIVIDADE = "cd_ativi"
COL_COND_RENDA = "co_ren_i"
COL_MODO = "modoprin"
COL_MOTIVO = "motivo"

# =============================================================================
# DICIONÁRIOS
# =============================================================================

DICT_SEXO = {1: "Masculino", 2: "Feminino"}

DICT_RACA = {
    1: "Branca", 2: "Preta", 3: "Amarela", 
    4: "Parda", 5: "Indígena", 6: "Sem declaração"
}

DICT_ATIVIDADE = {
    1: "Tem trabalho regular", 2: "Faz bico", 3: "Em Licença Médica",
    4: "Aposentado/Pensionista", 5: "Sem Trabalho", 6: "Nunca Trabalhou",
    7: "Dona de Casa", 8: "Estudante"
}

DICT_COND_RENDA = {1: "Tem Renda", 2: "Não Tem Renda"}

DICT_MODO = {
    1: "Metrô", 2: "Trem", 3: "Monotrilho",
    4: "Ônibus Município SP", 5: "Ônibus Outros Municípios", 6: "Ônibus Metropolitano",
    7: "Ônibus Fretado", 8: "Escolar",
    9: "Dirigindo Automóvel", 10: "Passageiro de Automóvel",
    11: "Táxi Convencional", 12: "Táxi App",
    13: "Dirigindo Moto", 14: "Passageiro de Moto",
    15: "Bicicleta", 16: "A Pé", 17: "Outros"
}

DICT_MOTIVO = {
    1: "Trabalho/Indústria", 2: "Trabalho/Comércio", 3: "Trabalho/Serviços",
    4: "Educação", 5: "Compras", 6: "Saúde", 7: "Lazer",
    8: "Residência", 9: "Procurar Emprego", 10: "Assuntos Pessoais", 11: "Refeição"
}

# =============================================================================
# FUNÇÕES DE CLASSIFICAÇÃO
# =============================================================================

def classificar_renda_per_capita(renda_fa, no_moraf, sm=SALARIO_MINIMO_2023):
    if pd.isna(renda_fa) or pd.isna(no_moraf) or no_moraf == 0:
        return "Não informado"
    renda_sm = (renda_fa / no_moraf) / sm
    if renda_sm <= 0.5:
        return "Até 0,5 SM"
    elif renda_sm <= 1.0:
        return "De 0,51 até 1 SM"
    elif renda_sm <= 2.0:
        return "De 1,01 até 2 SM"
    elif renda_sm <= 5.0:
        return "De 2,01 até 5 SM"
    else:
        return "Mais de 5 SM"


def classificar_faixa_etaria(idade):
    if pd.isna(idade):
        return "Não informado"
    idade = int(idade)
    if idade <= 18:
        return "Até 18 anos"
    elif idade <= 29:
        return "De 19 até 29 anos"
    elif idade <= 60:
        return "De 30 até 60 anos"
    else:
        return "Mais de 60 anos"


# =============================================================================
# CARREGAMENTO E PREPARAÇÃO DOS DADOS
# =============================================================================

def carregar_dados(caminho):
    """Carrega o CSV com todas as colunas necessárias."""
    print(f"\n[1/10] Carregando dados...")
    
    colunas = [
        COL_ID_PESSOA, COL_FE_PESSOA, COL_FE_VIAGEM,
        COL_N_VIAG, COL_TOT_VIAG, COL_ZONA_RESID,
        COL_RENDA_FAM, COL_NO_MORAF, COL_RACA, COL_SEXO, 
        COL_IDADE, COL_ATIVIDADE, COL_COND_RENDA,
        COL_MODO, COL_MOTIVO
    ]
    
    df = pd.read_csv(caminho, sep=";", encoding="utf-8-sig", 
                     usecols=colunas, low_memory=False)
    
    print(f"      Registros carregados: {len(df):,}")
    return df


def construir_bases(df):
    """
    Constrói duas bases:
    1. Base de PESSOAS (1 linha por pessoa) - para IIM, TM e denominadores
    2. Base de VIAGENS (1 linha por viagem) - para numerador do IM
    """
    print("\n[2/10] Construindo bases de pessoas e viagens...")
    
    # -------------------------------------------------------------------------
    # BASE DE PESSOAS
    # -------------------------------------------------------------------------
    pessoas = df.groupby(COL_ID_PESSOA).agg({
        COL_FE_PESSOA: 'first',
        COL_TOT_VIAG: 'first',
        COL_ZONA_RESID: 'first',
        COL_RENDA_FAM: 'first',
        COL_NO_MORAF: 'first',
        COL_RACA: 'first',
        COL_SEXO: 'first',
        COL_IDADE: 'first',
        COL_ATIVIDADE: 'first',
        COL_COND_RENDA: 'first'
    }).reset_index()
    
    pessoas[COL_TOT_VIAG] = pessoas[COL_TOT_VIAG].fillna(0).astype(int)
    pessoas['movel'] = (pessoas[COL_TOT_VIAG] > 0).astype(int)
    
    # Classificações
    pessoas['faixa_renda_pc'] = pessoas.apply(
        lambda row: classificar_renda_per_capita(row[COL_RENDA_FAM], row[COL_NO_MORAF]), 
        axis=1
    )
    pessoas['faixa_etaria'] = pessoas[COL_IDADE].apply(classificar_faixa_etaria)
    
    # Labels
    pessoas['sexo_label'] = pessoas[COL_SEXO].map(DICT_SEXO).fillna("Não informado")
    pessoas['raca_label'] = pessoas[COL_RACA].map(DICT_RACA).fillna("Não informado")
    pessoas['atividade_label'] = pessoas[COL_ATIVIDADE].map(DICT_ATIVIDADE).fillna("Não informado")
    pessoas['cond_renda_label'] = pessoas[COL_COND_RENDA].map(DICT_COND_RENDA).fillna("Não informado")
    
    pessoas[COL_ZONA_RESID] = pessoas[COL_ZONA_RESID].fillna(0).astype(int)
    
    # -------------------------------------------------------------------------
    # BASE DE VIAGENS (com características da pessoa para cruzamentos)
    # -------------------------------------------------------------------------
    viagens = df[df[COL_N_VIAG].notna()].copy()
    viagens[COL_FE_VIAGEM] = pd.to_numeric(viagens[COL_FE_VIAGEM], errors='coerce')
    
    # Adicionar classificações às viagens (para cruzamentos)
    viagens['faixa_renda_pc'] = viagens.apply(
        lambda row: classificar_renda_per_capita(row[COL_RENDA_FAM], row[COL_NO_MORAF]), 
        axis=1
    )
    viagens['faixa_etaria'] = viagens[COL_IDADE].apply(classificar_faixa_etaria)
    viagens['sexo_label'] = viagens[COL_SEXO].map(DICT_SEXO).fillna("Não informado")
    viagens['raca_label'] = viagens[COL_RACA].map(DICT_RACA).fillna("Não informado")
    viagens['atividade_label'] = viagens[COL_ATIVIDADE].map(DICT_ATIVIDADE).fillna("Não informado")
    viagens['cond_renda_label'] = viagens[COL_COND_RENDA].map(DICT_COND_RENDA).fillna("Não informado")
    viagens[COL_ZONA_RESID] = viagens[COL_ZONA_RESID].fillna(0).astype(int)
    
    # Labels de modo e motivo
    viagens['modo_label'] = viagens[COL_MODO].map(DICT_MODO).fillna("Não identificado")
    viagens['motivo_label'] = viagens[COL_MOTIVO].map(DICT_MOTIVO).fillna("Não identificado")
    
    # Estatísticas
    pop_total = pessoas[COL_FE_PESSOA].sum()
    viagens_total = viagens[COL_FE_VIAGEM].sum()
    
    print(f"      Pessoas únicas: {len(pessoas):,}")
    print(f"      População expandida (fe_pess): {pop_total:,.0f}")
    print(f"      Viagens expandidas (Fe_via): {viagens_total:,.0f}")
    print(f"      IM = {viagens_total/pop_total:.2f}")
    
    return pessoas, viagens


# =============================================================================
# FUNÇÕES DE CÁLCULO DE INDICADORES (CORRIGIDAS)
# =============================================================================

def calcular_indicadores(pessoas, viagens, filtro_pessoas=None, filtro_viagens=None):
    """
    Calcula IIM, TM, IM e IM_móvel usando a metodologia correta:
    - IIM, TM: baseados em fe_pess (pessoa)
    - IM, IM_móvel: numerador com Fe_via (viagem), denominador com fe_pess (pessoa)
    
    Parâmetros:
        pessoas: DataFrame de pessoas
        viagens: DataFrame de viagens
        filtro_pessoas: máscara booleana para filtrar pessoas
        filtro_viagens: máscara booleana para filtrar viagens
    """
    # Aplicar filtros se fornecidos
    p = pessoas[filtro_pessoas] if filtro_pessoas is not None else pessoas
    v = viagens[filtro_viagens] if filtro_viagens is not None else viagens
    
    # Totais de PESSOAS (fe_pess)
    pop_total = p[COL_FE_PESSOA].sum()
    pop_imovel = p[p['movel'] == 0][COL_FE_PESSOA].sum()
    pop_movel = p[p['movel'] == 1][COL_FE_PESSOA].sum()
    
    # Total de VIAGENS (Fe_via)
    viagens_total = v[COL_FE_VIAGEM].sum()
    
    # Indicadores
    IIM = (pop_imovel / pop_total * 100) if pop_total > 0 else 0
    TM = (pop_movel / pop_total * 100) if pop_total > 0 else 0
    IM = (viagens_total / pop_total) if pop_total > 0 else 0
    IM_movel = (viagens_total / pop_movel) if pop_movel > 0 else 0
    
    return {
        'amostra_n_pessoas': len(p),
        'amostra_n_viagens': len(v),
        'pop_expandida': round(pop_total, 0),
        'pop_imovel': round(pop_imovel, 0),
        'pop_movel': round(pop_movel, 0),
        'viagens_expandidas': round(viagens_total, 0),
        'IIM_pct': round(IIM, 2),
        'TM_pct': round(TM, 2),
        'IM': round(IM, 2),
        'IM_movel': round(IM_movel, 2)
    }


def gerar_tabela_cruzamento(pessoas, viagens, coluna_grupo, nome_recorte, ordem=None):
    """
    Gera tabela de cruzamento para uma variável categórica.
    """
    resultados = []
    
    for categoria in pessoas[coluna_grupo].unique():
        if pd.isna(categoria):
            continue
        
        filtro_p = pessoas[coluna_grupo] == categoria
        filtro_v = viagens[coluna_grupo] == categoria
        
        ind = calcular_indicadores(pessoas, viagens, filtro_p, filtro_v)
        ind['categoria'] = categoria
        resultados.append(ind)
    
    df = pd.DataFrame(resultados)
    df['recorte'] = nome_recorte
    
    # Reordenar colunas
    cols = ['recorte', 'categoria', 'amostra_n_pessoas', 'amostra_n_viagens',
            'pop_expandida', 'viagens_expandidas', 'IIM_pct', 'TM_pct', 'IM', 'IM_movel']
    df = df[cols]
    
    # Ordenar
    if ordem:
        df['ordem'] = df['categoria'].apply(lambda x: ordem.index(x) if x in ordem else 999)
        df = df.sort_values('ordem').drop(columns=['ordem'])
    
    return df


def gerar_tabela_por_zona(pessoas, viagens):
    """Gera indicadores por zona de residência."""
    resultados = []
    
    for zona in pessoas[COL_ZONA_RESID].unique():
        filtro_p = pessoas[COL_ZONA_RESID] == zona
        filtro_v = viagens[COL_ZONA_RESID] == zona
        
        ind = calcular_indicadores(pessoas, viagens, filtro_p, filtro_v)
        ind['zona'] = zona
        resultados.append(ind)
    
    df = pd.DataFrame(resultados)
    df['flag_amostra'] = df['amostra_n_pessoas'].apply(
        lambda x: '⚠️ n<30' if x < AMOSTRA_MINIMA else ''
    )
    df = df.sort_values('zona')
    
    return df


# =============================================================================
# GERAÇÃO DE TABELAS
# =============================================================================

def tabela1_distribuicao_viagens(pessoas):
    """Tabela 1: Distribuição do número de viagens por pessoa"""
    print("\n[4/10] Gerando Tabela 1 - Distribuição de viagens...")
    
    def categorizar(n):
        if n == 0: return "0 viagens"
        elif n == 1: return "1 viagem"
        elif n == 2: return "2 viagens"
        elif n == 3: return "3 viagens"
        else: return "4+ viagens"
    
    pessoas['cat_viagens'] = pessoas[COL_TOT_VIAG].apply(categorizar)
    ordem = ["0 viagens", "1 viagem", "2 viagens", "3 viagens", "4+ viagens"]
    
    tab = pessoas.groupby('cat_viagens').agg(
        amostra_n=(COL_ID_PESSOA, 'count'),
        pop_expandida=(COL_FE_PESSOA, 'sum')
    ).reindex(ordem).reset_index()
    
    tab['pop_expandida'] = tab['pop_expandida'].round(0).astype(int)
    tab['pct_amostra'] = (tab['amostra_n'] / tab['amostra_n'].sum() * 100).round(2)
    tab['pct_expandido'] = (tab['pop_expandida'] / tab['pop_expandida'].sum() * 100).round(2)
    
    total = pd.DataFrame([{
        'cat_viagens': 'TOTAL',
        'amostra_n': tab['amostra_n'].sum(),
        'pop_expandida': tab['pop_expandida'].sum(),
        'pct_amostra': 100.0,
        'pct_expandido': 100.0
    }])
    tab = pd.concat([tab, total], ignore_index=True)
    
    return tab


def tabela2_sintese_RMSP(pessoas, viagens):
    """Tabela 2: Síntese RMSP"""
    print("      Gerando Tabela 2 - Síntese RMSP...")
    
    ind = calcular_indicadores(pessoas, viagens)
    
    tab = pd.DataFrame([
        {'indicador': 'IIM - Índice de Imobilidade', 'valor': ind['IIM_pct'], 
         'unidade': '%', 'definicao': 'Pessoas com 0 viagens / População total'},
        {'indicador': 'TM - Taxa de Mobilidade', 'valor': ind['TM_pct'], 
         'unidade': '%', 'definicao': 'Pessoas com ≥1 viagem / População total'},
        {'indicador': 'IM - Índice de Mobilidade', 'valor': ind['IM'], 
         'unidade': 'viagens/pessoa', 'definicao': 'Viagens (Fe_via) / População (fe_pess)'},
        {'indicador': 'IM_móvel - Intensidade dos móveis', 'valor': ind['IM_movel'], 
         'unidade': 'viagens/pessoa', 'definicao': 'Viagens (Fe_via) / Pop. móvel (fe_pess)'},
        {'indicador': '---', 'valor': '---', 'unidade': '---', 'definicao': '---'},
        {'indicador': 'População expandida', 'valor': f"{ind['pop_expandida']:,.0f}", 
         'unidade': 'pessoas', 'definicao': 'Soma de fe_pess (pessoas únicas)'},
        {'indicador': 'Viagens expandidas', 'valor': f"{ind['viagens_expandidas']:,.0f}", 
         'unidade': 'viagens', 'definicao': 'Soma de Fe_via'},
        {'indicador': 'Amostra (pessoas)', 'valor': f"{ind['amostra_n_pessoas']:,}", 
         'unidade': 'pessoas', 'definicao': ''},
        {'indicador': 'Amostra (viagens)', 'valor': f"{ind['amostra_n_viagens']:,}", 
         'unidade': 'viagens', 'definicao': ''},
    ])
    
    return tab, ind


def participacao_modal(viagens):
    """Participação modal (viagem-based com Fe_via)"""
    print("\n[8/10] Gerando participação modal...")
    
    tab = viagens.groupby('modo_label').agg(
        amostra_n=(COL_MODO, 'count'),
        viagens_expandidas=(COL_FE_VIAGEM, 'sum')
    ).reset_index()
    
    tab['pct'] = (tab['viagens_expandidas'] / tab['viagens_expandidas'].sum() * 100).round(2)
    tab = tab.sort_values('pct', ascending=False)
    
    return tab


def mix_motivos(viagens):
    """Mix de motivos (viagem-based com Fe_via)"""
    print("      Gerando mix de motivos...")
    
    tab = viagens.groupby('motivo_label').agg(
        amostra_n=(COL_MOTIVO, 'count'),
        viagens_expandidas=(COL_FE_VIAGEM, 'sum')
    ).reset_index()
    
    tab['pct'] = (tab['viagens_expandidas'] / tab['viagens_expandidas'].sum() * 100).round(2)
    tab = tab.sort_values('pct', ascending=False)
    
    return tab


# =============================================================================
# MAIN
# =============================================================================

def main():
    inicio = datetime.now()
    print("=" * 70)
    print("OD 2023 - INDICADORES DE MOBILIDADE (VERSÃO CORRIGIDA)")
    print("=" * 70)
    print(f"Início: {inicio.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Salário Mínimo 2023: R$ {SALARIO_MINIMO_2023:,.2f}")
    print("\nMETODOLOGIA:")
    print("  - IIM, TM: pessoa-based (fe_pess)")
    print("  - IM, IM_móvel: viagens(Fe_via) / população(fe_pess)")
    
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    print(f"\nPasta de saída: {PASTA_SAIDA}")
    
    # Carregar e preparar dados
    df = carregar_dados(CAMINHO_CSV)
    pessoas, viagens = construir_bases(df)
    
    # Ordens
    ordem_renda = ["Até 0,5 SM", "De 0,51 até 1 SM", "De 1,01 até 2 SM", 
                   "De 2,01 até 5 SM", "Mais de 5 SM", "Não informado"]
    ordem_raca = ["Branca", "Preta", "Amarela", "Parda", "Indígena", "Sem declaração", "Não informado"]
    ordem_sexo = ["Masculino", "Feminino", "Não informado"]
    ordem_idade = ["Até 18 anos", "De 19 até 29 anos", "De 30 até 60 anos", "Mais de 60 anos", "Não informado"]
    ordem_atividade = ["Tem trabalho regular", "Faz bico", "Em Licença Médica", 
                       "Aposentado/Pensionista", "Sem Trabalho", "Nunca Trabalhou", 
                       "Dona de Casa", "Estudante", "Não informado"]
    ordem_cond_renda = ["Tem Renda", "Não Tem Renda", "Não informado"]
    
    # Gerar tabelas
    print("\n[3/10] Gerando tabelas...")
    
    tab1 = tabela1_distribuicao_viagens(pessoas)
    tab2, indicadores = tabela2_sintese_RMSP(pessoas, viagens)
    
    print("\n[5/10] Gerando indicadores por zona...")
    tab_zona = gerar_tabela_por_zona(pessoas, viagens)
    
    print("\n[6/10] Gerando cruzamentos - IIM...")
    tab_IIM_renda = gerar_tabela_cruzamento(pessoas, viagens, 'faixa_renda_pc', 'Faixa Renda PC', ordem_renda)
    tab_IIM_raca = gerar_tabela_cruzamento(pessoas, viagens, 'raca_label', 'Raça/Cor', ordem_raca)
    tab_IIM_sexo = gerar_tabela_cruzamento(pessoas, viagens, 'sexo_label', 'Sexo', ordem_sexo)
    tab_IIM_idade = gerar_tabela_cruzamento(pessoas, viagens, 'faixa_etaria', 'Faixa Etária', ordem_idade)
    tab_IIM_atividade = gerar_tabela_cruzamento(pessoas, viagens, 'atividade_label', 'Cond. Atividade', ordem_atividade)
    tab_IIM_cond_renda = gerar_tabela_cruzamento(pessoas, viagens, 'cond_renda_label', 'Cond. Renda Ind.', ordem_cond_renda)
    
    # Consolidar cruzamentos
    tab5_IIM = pd.concat([tab_IIM_renda, tab_IIM_raca, tab_IIM_sexo, 
                          tab_IIM_idade, tab_IIM_atividade, tab_IIM_cond_renda], ignore_index=True)
    
    print("\n[7/10] Gerando cruzamentos - IM...")
    tab6_IM = pd.concat([
        gerar_tabela_cruzamento(pessoas, viagens, 'faixa_renda_pc', 'Faixa Renda PC', ordem_renda),
        gerar_tabela_cruzamento(pessoas, viagens, 'raca_label', 'Raça/Cor', ordem_raca),
        gerar_tabela_cruzamento(pessoas, viagens, 'sexo_label', 'Sexo', ordem_sexo)
    ], ignore_index=True)
    
    modal = participacao_modal(viagens)
    motivos = mix_motivos(viagens)
    
    # Salvar
    print("\n[9/10] Salvando arquivos...")
    
    tab1.to_csv(os.path.join(PASTA_SAIDA, "tab1_distribuicao_viagens_pessoa.csv"), 
                index=False, encoding="utf-8-sig")
    tab2.to_csv(os.path.join(PASTA_SAIDA, "tab2_sintese_indicadores_RMSP.csv"), 
                index=False, encoding="utf-8-sig")
    
    # Tabelas por zona separadas
    tab_zona[['zona', 'amostra_n_pessoas', 'pop_expandida', 'IIM_pct', 'flag_amostra']].to_csv(
        os.path.join(PASTA_SAIDA, "tab3_IIM_por_zona.csv"), index=False, encoding="utf-8-sig")
    tab_zona[['zona', 'amostra_n_pessoas', 'pop_expandida', 'viagens_expandidas', 'IM', 'IM_movel', 'flag_amostra']].to_csv(
        os.path.join(PASTA_SAIDA, "tab4_IM_por_zona.csv"), index=False, encoding="utf-8-sig")
    
    tab5_IIM.to_csv(os.path.join(PASTA_SAIDA, "tab5_IIM_recortes_sociais.csv"), 
                    index=False, encoding="utf-8-sig")
    tab6_IM.to_csv(os.path.join(PASTA_SAIDA, "tab6_IM_recortes_sociais.csv"), 
                   index=False, encoding="utf-8-sig")
    
    modal.to_csv(os.path.join(PASTA_SAIDA, "participacao_modal_RMSP.csv"), 
                 index=False, encoding="utf-8-sig")
    motivos.to_csv(os.path.join(PASTA_SAIDA, "mix_motivos_RMSP.csv"), 
                   index=False, encoding="utf-8-sig")
    
    # Mapas
    tab_zona[['zona', 'amostra_n_pessoas', 'pop_expandida', 'IIM_pct', 'flag_amostra']].to_csv(
        os.path.join(PASTA_SAIDA, "mapa_IIM_por_zona.csv"), index=False, encoding="utf-8-sig")
    tab_zona[['zona', 'amostra_n_pessoas', 'pop_expandida', 'IM', 'IM_movel', 'flag_amostra']].to_csv(
        os.path.join(PASTA_SAIDA, "mapa_IM_por_zona.csv"), index=False, encoding="utf-8-sig")
    
    # Excel
    print("\n[10/10] Gerando Excel consolidado...")
    xlsx_path = os.path.join(PASTA_SAIDA, "indicadores_mobilidade_OD2023.xlsx")
    
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        tab1.to_excel(writer, sheet_name="Tab1_Dist_Viagens", index=False)
        tab2.to_excel(writer, sheet_name="Tab2_Sintese_RMSP", index=False)
        tab_zona.to_excel(writer, sheet_name="Tab3_4_Por_Zona", index=False)
        tab5_IIM.to_excel(writer, sheet_name="Tab5_IIM_Recortes", index=False)
        tab6_IM.to_excel(writer, sheet_name="Tab6_IM_Recortes", index=False)
        modal.to_excel(writer, sheet_name="Participacao_Modal", index=False)
        motivos.to_excel(writer, sheet_name="Mix_Motivos", index=False)
    
    # Resumo
    fim = datetime.now()
    duracao = fim - inicio
    
    resumo = f"""
================================================================================
INDICADORES DE MOBILIDADE OD 2023 - VERSÃO CORRIGIDA
================================================================================
Data/Hora: {fim.strftime('%Y-%m-%d %H:%M:%S')}
Duração: {duracao.total_seconds():.1f} segundos

METODOLOGIA CORRIGIDA:
  - IIM e TM: pessoa-based (peso: fe_pess)
  - IM e IM_móvel: viagens(Fe_via) / população(fe_pess)

INDICADORES NÚCLEO (RMSP):
  IIM (Índice de Imobilidade):     {indicadores['IIM_pct']:.2f}%
  TM (Taxa de Mobilidade):         {indicadores['TM_pct']:.2f}%
  IM (Índice de Mobilidade):       {indicadores['IM']:.2f} viagens/pessoa
  IM_móvel (Intensidade móveis):   {indicadores['IM_movel']:.2f} viagens/pessoa

TOTAIS:
  População expandida (fe_pess):   {indicadores['pop_expandida']:,.0f}
  Viagens expandidas (Fe_via):     {indicadores['viagens_expandidas']:,.0f}

VALIDAÇÃO COM RELATÓRIO OFICIAL:
  IM calculado:  {indicadores['IM']:.2f}
  IM relatório:  1,68
  Status:        {'✅ CONFERE' if abs(indicadores['IM'] - 1.68) < 0.01 else '⚠️ VERIFICAR'}

ARQUIVOS GERADOS EM: {PASTA_SAIDA}

================================================================================
"""
    
    print(resumo)
    
    with open(os.path.join(PASTA_SAIDA, "resumo_execucao.txt"), "w", encoding="utf-8") as f:
        f.write(resumo)
    
    print("=" * 70)
    print("✓ CONCLUÍDO COM SUCESSO!")
    print("=" * 70)


if __name__ == "__main__":
    main()
