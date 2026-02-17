# od2023_espaco_relativo_v2.py
# -*- coding: utf-8 -*-

import argparse
import os
import sys
import json
import math
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------
# Utilidades
# ----------------------------
def safe_mkdir(path: str) -> None:
    # Windows: evita segmentos que terminem com ponto (ex.: "...\saidas")
    parts = os.path.normpath(path).split(os.sep)
    for p in parts:
        if p.endswith(".") and len(p) > 1:
            raise ValueError(
                f"Caminho inválido no Windows (segmento termina com '.'): '{p}'. "
                f"Evite '...' e use o caminho completo."
            )
    os.makedirs(path, exist_ok=True)


def weighted_quantile(values: np.ndarray,
                      quantiles: np.ndarray,
                      sample_weight: np.ndarray) -> np.ndarray:
    """Quantis ponderados (inclui mediana ponderada).
    values, sample_weight: arrays 1D
    quantiles: array 1D em [0,1]
    """
    mask = np.isfinite(values) & np.isfinite(sample_weight) & (sample_weight > 0)
    v = values[mask]
    w = sample_weight[mask]
    if v.size == 0:
        return np.array([np.nan] * len(quantiles))

    sorter = np.argsort(v)
    v = v[sorter]
    w = w[sorter]
    cum_w = np.cumsum(w)
    if cum_w[-1] == 0:
        return np.array([np.nan] * len(quantiles))

    qs = quantiles * cum_w[-1]
    return np.interp(qs, cum_w, v)


def euclid_m(x1, y1, x2, y2) -> float:
    return float(math.hypot(x2 - x1, y2 - y1))


def row_polyline_distance(row: pd.Series,
                          coords: List[Tuple[str, str]]) -> float:
    """Soma distâncias euclidianas por etapas:
    coords = [(x_o,y_o), (x_t1,y_t1), ..., (x_d,y_d)]
    Ignora etapas com coordenadas 0/NaN.
    """
    pts = []
    for cx, cy in coords:
        x = row.get(cx, np.nan)
        y = row.get(cy, np.nan)
        if pd.isna(x) or pd.isna(y):
            continue
        # muitos campos de transferência vêm como 0 quando não existem
        if float(x) == 0.0 and float(y) == 0.0:
            continue
        pts.append((float(x), float(y)))

    if len(pts) < 2:
        return np.nan

    d = 0.0
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        d += euclid_m(x1, y1, x2, y2)
    return d


def write_geojson(path: str, features: List[Dict]) -> None:
    fc = {"type": "FeatureCollection", "features": features}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fc, f, ensure_ascii=False)


# ----------------------------
# Núcleo
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="OD2023 — espaço relativo: tempo×distância e deformação radial por tempo.")
    ap.add_argument("--csv", required=True, help="Caminho do CSV OD2023 (divulgação).")
    ap.add_argument("--outdir", required=True, help="Diretório de saída (use caminho completo, sem '...').")
    ap.add_argument("--sep", default=";", help="Separador do CSV (padrão ';').")
    ap.add_argument("--encoding", default="utf-8-sig", help="Encoding (padrão utf-8-sig).")

    # colunas principais (pelo seu diagnóstico)
    ap.add_argument("--weight-col", default="Fe_via", help="Peso de expansão de viagem (padrão Fe_via).")
    ap.add_argument("--time-col", default="duracao", help="Duração/tempo (min) da viagem (padrão duracao).")
    ap.add_argument("--orig-zone-col", default="zona_o", help="Zona de origem (padrão zona_o).")
    ap.add_argument("--dest-zone-col", default="zona_d", help="Zona de destino (padrão zona_d).")
    ap.add_argument("--mode-col", default="modoprin", help="Modo principal (padrão modoprin).")
    ap.add_argument("--motive-col", default="motivo", help="Motivo (padrão motivo).")

    # coordenadas
    ap.add_argument("--x-ox", default="co_o_x")
    ap.add_argument("--y-oy", default="co_o_y")
    ap.add_argument("--x-dx", default="co_d_x")
    ap.add_argument("--y-dy", default="co_d_y")

    ap.add_argument("--x-t1", default="co_t1_x")
    ap.add_argument("--y-t1", default="co_t1_y")
    ap.add_argument("--x-t2", default="co_t2_x")
    ap.add_argument("--y-t2", default="co_t2_y")
    ap.add_argument("--x-t3", default="co_t3_x")
    ap.add_argument("--y-t3", default="co_t3_y")

    ap.add_argument("--dist-field", default="distancia",
                    help="Campo de distância em linha reta (m), se existir (padrão 'distancia').")

    # filtros opcionais
    ap.add_argument("--filter-mode", type=float, default=None,
                    help="Filtrar um modo principal específico (ex.: 16).")
    ap.add_argument("--filter-motive", type=float, default=None,
                    help="Filtrar um motivo específico (ex.: 2).")

    # outputs/escala
    ap.add_argument("--top-origins", type=int, default=5,
                    help="Quantas origens com maior volume gerar deformação radial (padrão 5).")
    ap.add_argument("--top-dests", type=int, default=60,
                    help="Quantos destinos mais fortes por origem (padrão 60).")
    ap.add_argument("--min-od-weight", type=float, default=0.0,
                    help="Peso mínimo (Fe_via agregado) para manter um par OD (padrão 0).")

    args = ap.parse_args()
    safe_mkdir(args.outdir)

    needed = [
        args.weight_col, args.time_col, args.orig_zone_col, args.dest_zone_col,
        args.x_ox, args.y_oy, args.x_dx, args.y_dy,
        args.x_t1, args.y_t1, args.x_t2, args.y_t2, args.x_t3, args.y_t3,
        args.mode_col, args.motive_col
    ]
    # dist_field é opcional
    usecols = list(dict.fromkeys([c for c in needed if c]))  # uniq preservando ordem

    print("[INFO] Lendo CSV...")
    df = pd.read_csv(
        args.csv,
        sep=args.sep,
        encoding=args.encoding,
        usecols=lambda c: (c in usecols) or (c == args.dist_field),
        low_memory=False
    )

    # coerções numéricas
    for c in [args.weight_col, args.time_col,
              args.orig_zone_col, args.dest_zone_col,
              args.x_ox, args.y_oy, args.x_dx, args.y_dy,
              args.x_t1, args.y_t1, args.x_t2, args.y_t2, args.x_t3, args.y_t3,
              args.mode_col, args.motive_col]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if args.filter_mode is not None and args.mode_col in df.columns:
        df = df[df[args.mode_col] == args.filter_mode]

    if args.filter_motive is not None and args.motive_col in df.columns:
        df = df[df[args.motive_col] == args.filter_motive]

    df = df.dropna(subset=[args.weight_col, args.time_col, args.orig_zone_col, args.dest_zone_col,
                           args.x_ox, args.y_oy, args.x_dx, args.y_dy])

    # Distâncias
    print("[INFO] Calculando distâncias...")
    df["d_od_m"] = np.hypot(df[args.x_dx] - df[args.x_ox], df[args.y_dy] - df[args.y_oy])

    coords_steps = [
        (args.x_ox, args.y_oy),
        (args.x_t1, args.y_t1),
        (args.x_t2, args.y_t2),
        (args.x_t3, args.y_t3),
        (args.x_dx, args.y_dy),
    ]
    df["d_etapas_m"] = df.apply(lambda r: row_polyline_distance(r, coords_steps), axis=1)
    # quando não houver etapas válidas, cai para OD direta
    df["d_etapas_m"] = df["d_etapas_m"].fillna(df["d_od_m"])

    # Diagnóstico do campo 'distancia', se existir
    if args.dist_field in df.columns:
        df[args.dist_field] = pd.to_numeric(df[args.dist_field], errors="coerce")
        comp = df.dropna(subset=[args.dist_field, "d_od_m"]).copy()
        if len(comp) > 0:
            mape = np.median(np.abs(comp[args.dist_field] - comp["d_od_m"]) / np.maximum(comp["d_od_m"], 1.0)) * 100
            print(f"[DIAG] Campo '{args.dist_field}' vs d_od_m (mediana |erro relativo|): {mape:.2f}%")
            comp_out = os.path.join(args.outdir, "diag_distancia_vs_calc.csv")
            comp[[args.dist_field, "d_od_m", "d_etapas_m"]].head(20000).to_csv(comp_out, index=False, encoding="utf-8")
            print(f"[DIAG] Amostra salva em: {comp_out}")

    # ----------------------------
    # Agregação OD: tempo mediano ponderado + volume
    # ----------------------------
    print("[INFO] Agregando por par OD...")
    gcols = [args.orig_zone_col, args.dest_zone_col]
    agg_rows = []
    for (zo, zd), sub in df.groupby(gcols, sort=False):
        w = sub[args.weight_col].to_numpy(dtype=float)
        t = sub[args.time_col].to_numpy(dtype=float)
        d = sub["d_etapas_m"].to_numpy(dtype=float)
        d0 = sub["d_od_m"].to_numpy(dtype=float)

        t_med = weighted_quantile(t, np.array([0.5]), w)[0]
        t_p25 = weighted_quantile(t, np.array([0.25]), w)[0]
        t_p75 = weighted_quantile(t, np.array([0.75]), w)[0]
        vol = float(np.nansum(w))

        # distância média ponderada (mais estável que mediana aqui)
        d_mean = float(np.nansum(d * w) / np.nansum(w)) if np.nansum(w) > 0 else np.nan
        d0_mean = float(np.nansum(d0 * w) / np.nansum(w)) if np.nansum(w) > 0 else np.nan

        agg_rows.append((int(zo), int(zd), vol, t_med, t_p25, t_p75, d_mean, d0_mean))

    od = pd.DataFrame(agg_rows, columns=[
        "zona_o", "zona_d", "Fe_via_sum", "t_med", "t_p25", "t_p75", "d_etapas_m_mean", "d_od_m_mean"
    ])
    od = od[od["Fe_via_sum"] >= args.min_od_weight].copy()

    out_od = os.path.join(args.outdir, "od_pairs_tempo_dist.csv")
    od.to_csv(out_od, index=False, encoding="utf-8")
    print(f"[OK] Tabela OD salva em: {out_od}")

    # ----------------------------
    # Macro: tempo x distância (RMSP)
    # ----------------------------
    print("[INFO] Gerando gráficos macro (tempo×distância)...")
    # usa a própria base de viagens (não agregada) para mostrar nuvem
    sample = df.sample(min(len(df), 250000), random_state=7) if len(df) > 250000 else df

    # hexbin (mais legível que scatter)
    fig = plt.figure(figsize=(10, 8))
    plt.hexbin(sample["d_etapas_m"] / 1000.0, sample[args.time_col],
               gridsize=60, cmap="viridis", mincnt=5)
    plt.colorbar(label="densidade (contagens)")
    plt.xlabel("Distância euclidiana por etapas (km)")
    plt.ylabel("Tempo de viagem (min)")
    plt.title("OD2023 — Tempo × Distância (aprox. euclidiana por etapas)")
    plt.tight_layout()
    fig_path = os.path.join(args.outdir, "fig_tempo_vs_dist_hexbin.png")
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"[OK] {fig_path}")

    # ----------------------------
    # Velocidade de referência para converter tempo→metros (cartograma radial)
    # ----------------------------
    # v_ref = mediana ponderada de (d_etapas_m / tempo_min)
    df_speed = df[(df[args.time_col] > 0) & (df["d_etapas_m"] > 0)].copy()
    sp = (df_speed["d_etapas_m"] / df_speed[args.time_col]).to_numpy(dtype=float)  # m/min
    w = df_speed[args.weight_col].to_numpy(dtype=float)
    v_ref = weighted_quantile(sp, np.array([0.5]), w)[0]
    if not np.isfinite(v_ref) or v_ref <= 0:
        v_ref = 200.0  # fallback (~12 km/h)
    print(f"[INFO] v_ref (mediana ponderada) = {v_ref:.1f} m/min (~{v_ref*60/1000:.1f} km/h)")

    # ----------------------------
    # Centroides (a partir das coordenadas disponíveis no arquivo)
    # ----------------------------
    # A OD costuma repetir o mesmo par (zona -> coord) em cada viagem; mediana é robusta.
    z_o = df[[args.orig_zone_col, args.x_ox, args.y_oy]].dropna().copy()
    z_o.columns = ["zona", "x", "y"]
    z_d = df[[args.dest_zone_col, args.x_dx, args.y_dy]].dropna().copy()
    z_d.columns = ["zona", "x", "y"]
    zc = pd.concat([z_o, z_d], ignore_index=True)
    zc = zc.groupby("zona", as_index=False).agg(x=("x", "median"), y=("y", "median"))
    zc["zona"] = zc["zona"].astype(int)

    zc_map = {int(r["zona"]): (float(r["x"]), float(r["y"])) for _, r in zc.iterrows()}

    # ----------------------------
    # Deformação radial por origem (top origens por volume)
    # ----------------------------
    print("[INFO] Gerando deformação radial (tempo→espaço) para top origens...")
    out_vol = od.groupby("zona_o", as_index=False)["Fe_via_sum"].sum().sort_values("Fe_via_sum", ascending=False)
    top_origins = out_vol["zona_o"].head(args.top_origins).tolist()

    for zo in top_origins:
        if zo not in zc_map:
            continue
        ox, oy = zc_map[zo]

        sub = od[od["zona_o"] == zo].sort_values("Fe_via_sum", ascending=False).head(args.top_dests).copy()
        if sub.empty:
            continue

        # cria pontos deformados
        feats_points = []
        feats_lines_warp = []
        feats_lines_geo = []

        for _, r in sub.iterrows():
            zd = int(r["zona_d"])
            if zd not in zc_map:
                continue
            dx, dy = zc_map[zd]
            t_med = float(r["t_med"])
            d_geo = euclid_m(ox, oy, dx, dy)
            if d_geo <= 0 or not np.isfinite(t_med) or t_med <= 0:
                continue

            # raio no espaço-tempo (metros equivalentes)
            radius = t_med * v_ref  # m
            ux = (dx - ox) / d_geo
            uy = (dy - oy) / d_geo
            wx = ox + ux * radius
            wy = oy + uy * radius

            props = {
                "zona_o": zo,
                "zona_d": zd,
                "Fe_via_sum": float(r["Fe_via_sum"]),
                "t_med": t_med,
                "t_p25": float(r["t_p25"]),
                "t_p75": float(r["t_p75"]),
                "d_od_m_mean": float(r["d_od_m_mean"]),
                "d_etapas_m_mean": float(r["d_etapas_m_mean"]),
                "v_ref_m_min": float(v_ref),
                "veloc_eff_m_min": float(r["d_etapas_m_mean"] / t_med) if t_med > 0 else np.nan,
                "orig_x": ox, "orig_y": oy,
                "dest_x": dx, "dest_y": dy,
                "warp_x": wx, "warp_y": wy
            }

            # ponto deformado
            feats_points.append({
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "Point", "coordinates": [wx, wy]}
            })

            # linha geo (orig->dest real)
            feats_lines_geo.append({
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "LineString", "coordinates": [[ox, oy], [dx, dy]]}
            })

            # linha deformada (orig->dest deformado)
            feats_lines_warp.append({
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "LineString", "coordinates": [[ox, oy], [wx, wy]]}
            })

        # salvar geojson
        p_path = os.path.join(args.outdir, f"warp_points_origem_{zo}.geojson")
        lg_path = os.path.join(args.outdir, f"od_lines_geo_origem_{zo}.geojson")
        lw_path = os.path.join(args.outdir, f"od_lines_warp_origem_{zo}.geojson")

        write_geojson(p_path, feats_points)
        write_geojson(lg_path, feats_lines_geo)
        write_geojson(lw_path, feats_lines_warp)

        # figura rápida (matplotlib)
        fig = plt.figure(figsize=(10, 8))
        # pontos reais
        xs = [zc_map[int(r["zona_d"])][0] for _, r in sub.iterrows() if int(r["zona_d"]) in zc_map]
        ys = [zc_map[int(r["zona_d"])][1] for _, r in sub.iterrows() if int(r["zona_d"]) in zc_map]
        plt.scatter(xs, ys, s=18, alpha=0.5, label="destinos (geo)")

        # pontos deformados
        wxs = [f["geometry"]["coordinates"][0] for f in feats_points]
        wys = [f["geometry"]["coordinates"][1] for f in feats_points]
        plt.scatter(wxs, wys, s=22, alpha=0.7, label="destinos (tempo)")

        # origem
        plt.scatter([ox], [oy], s=80, marker="*", label=f"origem {zo}")

        plt.title(f"Deformação radial por tempo — origem {zo} (raio = t_med * v_ref)")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.legend()
        plt.tight_layout()
        fpath = os.path.join(args.outdir, f"fig_warp_origem_{zo}.png")
        plt.savefig(fpath, dpi=200)
        plt.close(fig)

        print(f"[OK] Origem {zo}: GeoJSON e figura salvos.")

    print("[FIM] Saídas em:", args.outdir)


if __name__ == "__main__":
    main()
