# -*- coding: utf-8 -*-
"""
Rubbersheet global (TPS) das Zonas OD 2023 usando embedding MDS (tempo-espacial).

Entrada:
- Zonas (GPKG/SHP/GeoJSON) com polígonos
- embedding_mds_zonas.csv (do seu processamento), com colunas:
    zona, geo_x, geo_y, mds_x, mds_y
  (se geo_x/geo_y não existir, usa centroides dos polígonos)

Saída:
- GPKG/GeoJSON com zonas deformadas no espaço relativo (tempo-espacial).

Requisitos:
  pip install geopandas shapely scipy pandas numpy

Exemplo (PowerShell):
  & C:/Users/andre/AppData/Local/Programs/Python/Python313/python.exe `
    C:/Users/andre/Downloads/rubbersheet_zonas_global_mds.py `
    --zones "C:\...\Zonas_2023_corrigidas.gpkg" `
    --embedding "C:\...\saidas_espaco_relativo\embedding_mds_zonas.csv" `
    --out "C:\...\saidas_espaco_relativo\zonas_warped_global_mds.gpkg" `
    --smooth 0.01 --anchors 24 --exaggerate 1.5
"""

import argparse
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import transform as shp_transform
from scipy.interpolate import Rbf


def make_anchor_gcps(bounds, n_anchors=24):
    minx, miny, maxx, maxy = bounds
    pts = [(minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)]
    if n_anchors > 4:
        k = max(1, (n_anchors - 4) // 4)
        xs = np.linspace(minx, maxx, k + 2)[1:-1]
        ys = np.linspace(miny, maxy, k + 2)[1:-1]
        pts += [(x, miny) for x in xs]
        pts += [(x, maxy) for x in xs]
        pts += [(minx, y) for y in ys]
        pts += [(maxx, y) for y in ys]
    pts = np.array(pts, dtype=float)
    return pts, pts.copy()


def clean_gcps(src_xy: np.ndarray, tgt_xy: np.ndarray, round_decimals: int = 3):
    m = np.isfinite(src_xy).all(axis=1) & np.isfinite(tgt_xy).all(axis=1)
    src_xy = src_xy[m]
    tgt_xy = tgt_xy[m]
    if src_xy.shape[0] == 0:
        return src_xy, tgt_xy

    dfc = pd.DataFrame({"sx": src_xy[:, 0], "sy": src_xy[:, 1], "tx": tgt_xy[:, 0], "ty": tgt_xy[:, 1]})
    dfc["sx"] = dfc["sx"].round(round_decimals)
    dfc["sy"] = dfc["sy"].round(round_decimals)
    dfc = dfc.groupby(["sx", "sy"], as_index=False).agg({"tx": "mean", "ty": "mean"})
    src2 = dfc[["sx", "sy"]].to_numpy(dtype=float)
    tgt2 = dfc[["tx", "ty"]].to_numpy(dtype=float)
    return src2, tgt2


def procrustes_similarity(Y: np.ndarray, X: np.ndarray):
    """
    Ajusta transform. de similaridade (escala+rotação+translação) que mapeia Y -> X.
    Retorna (s, R, t) tal que: Y_hat = s * Y @ R + t
    """
    y_mean = Y.mean(axis=0)
    x_mean = X.mean(axis=0)
    Yc = Y - y_mean
    Xc = X - x_mean

    # SVD para rotação
    A = Yc.T @ Xc
    U, S, Vt = np.linalg.svd(A)
    R = U @ Vt

    # evita reflexão (det<0)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt

    # escala
    denom = (Yc ** 2).sum()
    s = (S.sum() / denom) if denom > 0 else 1.0

    t = x_mean - s * (y_mean @ R)
    return float(s), R, t


def fit_tps(src_xy: np.ndarray, tgt_xy: np.ndarray, smooth: float):
    x, y = src_xy[:, 0], src_xy[:, 1]
    tx, ty = tgt_xy[:, 0], tgt_xy[:, 1]
    rbf_x = Rbf(x, y, tx, function="thin_plate", smooth=smooth)
    rbf_y = Rbf(x, y, ty, function="thin_plate", smooth=smooth)
    return rbf_x, rbf_y


def warp_geometry(geom, rbf_x, rbf_y):
    if geom is None or geom.is_empty:
        return geom

    def _f(x, y, z=None):
        xw = rbf_x(x, y)
        yw = rbf_y(x, y)
        if z is None:
            return (xw, yw)
        return (xw, yw, z)

    return shp_transform(_f, geom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zones", required=True, help="Zonas (GPKG/SHP/GeoJSON).")
    ap.add_argument("--layer", default=None, help="(GPKG) camada, se necessário.")
    ap.add_argument("--embedding", required=True, help="embedding_mds_zonas.csv")
    ap.add_argument("--out", required=True, help="Saída (gpkg/geojson/shp).")

    ap.add_argument("--smooth", type=float, default=0.01, help="Suavização TPS.")
    ap.add_argument("--anchors", type=int, default=24, help="Âncoras no envelope.")
    ap.add_argument("--min-gcps", type=int, default=50, help="Mínimo de zonas p/ controle (global).")
    ap.add_argument("--exaggerate", type=float, default=1.0,
                    help="Exagera deslocamento (1.0=normal; 1.5/2.0 destaca).")
    args = ap.parse_args()

    zones = gpd.read_file(args.zones, layer=args.layer) if args.layer else gpd.read_file(args.zones)
    if zones.crs is None:
        raise SystemExit("ERRO: zonas sem CRS definido.")

    emb = pd.read_csv(args.embedding, encoding="utf-8-sig")

    # valida colunas básicas
    for c in ["zona", "mds_x", "mds_y"]:
        if c not in emb.columns:
            raise SystemExit(f"ERRO: embedding sem coluna '{c}'. Esperado: zona, mds_x, mds_y (e idealmente geo_x, geo_y).")

    emb["zona"] = pd.to_numeric(emb["zona"], errors="coerce").astype("Int64")
    emb = emb.dropna(subset=["zona", "mds_x", "mds_y"]).copy()
    emb["zona"] = emb["zona"].astype(int)

    # source (geo): usa geo_x/geo_y se existirem; senão usa centroides dos polígonos
    if "geo_x" in emb.columns and "geo_y" in emb.columns:
        emb["geo_x"] = pd.to_numeric(emb["geo_x"], errors="coerce")
        emb["geo_y"] = pd.to_numeric(emb["geo_y"], errors="coerce")
        emb = emb.dropna(subset=["geo_x", "geo_y"]).copy()
        src = emb[["geo_x", "geo_y"]].to_numpy(dtype=float)
    else:
        # centroides por zona no layer de polígonos
        # precisa existir um campo de identificação da zona; tenta "zona" primeiro, senão "ZONA"
        zone_id_col = None
        for cand in ["zona", "ZONA", "Zona", "cd_zona", "CD_ZONA"]:
            if cand in zones.columns:
                zone_id_col = cand
                break
        if zone_id_col is None:
            raise SystemExit("ERRO: não achei coluna de ID da zona na camada de polígonos (ex.: 'zona').")

        z = zones[[zone_id_col, "geometry"]].copy()
        z[zone_id_col] = pd.to_numeric(z[zone_id_col], errors="coerce")
        z = z.dropna(subset=[zone_id_col]).copy()
        z[zone_id_col] = z[zone_id_col].astype(int)
        z["cent"] = z.geometry.representative_point()  # melhor que centroid em polígonos estranhos
        z["geo_x"] = z["cent"].x
        z["geo_y"] = z["cent"].y
        emb = emb.merge(z[[zone_id_col, "geo_x", "geo_y"]].rename(columns={zone_id_col: "zona"}), on="zona", how="inner")
        src = emb[["geo_x", "geo_y"]].to_numpy(dtype=float)

    if emb.shape[0] < args.min_gcps:
        raise SystemExit(f"ERRO: poucas zonas no embedding para controle ({emb.shape[0]}).")

    # target (tempo-espacial): mds -> geo CRS via Procrustes
    Y = emb[["mds_x", "mds_y"]].to_numpy(dtype=float)
    X = src

    s, R, t = procrustes_similarity(Y, X)
    tgt_base = (s * (Y @ R)) + t  # já em unidades do CRS (metros)

    # exagero opcional (destaca compressões/dilatações)
    ex = float(args.exaggerate)
    tgt = X + ex * (tgt_base - X)

    # âncoras
    a_src, a_tgt = make_anchor_gcps(zones.total_bounds, n_anchors=args.anchors)

    src_all = np.vstack([X, a_src])
    tgt_all = np.vstack([tgt, a_tgt])

    n_before = src_all.shape[0]
    src_all, tgt_all = clean_gcps(src_all, tgt_all, round_decimals=3)
    print(f"[INFO] GCPs global: {n_before} -> {src_all.shape[0]} após limpeza | smooth={args.smooth} anchors={args.anchors} exaggerate={ex}")

    # TPS
    rbf_x, rbf_y = fit_tps(src_all, tgt_all, smooth=args.smooth)

    zones_w = zones.copy()
    zones_w["geometry"] = zones_w["geometry"].apply(lambda g: warp_geometry(g, rbf_x, rbf_y))

    out_ext = os.path.splitext(args.out)[1].lower()
    if out_ext == ".gpkg":
        zones_w.to_file(args.out, layer="zonas_warped_global", driver="GPKG")
    elif out_ext in (".geojson", ".json"):
        zones_w.to_file(args.out, driver="GeoJSON")
    else:
        zones_w.to_file(args.out)

    print("[OK] Salvo:", args.out)
    print(f"     Procrustes: scale={s:.6f} | exaggerate={ex}")


if __name__ == "__main__":
    main()
