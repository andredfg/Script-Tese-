# -*- coding: utf-8 -*-
"""
Rubbersheet (Thin Plate Spline) de polígonos a partir de links geo->warp,
parametrizado por zona-origem.

Padrões esperados (por origem):
  od_lines_geo_origem_{ORIGEM}.geojson
  od_lines_warp_origem_{ORIGEM}.geojson

Requisitos:
  pip install geopandas shapely scipy pyproj pandas

Exemplo (PowerShell):
  & C:/Users/andre/AppData/Local/Programs/Python/Python313/python.exe `
    C:/Users/andre/Downloads/rubbersheet_zonas_tps_cli.py `
    --zones "C:\...\Zonas_2023_corrigidas.gpkg" `
    --links-dir "C:\...\saidas_espaco_relativo" `
    --outdir "C:\...\saidas_espaco_relativo" `
    --origin 116 `
    --smooth 0.01 `
    --anchors 24
"""

import argparse
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import transform as shp_transform
from scipy.interpolate import Rbf


def extract_gcps_from_links(
    geo_links: gpd.GeoDataFrame,
    warp_links: gpd.GeoDataFrame,
    key_cols=("zona_o", "zona_d"),
):
    """
    Extrai pontos de controle:
      source = endpoint do link geo (destino geo)
      target = endpoint do link warp (destino deformado)

    Tenta merge por (zona_o, zona_d) se as colunas existirem em ambos.
    Caso contrário, alinha por índice (assumindo mesma ordem).
    """
    gl = geo_links.copy()
    wl = warp_links.copy()

    cols = list(key_cols)
    has_cols = all(c in gl.columns for c in cols) and all(c in wl.columns for c in cols)

    can_merge = False
    if has_cols:
        can_merge = gl[cols].notna().all(axis=1).any() and wl[cols].notna().all(axis=1).any()

    if can_merge:
        m = gl.merge(wl, on=cols, suffixes=("_geo", "_warp"))
        geo_geom = m["geometry_geo"]
        warp_geom = m["geometry_warp"]
    else:
        gl = gl.reset_index(drop=True)
        wl = wl.reset_index(drop=True)
        n = min(len(gl), len(wl))
        geo_geom = gl.loc[: n - 1, "geometry"]
        warp_geom = wl.loc[: n - 1, "geometry"]

    src_pts, tgt_pts = [], []
    for g, w in zip(geo_geom, warp_geom):
        if g is None or w is None:
            continue
        g_coords = list(g.coords)
        w_coords = list(w.coords)
        if len(g_coords) < 2 or len(w_coords) < 2:
            continue

        sx, sy = g_coords[-1]  # destino geo
        tx, ty = w_coords[-1]  # destino deformado

        if any(np.isnan([sx, sy, tx, ty])):
            continue

        src_pts.append((sx, sy))
        tgt_pts.append((tx, ty))

    return np.array(src_pts, dtype=float), np.array(tgt_pts, dtype=float)


def make_anchor_gcps(bounds, n_anchors=8):
    """Pontos-âncora (source == target) para estabilizar TPS."""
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
    """
    Remove NaN/Inf e deduplica por coordenada-fonte (sx, sy), agregando alvo por média.
    round_decimals=3 -> arredonda em milímetros (assumindo CRS em metros).
    """
    m = np.isfinite(src_xy).all(axis=1) & np.isfinite(tgt_xy).all(axis=1)
    src_xy = src_xy[m]
    tgt_xy = tgt_xy[m]

    if src_xy.shape[0] == 0:
        return src_xy, tgt_xy

    dfc = pd.DataFrame({
        "sx": src_xy[:, 0],
        "sy": src_xy[:, 1],
        "tx": tgt_xy[:, 0],
        "ty": tgt_xy[:, 1],
    })

    dfc["sx"] = dfc["sx"].round(round_decimals)
    dfc["sy"] = dfc["sy"].round(round_decimals)
    dfc = dfc.groupby(["sx", "sy"], as_index=False).agg({"tx": "mean", "ty": "mean"})

    src2 = dfc[["sx", "sy"]].to_numpy(dtype=float)
    tgt2 = dfc[["tx", "ty"]].to_numpy(dtype=float)
    return src2, tgt2


def fit_tps(src_xy: np.ndarray, tgt_xy: np.ndarray, smooth: float):
    """Ajusta TPS via Rbf(thin_plate) separadamente para x' e y'."""
    x, y = src_xy[:, 0], src_xy[:, 1]
    tx, ty = tgt_xy[:, 0], tgt_xy[:, 1]
    rbf_x = Rbf(x, y, tx, function="thin_plate", smooth=smooth)
    rbf_y = Rbf(x, y, ty, function="thin_plate", smooth=smooth)
    return rbf_x, rbf_y


def warp_geometry(geom, rbf_x, rbf_y):
    """Aplica TPS à geometria."""
    if geom is None or geom.is_empty:
        return geom

    def _f(x, y, z=None):
        xw = rbf_x(x, y)
        yw = rbf_y(x, y)
        if z is None:
            return (xw, yw)
        return (xw, yw, z)

    return shp_transform(_f, geom)


def build_links_paths(links_dir: str, origin: int, geo_pattern: str, warp_pattern: str):
    geo_path = os.path.join(links_dir, geo_pattern.format(origin=origin))
    warp_path = os.path.join(links_dir, warp_pattern.format(origin=origin))
    return geo_path, warp_path


def run_one_origin(zones: gpd.GeoDataFrame, origin: int, geo_path: str, warp_path: str,
                   out_path: str, smooth: float, anchors: int, min_gcps: int):
    if not os.path.exists(geo_path):
        raise FileNotFoundError(f"[ERRO] Não encontrei geo-links: {geo_path}")
    if not os.path.exists(warp_path):
        raise FileNotFoundError(f"[ERRO] Não encontrei warp-links: {warp_path}")

    geo_links = gpd.read_file(geo_path)
    warp_links = gpd.read_file(warp_path)

    # reprojeta links para CRS das zonas (fundamental)
    if geo_links.crs is not None and geo_links.crs != zones.crs:
        geo_links = geo_links.to_crs(zones.crs)
    if warp_links.crs is not None and warp_links.crs != zones.crs:
        warp_links = warp_links.to_crs(zones.crs)

    src_xy, tgt_xy = extract_gcps_from_links(geo_links, warp_links)
    if src_xy.shape[0] < min_gcps:
        raise RuntimeError(
            f"[ERRO] Origem {origin}: poucos GCPs extraídos ({src_xy.shape[0]}). "
            f"Regerar links com top-dests maior (ou reduzir min_gcps)."
        )

    a_src, a_tgt = make_anchor_gcps(zones.total_bounds, n_anchors=anchors)
    src_all = np.vstack([src_xy, a_src])
    tgt_all = np.vstack([tgt_xy, a_tgt])

    n_before = src_all.shape[0]
    src_all, tgt_all = clean_gcps(src_all, tgt_all, round_decimals=3)

    print(f"[INFO] Origem {origin}: GCPs {n_before} -> {src_all.shape[0]} após limpeza | smooth={smooth} anchors={anchors}")

    if src_all.shape[0] < min_gcps:
        raise RuntimeError(
            f"[ERRO] Origem {origin}: após limpeza sobraram poucos GCPs ({src_all.shape[0]}). "
            f"Regerar links com mais destinos."
        )

    rbf_x, rbf_y = fit_tps(src_all, tgt_all, smooth=smooth)

    zones_w = zones.copy()
    zones_w["geometry"] = zones_w["geometry"].apply(lambda g: warp_geometry(g, rbf_x, rbf_y))

    out_ext = os.path.splitext(out_path)[1].lower()
    if out_ext == ".gpkg":
        zones_w.to_file(out_path, layer="zonas_warped", driver="GPKG")
    elif out_ext in (".geojson", ".json"):
        zones_w.to_file(out_path, driver="GeoJSON")
    else:
        zones_w.to_file(out_path)

    print(f"[OK] Origem {origin}: salvo -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zones", required=True, help="Arquivo de zonas (SHP/GPKG/GeoJSON).")
    ap.add_argument("--layer", default=None, help="(GPKG) nome da camada de zonas, se necessário.")

    ap.add_argument("--links-dir", required=True, help="Pasta onde estão os od_lines_*.geojson")
    ap.add_argument("--outdir", required=True, help="Pasta de saída")

    ap.add_argument("--origin", type=int, default=None, help="Uma origem (ex.: 116)")
    ap.add_argument("--origins", nargs="*", type=int, default=None, help="Várias origens (ex.: 116 1 341)")

    ap.add_argument("--geo-pattern", default="od_lines_geo_origem_{origin}.geojson",
                    help="Padrão do arquivo geo-links na links-dir")
    ap.add_argument("--warp-pattern", default="od_lines_warp_origem_{origin}.geojson",
                    help="Padrão do arquivo warp-links na links-dir")

    ap.add_argument("--smooth", type=float, default=0.01)
    ap.add_argument("--anchors", type=int, default=24)
    ap.add_argument("--min-gcps", type=int, default=6)

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # decide lista de origens
    origin_list = []
    if args.origin is not None:
        origin_list = [args.origin]
    elif args.origins:
        origin_list = list(args.origins)
    else:
        raise SystemExit("ERRO: informe --origin 116 OU --origins 116 1 341")

    # lê zonas uma vez
    zones = gpd.read_file(args.zones, layer=args.layer) if args.layer else gpd.read_file(args.zones)
    if zones.crs is None:
        raise SystemExit("ERRO: zonas sem CRS definido. Regrave/atribua CRS antes.")

    for origin in origin_list:
        geo_path, warp_path = build_links_paths(args.links_dir, origin, args.geo_pattern, args.warp_pattern)
        out_path = os.path.join(args.outdir, f"zonas_warped_origem_{origin}.gpkg")
        run_one_origin(
            zones=zones,
            origin=origin,
            geo_path=geo_path,
            warp_path=warp_path,
            out_path=out_path,
            smooth=args.smooth,
            anchors=args.anchors,
            min_gcps=args.min_gcps
        )


if __name__ == "__main__":
    main()
