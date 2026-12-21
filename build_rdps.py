#!/usr/bin/env python3
"""
build_rdps.py - (2026-11-30, CN) Canada's RDPS (Regional Deterministic Prediction System, 10 km) as Airplot-style
model tiles, for orangecore.net/met/wxchart1 and for Airplot's ECMWF / RDPS switch (wx.html, wxmap.html, tephigram).

Source: MSC Datamart, https://dd.weather.gc.ca/<YYYYMMDD>/WXO-DD/model_rdps/10km/<HH>/<hhh>/ - one GRIB2 file per
field, on RDPS's rotated lat-lon grid (1102 x 1076, ~10 km). Open Government Licence - Canada: free, commercial use
allowed, with the credit "Contains information from Environment and Climate Change Canada (MSC open data)".

Every 3 h from +0 to +84 h, put on a regular 0.1 deg grid (4 nearest RDPS points, inverse distance) and cut into
10 x 10 degree tiles - the same layout and encoding as Airplot's ECMWF 9 km set, so the pages read both the same way:

  site/wx/meta.json              run, steps, variables, encodings, tile list
  site/wx/t/<lat0>_<lon0>.bin    map tiles (gzip): "APWX" + header + per variable [step][row from north][col from west],
                                 then the model ground height (int16, m)
  site/wx/g/<lat0>_<lon0>.bin    model icing / turbulence / freezing level (icing_turb.py, the same rules as Airplot's)
  site/wxp/meta.json + p/...     the tephigram's profile tiles (11 levels 1000-150 hPa, 0.2 deg, as Airplot's wxp)

Uploaded to Cloudflare R2 (bucket rdps -> https://rdps.orangecore.net/wx/ and /wxp/) by .github/workflows/rdps.yml.

What RDPS has that ECMWF open data does not: freezing rain and ice pellet amounts (stored as fzra / pl, mm in 3 h).
What it lacks: low / mid / high cloud cover and visibility - estimated here (cloud from the humidity at the levels,
visibility from the same rules as the ECMWF tiles, vis_rules.py).
"""
import datetime as dt
import gzip
import json
import math
import os
import re
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

import icing_turb
import llj   # (2026-12-08) the low-level jet (the same llj.py as Airplot's ECMWF tiles)
from vis_rules import vis_sm

STEPS = list(range(0, 85, 3))                   # +0 .. +84 h every 3 h
NS = len(STEPS)
RES, TILE = 0.1, 10
LAT0, LON0 = (20, 90), (-180, -40)               # the tiles kept (south-west corners): 20-90 N, 180-40 W
TP = int(round(TILE / RES)) + 1                 # 101 points per side (edges shared)
PRES, PTHIN = 0.2, 2                            # profile tiles: every 2nd point (0.2 deg)
PTP = int(round(TILE / PRES)) + 1               # 51
OUT = os.environ.get("WX_OUT", "site")
MS2KT = 1.943844
DD = "https://dd.weather.gc.ca"
FORCE = os.environ.get("RDPS_FORCE", "0") == "1"
LAST = os.environ.get("RDPS_LAST_META", "https://rdps.orangecore.net/wx/meta.json")

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16))

def get(url, tries=6):
    last = None
    for i in range(tries):
        try:
            r = S.get(url, timeout=120)
            if r.status_code == 200: return r.content
            if r.status_code == 404: return None
            last = "HTTP %d" % r.status_code
        except Exception as e:
            last = str(e)[:120]
        time.sleep(2 + 3 * i)
    raise RuntimeError("%s: %s" % (url, last))

def dirurl(run, h):
    return "%s/%s/WXO-DD/model_rdps/10km/%02d/%03d/" % (DD, run.strftime("%Y%m%d"), run.hour, h)

def fname(run, h, var, lvl):
    return "%sT%02dZ_MSC_RDPS_%s_%s_RLatLon0.09_PT%03dH.grib2" % (run.strftime("%Y%m%d"), run.hour, var, lvl, h)

def find_run():
    """the newest run whose +84 h is out."""
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    for back in range(0, 37, 6):
        c = now - dt.timedelta(hours=back); c = c.replace(hour=c.hour - c.hour % 6)
        try:
            r = S.head(dirurl(c, 84) + fname(c, 84, "AirTemp", "AGL-2m"), timeout=30)
            if r.status_code == 200: return c
        except Exception as e:
            log("  check", c, e)
    raise SystemExit("no complete RDPS run found")

# ── the fields: (key, Datamart variable, level) ──
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150]   # profile / icing levels
# (2026-12-07, CN) extra low levels for the low-level jet and the tephigram (RDPS has 1015 / 1000 / 985 / 970 / 950 / 925 / 900 / 875 / 850 hPa):
# 970 / 950 / 900 hPa - wind and height in the map tiles (wx.html's LLJ layer), every field in the profile tiles (tephigram). Not in LEVELS:
# the icing / turbulence rules and the cloud layers keep their levels.
XLEV = [970, 950, 900]
PLEV = sorted(LEVELS + XLEV, reverse=True)   # the profile tiles' levels
WLEV = [850, 700, 500, 250]
def wanted(h):
    W = [("t2", "AirTemp", "AGL-2m"), ("td2", "DewPoint", "AGL-2m"), ("msl", "Pressure_MSL", None), ("sp", "Pressure", "Sfc"),
         ("U10", "WindU", "AGL-10m"), ("V10", "WindV", "AGL-10m"), ("U80", "WindU", "AGL-80m"), ("V80", "WindV", "AGL-80m"),
         ("U120", "WindU", "AGL-120m"), ("V120", "WindV", "AGL-120m"), ("gust", "WindGust", "AGL-10m"),
         ("tcc", "TotalCloudCover", "Sfc"), ("cape", "CAPE", "Sfc"), ("tclw", "CloudWater", "EAtm")]
    if h > 0:
        W += [("tp", "Precip-Accum3h", "Sfc"), ("rain", "Rain-Accum3h", "Sfc"), ("fzra", "FreezingRain-Accum3h", "Sfc"),
              ("pl", "IcePellets-Accum3h", "Sfc"), ("snow", "Snow-Accum3h", "Sfc")]
    else:
        W += [("orog", "GeopotentialHeight", "Sfc")]
    for p in LEVELS + XLEV:
        L = "IsbL-%04d" % p
        W += [("t%d" % p, "AirTemp", L), ("r%d" % p, "RelativeHumidity", L), ("z%d" % p, "GeopotentialHeight", L),
              ("U%d" % p, "WindU", L), ("V%d" % p, "WindV", L)]
    W += [("w%d" % p, "VerticalVelocity", "IsbL-%04d" % p) for p in WLEV]
    return W

def url_of(run, h, var, lvl):
    if lvl is None:   # "Pressure_MSL": the level is part of the name
        v, l = var.split("_"); return dirurl(run, h) + fname(run, h, v, l)
    return dirurl(run, h) + fname(run, h, var, lvl)

# ── the grid: RDPS rotated lat-lon -> 0.1 deg tiles ──
G = {}
def decode(blob):
    import eccodes
    gid = eccodes.codes_new_from_message(blob)
    try:
        ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
        v = eccodes.codes_get_values(gid).astype(np.float32)
        miss = eccodes.codes_get(gid, "missingValue") if eccodes.codes_is_defined(gid, "missingValue") else None
        if miss is not None: v[v == miss] = np.nan
        units = eccodes.codes_get(gid, "units") if eccodes.codes_is_defined(gid, "units") else "?"
        if not G:
            lat = eccodes.codes_get_array(gid, "latitudes").astype(np.float64); lon = eccodes.codes_get_array(gid, "longitudes").astype(np.float64)
            setup_grid(lat.reshape(nj, ni), ((lon + 180) % 360 - 180).reshape(nj, ni))
        return v, units
    finally:
        eccodes.codes_release(gid)

def setup_grid(lat, lon):
    """the 0.1 deg target tiles inside the RDPS domain, the interpolation weights, and the grid's own north for the winds."""
    from scipy.spatial import cKDTree
    t0 = time.time(); nj, ni = lat.shape
    # winds: RDPS u / v follow the grid's i / j axes - unit vectors of those axes in (east, north), from the neighbours
    def axis(dl_lat, dl_lon, la):
        e = dl_lon * np.cos(np.radians(la)); n = dl_lat; m = np.hypot(e, n); m[m == 0] = 1; return e / m, n / m
    dlon_i = np.gradient(lon, axis=1); dlon_i = (dlon_i + 180) % 360 - 180
    dlon_j = np.gradient(lon, axis=0); dlon_j = (dlon_j + 180) % 360 - 180
    G["ie"], G["in"] = [a.ravel().astype(np.float32) for a in axis(np.gradient(lat, axis=1), dlon_i, lat)]
    G["je"], G["jn"] = [a.ravel().astype(np.float32) for a in axis(np.gradient(lat, axis=0), dlon_j, lat)]
    xyz = lambda la, lo: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)), np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))], -1)
    tree = cKDTree(xyz(lat.ravel(), lon.ravel()))
    # candidate tiles: 10 deg squares touching the domain; kept when at least 5 % of the square has RDPS data
    tiles = []   # (2026-11-30) North America only: 20-90 N, 180-40 W (the RDPS grid also reaches over the pole to Europe / Asia)
    for la0 in range(LAT0[0], LAT0[1], TILE):
        for lo0 in range(LON0[0], LON0[1], TILE):
            g_la = la0 + TILE - np.arange(0, TP, 10) * RES; g_lo = lo0 + np.arange(0, TP, 10) * RES
            LA, LO = np.meshgrid(g_la, g_lo, indexing="ij")
            d, _ = tree.query(xyz(LA.ravel(), LO.ravel()))
            if np.mean(d * 6371.0 < 15.0) >= 0.05: tiles.append((la0, lo0))
    la_t = np.stack([np.repeat((la0 + TILE - np.arange(TP) * RES)[:, None], TP, 1) for la0, lo0 in tiles])
    lo_t = np.stack([np.repeat((lo0 + np.arange(TP) * RES)[None, :], TP, 0) for la0, lo0 in tiles])
    d, idx = tree.query(xyz(la_t.ravel(), lo_t.ravel()), k=4)
    dk = d * 6371.0; w = 1.0 / np.maximum(dk, 0.05) ** 2; w /= w.sum(1, keepdims=True)
    G["idx"], G["w"], G["out"] = idx.astype(np.int32), w.astype(np.float32), dk[:, 0] > 15.0   # > 15 km from any RDPS point: outside the model
    G["tiles"], G["shape"], G["lat"] = tiles, (len(tiles), TP, TP), la_t.astype(np.float32)
    log("grid: RDPS %d x %d -> %d tiles of %d x %d at %.1f deg (%d%% of the points inside), %d s" % (ni, nj, len(tiles), TP, TP, RES, 100 - 100 * G["out"].mean(), time.time() - t0))
    log("  tiles:", " ".join("%d_%d" % t for t in tiles))

def regrid(v):
    """source field (flat) -> (tiles, TP, TP); NaN outside the domain."""
    s = v[G["idx"]]; ok = np.isfinite(s); w = np.where(ok, G["w"], 0)
    o = (np.where(ok, s, 0) * w).sum(1) / np.maximum(w.sum(1), 1e-6)
    o[G["out"] | (w.sum(1) < 0.3)] = np.nan
    return o.reshape(G["shape"]).astype(np.float32)

def to_true(U, V):
    """grid-relative u / v (along the i / j axes) -> east / north components."""
    return U * G["ie"] + V * G["je"], U * G["in"] + V * G["jn"]

# ── unit conversions (by the GRIB "units" key, with a sanity check on the values) ──
def kelvin(v, u):  return v - 273.15 if (u.startswith("K") or np.nanmedian(v) > 150) else v
def hpa(v, u):     return v / 100.0 if (u.startswith("Pa") or np.nanmedian(v) > 2000) else v
def metres(v, u):  return v * 10.0 if u.lower().startswith("dam") else v   # (checked again on the 500 hPa height below)
def kt(v, u):
    u = u.lower()
    if "km" in u: return v / 1.852
    if "kt" in u or "knot" in u: return v
    return v * MS2KT                                                      # m s-1
def mm(v, u):      return v * 1000.0 if u.strip() == "m" else v
def pct(v, u):     return v * 100.0 if np.nanmax(v) <= 1.01 else v

# ── map variables: as Airplot's ECMWF tiles (same names, order, encodings), + RDPS's freezing rain / ice pellets at the end ──
VARS = [("t2", "i2", 0.1, 0.0, "lin"), ("td2", "i2", 0.1, 0.0, "lin"), ("msl", "i2", 0.1, 1000.0, "lin"),
        ("u10", "i1", 1.0, 0.0, "lin"), ("v10", "i1", 1.0, 0.0, "lin"), ("gust", "u1", 1.0, 0.0, "lin"),
        ("tcc", "u1", 1.0, 0.0, "lin"), ("lcc", "u1", 1.0, 0.0, "lin"), ("mcc", "u1", 1.0, 0.0, "lin"), ("hcc", "u1", 1.0, 0.0, "lin"),
        ("tp", "u1", 0.05, 0.0, "sqrt"), ("sf", "u1", 0.05, 0.0, "sqrt"), ("cape", "u1", 0.25, 0.0, "sqrt"),
        ("t925", "i1", 1.0, 0.0, "lin"), ("t850", "i1", 1.0, 0.0, "lin"), ("t700", "i1", 1.0, 0.0, "lin"), ("t500", "i1", 1.0, 0.0, "lin"),
        ("z850", "i2", 1.0, 0.0, "lin"), ("z700", "i2", 1.0, 0.0, "lin"),
        ("u850", "i1", 1.0, 0.0, "lin"), ("v850", "i1", 1.0, 0.0, "lin"), ("u700", "i1", 1.0, 0.0, "lin"), ("v700", "i1", 1.0, 0.0, "lin"),
        ("r850", "u1", 1.0, 0.0, "lin"), ("r700", "u1", 1.0, 0.0, "lin"), ("vis", "u1", 0.05, 0.0, "lin"),
        ("z1000", "i2", 1.0, 0.0, "lin"), ("z925", "i2", 1.0, 0.0, "lin"), ("r1000", "u1", 1.0, 0.0, "lin"), ("r925", "u1", 1.0, 0.0, "lin"),
        ("tclw", "u1", 0.01, 0.0, "sqrt"), ("t1000", "i1", 1.0, 0.0, "lin"), ("z500", "i2", 1.0, 0.0, "lin"), ("r500", "u1", 1.0, 0.0, "lin"),
        ("u500", "i1", 2.0, 0.0, "lin"), ("v500", "i1", 2.0, 0.0, "lin"), ("u300", "i1", 2.0, 0.0, "lin"), ("v300", "i1", 2.0, 0.0, "lin"),
        ("u250", "i1", 2.0, 0.0, "lin"), ("v250", "i1", 2.0, 0.0, "lin"), ("t300", "i1", 1.0, 0.0, "lin"), ("t250", "i1", 1.0, 0.0, "lin"),
        ("z300", "i2", 1.0, 0.0, "lin"), ("z250", "i2", 1.0, 0.0, "lin"), ("r300", "u1", 1.0, 0.0, "lin"), ("r250", "u1", 1.0, 0.0, "lin"),
        ("u100", "i1", 1.0, 0.0, "lin"), ("v100", "i1", 1.0, 0.0, "lin"),
        ("fzra", "u1", 0.05, 0.0, "sqrt"), ("pl", "u1", 0.05, 0.0, "sqrt"),   # RDPS only: freezing rain / ice pellets in the 3 h before, mm
        # (2026-12-07, CN) the low-level jet (wx.html): wind at 925 hPa (as the ECMWF tiles), wind + height at 970 / 950 / 900 hPa - at the end, the fields before keep their place
        ("u925", "i1", 1.0, 0.0, "lin"), ("v925", "i1", 1.0, 0.0, "lin"),
        ("u970", "i1", 1.0, 0.0, "lin"), ("v970", "i1", 1.0, 0.0, "lin"), ("z970", "i2", 1.0, 0.0, "lin"),
        ("u950", "i1", 1.0, 0.0, "lin"), ("v950", "i1", 1.0, 0.0, "lin"), ("z950", "i2", 1.0, 0.0, "lin"),
        ("u900", "i1", 1.0, 0.0, "lin"), ("v900", "i1", 1.0, 0.0, "lin"), ("z900", "i2", 1.0, 0.0, "lin")]
# (2026-12-08, CN) the low-level jet, worked out here once (llj.py - the same test as wx.html's LLJ layer): llju / lljv = the jet wind (kt, missing
# where no jet), lljh = core height (m above the ground), lljk = core level code, llji = surface inversion under it. At the end (the fields before keep their place).
VARS += llj.VARS
# (2026-12-08, CN) 500 hPa absolute vorticity (relative + f), 1e-5 s-1, worked out here from the 500 hPa wind (absvort) for wx.html's
# Instability / UA layer. 0.5 steps from -43.5 to +83.5. At the end, so the fields before keep their place (the page reads them by name anyway).
VARS += [("av500", "i1", 0.5, 20.0, "lin")]
LLJAX = []   # (2026-12-08) the jet core lines per step -> wx/llj.json
DVARS = [("icg", "u1", 1.0, 0.0, "lin"), ("icgb", "u1", 2.0, 0.0, "lin"), ("icgt", "u1", 2.0, 0.0, "lin"),
         ("trb", "u1", 1.0, 0.0, "lin"), ("trbb", "u1", 2.0, 0.0, "lin"), ("trbt", "u1", 2.0, 0.0, "lin"), ("fzl", "u1", 2.0, 0.0, "lin")]
# (2026-12-16, CN) the turbulence as three separate layers (icing_turb.turbulence_layers), as Airplot's ECMWF tiles: trl surface-based (MECH / LEE), trm shear
# below FL180 (WS), trh FL180 and above (CAT)
for _k in ("trl", "trm", "trh"): DVARS += [(_k, "u1", 1.0, 0.0, "lin"), (_k + "b", "u1", 2.0, 0.0, "lin"), (_k + "t", "u1", 2.0, 0.0, "lin")]


def tile_terrain(elev):
    """(2026-12-16, CN) icing_turb.terrain() worked out on all the tiles joined into one map (a ridge in the next tile counts), cut back to the tiles."""
    T = G["tiles"]; N = max(a for a, _ in T) + TILE; S = min(a for a, _ in T); W = min(b for _, b in T); E = max(b for _, b in T) + TILE
    nr, nc = int(round((N - S) / RES)) + 1, int(round((E - W) / RES)) + 1; big = np.zeros((nr, nc), np.float32)
    at = [(int(round((N - a - TILE) / RES)), int(round((b - W) / RES))) for a, b in T]
    for i, (r, c) in enumerate(at): big[r:r + TP, c:c + TP] = np.nan_to_num(elev[i])
    ter = icing_turb.terrain(big, (N - np.arange(nr) * RES)[:, None], RES)
    return {k: np.stack([v[..., r:r + TP, c:c + TP] for r, c in at], axis=v.ndim - 2) for k, v in ter.items()}


PVARS = []
for p in PLEV:   # (2026-12-07) + 970 / 950 / 900 hPa
    PVARS += [("t%d" % p, "i2", 0.1, 0.0, "lin"), ("r%d" % p, "u1", 1.0, 0.0, "lin"), ("z%d" % p, "i2", 1.0, 0.0, "lin"),
              ("u%d" % p, "i1", 1.0 if p >= 400 else 2.0, 0.0, "lin"), ("v%d" % p, "i1", 1.0 if p >= 400 else 2.0, 0.0, "lin")]
PVARS += [("w%d" % p, "i1", 0.05, 0.0, "lin") for p in WLEV[:3]] + [("sp", "i2", 0.1, 1000.0, "lin")]
MISSING = {"i1": -128, "u1": 255, "i2": -32768}
LIMITS = {"i1": (-127, 127), "u1": (0, 254), "i2": (-32767, 32767)}
NPT = {"i1": "<i1", "u1": "<u1", "i2": "<i2"}

def absvort(u, v, lat, res, wrap):
    """(2026-12-08, CN) absolute vorticity (relative vorticity + f) from the wind, in 1e-5 s-1.
    u / v in kt on a grid with rows from north to south and columns from west to east, res degrees apart; lat = the
    latitude of every point (same shape). wrap = the columns go all the way round the globe (the world set).
    zeta = dv/dx - du/dy + u tan(lat) / R  (the last term: the curvature of the lat / lon grid)."""
    R, D = 6371000.0, math.pi / 180.0
    u = np.asarray(u, np.float64) / MS2KT; v = np.asarray(v, np.float64) / MS2KT; la = np.asarray(lat, np.float64) * D
    if wrap:
        dvx = (np.roll(v, -1, axis=-1) - np.roll(v, 1, axis=-1)) / 2.0
    else:
        dvx = np.gradient(v, axis=-1)
    duy = -np.gradient(u, axis=-2)   # rows run north -> south: d/dlat = -d/drow
    cs = np.cos(la)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = dvx / (R * cs * res * D) - duy / (R * res * D) + u * np.tan(la) / R + 2 * 7.2921e-5 * np.sin(la)
    z[np.abs(la) > 89.0 * D] = np.nan
    return (z * 1e5).astype(np.float32)

def pack(dtype, scale, offset, tr, arr):
    a = np.asarray(arr, np.float64)
    a = np.sqrt(np.maximum(a, 0)) / scale if tr == "sqrt" else (a - offset) / scale
    lo, hi = LIMITS[dtype]; m = ~np.isfinite(a)
    a = np.clip(np.round(np.nan_to_num(a)), lo, hi); a[m] = MISSING[dtype]
    return a.astype(NPT[dtype])

def mosaic(*arrs):
    """(2026-12-08) tile arrays (tiles, TP, TP) -> one grid, 90 N .. 20 N (rows) x 180 W .. 40 W (columns), NaN where no tile."""
    H, W = int(round((90 - LAT0[0]) / RES)) + 1, int(round((LON0[1] - LON0[0]) / RES)) + 1; out = []
    for a in arrs:
        M = np.full((H, W), np.nan, np.float32)
        for i, (la0, lo0) in enumerate(G["tiles"]):
            r0, c0 = int(round((90 - (la0 + TILE)) / RES)), int(round((lo0 - LON0[0]) / RES))
            M[r0:r0 + TP, c0:c0 + TP] = np.where(np.isfinite(a[i]), a[i], M[r0:r0 + TP, c0:c0 + TP])
        out.append(M)
    return out

def cover(rh):
    """cloud fraction (%) of a level from its humidity (none under 80 %, full at 100 %) - RDPS gives total cover only."""
    return np.clip((np.nan_to_num(rh) - 80.0) * 5.0, 0, 100)

def main():
    run = find_run()
    rs = run.strftime("%Y-%m-%dT%H:%MZ")
    log("RDPS run", rs)
    if not FORCE:
        try:
            old = requests.get(LAST, timeout=20).json().get("run")
            if old == rs:
                log("already built and uploaded (%s) - nothing to do" % old)
                open(os.environ.get("GITHUB_OUTPUT", "/dev/null"), "a").write("skip=1\n"); return
        except Exception as e:
            log("  last run not readable:", str(e)[:80])
    # download, by step (in parallel), and decode / regrid / pack each step as it comes
    ZDAM = [False]; TER = None; elev = None; mp = None; dp = None; pp = None; units_seen = {}; t00 = time.time(); nbytes = 0; missing = {}
    def fetch(h):
        out = {}
        jobs = [(k, url_of(run, h, var, lvl)) for k, var, lvl in wanted(h)] + ([("WS10", url_of(run, h, "WindSpeed", "AGL-10m")), ("WD10", url_of(run, h, "WindDir", "AGL-10m"))] if h == 3 else [])
        with ThreadPoolExecutor(16) as ex:
            for (k, u), b in zip(jobs, ex.map(lambda j: get(j[1]), jobs)):
                if b is not None: out[k] = b
        return h, out
    pool = ThreadPoolExecutor(3)   # the next steps download while this one is decoded
    futs = [pool.submit(fetch, h) for h in STEPS[:3]]; nxt = 3
    for k, h in enumerate(STEPS):
        _, raw = futs[k].result()
        if nxt < NS: futs.append(pool.submit(fetch, STEPS[nxt])); nxt += 1
        nbytes += sum(len(b) for b in raw.values())
        F = {}
        for key, blob in raw.items():
            v, u = decode(blob); F[key] = (v, u); units_seen.setdefault(re.sub(r"\d+$", "", key), u)
        if mp is None:
            shp = G["shape"]
            mp = {n: np.full((NS,) + shp, MISSING[t], NPT[t]) for n, t, *_ in VARS}
            dp = {n: np.full((NS,) + shp, MISSING[t], NPT[t]) for n, t, *_ in DVARS}
            pshp = (shp[0], PTP, PTP)
            pp = {n: np.full((NS,) + pshp, MISSING[t], NPT[t]) for n, t, *_ in PVARS}
        miss = [key for key, *_ in wanted(h) if key not in F]
        if miss: missing[h] = miss
        R = lambda key, conv=None: (regrid(conv(*F[key]) if conv else F[key][0]) if key in F else np.full(G["shape"], np.nan, np.float32))
        def wind(Ukey, Vkey):
            if Ukey not in F or Vkey not in F: n = np.full(G["shape"], np.nan, np.float32); return n, n
            (U, uu), (V, _) = F[Ukey], F[Vkey]; e, n = to_true(U, V)
            return regrid(kt(e, uu)), regrid(kt(n, uu))
        if elev is None and "orog" in F:
            elev = np.nan_to_num(R("orog", metres)); zd = (not F["orog"][1].lower().startswith("dam")) and ("z500" in F and np.nanmedian(regrid(metres(*F["z500"]))) < 1000)
            if zd: elev = elev * 10.0
            log("ground height from GeopotentialHeight_Sfc: max %.0f m (Calgary-area check: Rockies should be 2000-3500 m)" % np.nanmax(elev))
        f = {}
        f["t2"], f["td2"], f["msl"], f["sp"] = R("t2", kelvin), R("td2", kelvin), R("msl", hpa), R("sp", hpa)
        f["td2"] = np.minimum(f["td2"], f["t2"])
        f["u10"], f["v10"] = wind("U10", "V10")
        u80, v80 = wind("U80", "V80"); u120, v120 = wind("U120", "V120"); f["u100"], f["v100"] = (u80 + u120) / 2, (v80 + v120) / 2
        f["gust"] = R("gust", kt); f["tcc"] = R("tcc", pct); f["cape"] = R("cape"); f["tclw"] = R("tclw")
        # (2026-12-15, CN) no-CAPE points come as missing: 0 J/kg wherever the model has data (wx.html then draws the CAPE line)
        f["cape"] = np.where(np.isfinite(f["cape"]), np.maximum(f["cape"], 0), np.where(np.isfinite(f["t2"]), 0.0, np.nan)).astype(np.float32)
        for p in LEVELS + XLEV:
            f["t%d" % p], f["r%d" % p], f["z%d" % p] = R("t%d" % p, kelvin), np.clip(R("r%d" % p), 0, 100), R("z%d" % p, metres)
            f["u%d" % p], f["v%d" % p] = wind("U%d" % p, "V%d" % p)
        for p in WLEV: f["w%d" % p] = R("w%d" % p)
        # heights: metres (geopotential metres); a 500 hPa height under 1,000 means decametres
        if np.nanmedian(f["z500"]) < 1000:
            if k == 0: log("  heights look like decametres (z500 median %.0f) - x10" % np.nanmedian(f["z500"]))
            for p in LEVELS + XLEV: f["z%d" % p] = f["z%d" % p] * 10.0
            ZDAM[0] = True
        if h > 0:
            for a in ("tp", "rain", "fzra", "pl", "snow"): f[a] = np.maximum(0, R(a, mm))
            # snowfall as water: what is not rain, freezing rain or ice pellets (the Datamart "Snow" may be depth, not water)
            f["sf"] = np.maximum(0, f["tp"] - np.nan_to_num(f["rain"]) - np.nan_to_num(f["fzra"]) - np.nan_to_num(f["pl"]))
        else:
            for a in ("tp", "sf", "fzra", "pl"): f[a] = np.zeros(G["shape"], np.float32)
        if elev is None: elev = np.zeros(G["shape"], np.float32)
        # cloud layers from the humidity (the levels above the ground): low 1000-850 hPa, mid 700-500, high 400-250
        def cov(levs):
            c = np.zeros(G["shape"], np.float32)
            for p in levs: c = np.maximum(c, np.where(np.nan_to_num(f["z%d" % p]) > elev + 50, cover(f["r%d" % p]), 0))
            return c
        f["lcc"], f["mcc"], f["hcc"] = cov([1000, 925, 850]), cov([700, 600, 500]), cov([400, 300, 250])
        if np.isfinite(f["tcc"]).any():
            f["lcc"], f["mcc"], f["hcc"] = [np.minimum(c, np.nan_to_num(f["tcc"], nan=100)) for c in (f["lcc"], f["mcc"], f["hcc"])]
        f["vis"] = vis_sm(f["t2"], f["td2"], np.hypot(f["u10"], f["v10"]), f["tp"], f["sf"])
        f["vis"] = np.where(np.isfinite(f["t2"]), f["vis"], np.nan)
        # (2026-12-08) the low-level jet: 100 m, 970 / 950 / 925 / 900 / 850 / 700 hPa; the core lines on the whole RDPS area (the tiles as one grid)
        try:
            lev = {p: {"u": f["u%d" % p], "v": f["v%d" % p], "z": f["z%d" % p]} for p in (970, 950, 925, 900, 850, 700)}
            lev[1000] = {"z": f["z1000"]}; lev[925]["t"] = f["t925"]; lev[850]["t"] = f["t850"]
            f.update(llj.fields(f["u10"], f["v10"], f["u100"], f["v100"], elev, f["t2"], lev))
            LLJAX.append(llj.axes(*mosaic(np.hypot(f["llju"], f["lljv"]), f["llju"], f["lljv"]), 90.0, -180.0, RES, wrap=False, max_n=40))
            if k in (0, 1) or h % 24 == 0:
                log("  +%02d h low-level jet: %.3f of the points, %d core lines" % (h, np.mean(np.isfinite(f["llju"])), len(LLJAX[-1])))
        except Exception as e:
            log("  +%d h low-level jet failed: %s" % (h, e))
            for n in llj.NAMES: f[n] = np.full(G["shape"], np.nan, np.float32)
            LLJAX.append([])
        f["av500"] = absvort(f["u500"], f["v500"], G["lat"], RES, wrap=False)   # (2026-12-08) 500 hPa absolute vorticity, tile by tile
        for n, t, sc, off, tr in VARS: mp[n][k] = pack(t, sc, off, tr, f[n])
        # profiles: every 2nd point
        for n, t, sc, off, tr in PVARS: pp[n][k] = pack(t, sc, off, tr, f[n][:, ::PTHIN, ::PTHIN])
        # icing / turbulence / freezing level (the same rules as Airplot's ECMWF tiles)
        try:
            L = {}
            for p in LEVELS:
                L[("t", p)], L[("r", p)], L[("gh", p)], L[("u", p)], L[("v", p)] = f["t%d" % p], f["r%d" % p], f["z%d" % p], f["u%d" % p], f["v%d" % p]
            for p in WLEV:
                if np.isfinite(f["w%d" % p]).any(): L[("w", p)] = f["w%d" % p]
            # (2026-11-30) RDPS gives the vertical velocity at 850 / 700 / 500 / 250 hPa only; ECMWF has every level. The lift
            # at the other icing levels, so the icing rules see the same thing on both: 600 / 400 halfway between their
            # neighbours, 925 / 1000 from 850, weaker towards the ground (x 0.75 / x 0.4)
            W = lambda q: L.get(("w", q))
            if W(700) is not None and W(500) is not None: L[("w", 600)] = (W(700) + W(500)) / 2
            if W(500) is not None and W(250) is not None: L[("w", 400)] = (W(500) + W(250)) / 2
            if W(850) is not None: L[("w", 925)] = W(850) * 0.75; L[("w", 1000)] = W(850) * 0.4
            t2 = f["t2"]
            ic = icing_turb.icing(L, elev, t2, f["cape"], f["tp"] if h > 0 else None, f["sf"] if h > 0 else None, f["lcc"], f["mcc"], G["lat"], RES)
            if TER is None: TER = tile_terrain(elev)   # (the first step with the ground height)
            tr_ = icing_turb.turbulence_layers(L, elev, f["u10"], f["v10"], f["gust"], G["lat"], RES, TER)
            fz = icing_turb.freezing_level(L, elev, t2)
            out = np.isnan(t2)
            for n, a in list(zip(("icg", "icgb", "icgt"), ic)) + list(tr_.items()) + [("fzl", fz)]:
                a = np.where(out, np.nan, a); t, sc, off, tr = next(v[1:] for v in DVARS if v[0] == n); dp[n][k] = pack(t, sc, off, tr, a)
        except Exception as e:
            log("  +%d h icing / turbulence failed: %s" % (h, e))
        if k in (0, 1) or h % 24 == 0:
            ok = np.isfinite(f["t2"])
            log("+%02d h: %d files, t2 %.1f..%.1f C, msl %.0f..%.0f hPa, wind10 max %.0f kt, z500 %.0f..%.0f m, tp max %.1f mm, fzra max %.1f, pl max %.1f, cape max %.0f, tcc mean %.0f %%, vis<3SM %.3f, MOD+ icing %.3f, MOD+ turb %.3f" % (
                h, len(raw), np.nanmin(f["t2"]), np.nanmax(f["t2"]), np.nanmin(f["msl"]), np.nanmax(f["msl"]), np.nanmax(np.hypot(f["u10"], f["v10"])),
                np.nanmin(f["z500"]), np.nanmax(f["z500"]), np.nanmax(f["tp"]), np.nanmax(f["fzra"]), np.nanmax(f["pl"]), np.nanmax(f["cape"]), np.nanmean(f["tcc"]),
                np.mean(f["vis"][ok] < 3), np.mean((dp["icg"][k][ok] % 4 >= 2) & (dp["icg"][k][ok] != 255)), np.mean((dp["trb"][k][ok] % 4 >= 2) & (dp["trb"][k][ok] != 255))))
        if k == 1:
            log("units seen:", json.dumps(units_seen))
            # (2026-11-30) wind check: our u / v (grid-relative, turned to true north) against the Datamart's own speed / direction at 10 m
            if "WS10" in F and "WD10" in F and "U10" in F:
                e, n = to_true(F["U10"][0], F["V10"][0]); ws, wd = F["WS10"][0], F["WD10"][0]; m = np.isfinite(ws) & (ws > 3) & np.isfinite(e)
                mydir = (np.degrees(np.arctan2(-e, -n)) + 360) % 360; d = np.abs((mydir - wd + 540) % 360 - 180)[m]
                log("wind check (10 m, > 3 units): direction difference median %.1f deg, 95%% %.1f deg; speed ratio median %.3f (units: %s / %s)" % (
                    np.median(d), np.percentile(d, 95), np.median((np.hypot(e, n)[m]) / ws[m]), F["U10"][1], F["WS10"][1]))
            # wind check: our true-north wind against the Datamart's own speed / direction is not downloaded; check the
            # rotation is sane instead: the grid's j axis should point roughly north (|angle| < 60 deg) over Alberta
            jdir = np.degrees(np.arctan2(G["je"], G["jn"])); log("grid j-axis direction from north: %.0f .. %.0f deg" % (np.nanmin(jdir), np.nanmax(jdir)))
        del raw, F
    pool.shutdown()
    log("downloaded %.0f MB in %d s" % (nbytes / 1e6, time.time() - t00))
    if missing: log("missing files:", json.dumps({str(h): m for h, m in list(missing.items())[:6]}), "(%d steps with gaps)" % len(missing))
    # gust at +0: from +3
    if (mp["gust"][0] == 255).all(): mp["gust"][0] = mp["gust"][1]
    write(run, elev, mp, dp, pp)

def write(run, elev, mp, dp, pp):
    tiles = G["tiles"]; rs = run.strftime("%Y-%m-%dT%H:%MZ"); made = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    elev_p = np.clip(np.round(elev), -500, 9000).astype("<i2")
    ATTR = "Contains information from Environment and Climate Change Canada (MSC open data, RDPS)."
    vdesc = lambda V: [{"name": n, "type": t, "scale": sc, "offset": off, "tr": tr, "missing": MISSING[t]} for n, t, sc, off, tr in V]
    for sub in ("wx/t", "wx/g", "wxp/p"): os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    tot = {"t": 0, "g": 0, "p": 0}
    def blob(lat0, lon0, n, res, parts):
        hdr = json.dumps({"lat0": lat0, "lon0": lon0, "n": n, "res": res}).encode()
        return gzip.compress(struct.pack("<4sI", b"APWX", len(hdr)) + hdr + b"".join(parts), 6)
    for i, (la0, lo0) in enumerate(tiles):
        b = blob(la0, lo0, TP, RES, [np.ascontiguousarray(mp[n][:, i]).tobytes() for n, *_ in VARS] + [np.ascontiguousarray(elev_p[i]).tobytes()])
        open("%s/wx/t/%d_%d.bin" % (OUT, la0, lo0), "wb").write(b); tot["t"] += len(b)
        b = blob(la0, lo0, TP, RES, [np.ascontiguousarray(dp[n][:, i]).tobytes() for n, *_ in DVARS])
        open("%s/wx/g/%d_%d.bin" % (OUT, la0, lo0), "wb").write(b); tot["g"] += len(b)
        b = blob(la0, lo0, PTP, PRES, [np.ascontiguousarray(pp[n][:, i]).tobytes() for n, *_ in PVARS])
        open("%s/wxp/p/%d_%d.bin" % (OUT, la0, lo0), "wb").write(b); tot["p"] += len(b)
    meta = {"model": "RDPS", "source": "Environment and Climate Change Canada RDPS 10 km (MSC Datamart), on a 0.1 deg grid; low / mid / high cloud from the humidity at the levels, visibility estimated (vis_rules.py)",
            "attribution": ATTR, "vis": "estimated", "run": rs, "made": made, "steps": STEPS, "tile": TILE, "res": RES, "n": TP, "hasElev": True,
            "tiles": ["%d_%d" % t for t in tiles], "vars": vdesc(VARS),
            "order": "per variable: [step][row from north][col from west]; then elevation int16 [row][col]",
            "gfa": {"dir": "g/", "steps": STEPS, "icgTypes": ["RIME", "MXD", "CLR"], "trbCauses": ["", "MECH", "LEE", "WS", "CAT"], "vars": vdesc(DVARS),
                    "order": "per variable: [step][row from north][col from west]",
                    "note": "model icing / turbulence / freezing level: Airplot's rules of thumb (icing_turb.py) on RDPS fields, not a forecaster's GFA"}}
    if len(LLJAX) == len(STEPS):   # (2026-12-08) the jet core lines, written before meta.json
        meta["llj"] = "llj.json"
        json.dump({"run": rs, "made": made, "steps": STEPS, "axes": LLJAX,
                   "note": "low-level jet core lines (llj.py): per step a list of {k: core speed kt, p: [lat, lon, ...] upstream to downstream}"}, open(OUT + "/wx/llj.json", "w"), separators=(",", ":"))
        log("llj.json %d kB, %d jet core lines" % (os.path.getsize(OUT + "/wx/llj.json") / 1e3, sum(len(a) for a in LLJAX)))
    # (2026-12-21, CN) the small tiles for the GFA weather / isobars / total cloud (small_tiles.py): only their variables, 8 steps (21 h) a file,
    # and an overview with every 2nd point (0.2 deg) for a wide view. The full t/ tiles stay for the forecast chart, the tephigram and zoomed-in pages.
    try:
        import small_tiles
        ti = {t: i for i, t in enumerate(tiles)}
        meta["small"] = small_tiles.write(OUT + "/wx", VARS, MISSING, lambda nm, k0, k1, tl: mp[nm][k0:k1 + 1, ti[tl]], lambda tl: elev_p[ti[tl]], tiles, NS, 7, TP, RES, thin=2, log=log)
    except Exception as e:
        log("small tiles failed (the pages read the full tiles):", repr(e))
    json.dump(meta, open(OUT + "/wx/meta.json", "w"))
    pmeta = {"model": "RDPS", "source": "Environment and Climate Change Canada RDPS 10 km, thinned to 0.2 deg", "attribution": ATTR, "run": rs, "made": made,
             "steps": STEPS, "levels": PLEV, "wlevels": WLEV[:3], "tile": TILE, "res": PRES, "n": PTP, "dir": "p/", "tiles": ["%d_%d" % t for t in tiles],
             "vars": vdesc(PVARS), "order": "per variable: [step][row from north][col from west]"}
    json.dump(pmeta, open(OUT + "/wxp/meta.json", "w"))
    log("tiles: %d map (%.0f MB), icing / turbulence (%.0f MB), profiles (%.0f MB)" % (len(tiles), tot["t"] / 1e6, tot["g"] / 1e6, tot["p"] / 1e6))
    open(os.environ.get("GITHUB_OUTPUT", "/dev/null"), "a").write("skip=0\nrun=%s\n" % rs)

if __name__ == "__main__":
    main()
