#!/usr/bin/env python3
"""
build_gdps.py - (2026-12-14, CN) Canada's GDPS (Global Deterministic Prediction System, 15 km) as Airplot-style model
tiles, for wx.html's model chain: RDPS (to +84 h) -> GDPS (to +240 h) -> ECMWF extended (to +360 h).

Source: MSC Datamart, https://dd.weather.gc.ca/<YYYYMMDD>/WXO-DD/model_gdps/15km/<HH>/<hhh>/ (or /today/model_gdps/...) -
one GRIB2 file per field, on a regular 0.15 deg lat-lon grid (2400 x 1201); 00Z and 12Z runs, +240 h; hourly to +84 h,
3-hourly after. Open Government Licence - Canada: free, commercial use allowed, with the credit "Contains information from
Environment and Climate Change Canada (MSC open data)".

Kept: +60 to +240 h every 3 h (the page uses GDPS only after RDPS ends; +60 covers a GDPS run up to a day older than the
RDPS run), on a 0.2 deg grid, Canada and the northern US only (30-80 N, 170-50 W), cut into 10 x 10 degree tiles - the
same layout and encoding as the RDPS / ECMWF tiles, so the pages read them the same way:

  site/gdps/meta.json             run, steps, variables, encodings, tile list ("model": "GDPS")
  site/gdps/t/<lat0>_<lon0>.bin   map tiles (gzip): "APWX" + header + per variable [step][row from north][col from west],
                                  then the model ground height (int16, m)
  site/gdps/llj.json              the low-level jet core lines

No icing / turbulence tiles and no tephigram profiles (days 3-10: not useful enough for the size).
Uploaded to Cloudflare R2 (bucket rdps -> https://rdps.orangecore.net/gdps/) by .github/workflows/gdps.yml.
"""
import datetime as dt
import gzip
import json
import math
import os
import re
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

import llj
from vis_rules import vis_sm

STEPS = list(range(60, 241, 3))                 # +60 .. +240 h every 3 h
NS = len(STEPS)
RES, TILE = 0.2, 10
LAT0, LON0 = (30, 80), (-170, -50)               # the tiles kept (south-west corners): 30-80 N, 170-50 W
TP = int(round(TILE / RES)) + 1                 # 51 points per side (edges shared)
OUT = os.environ.get("WX_OUT", "site")
MS2KT = 1.943844
DD = "https://dd.weather.gc.ca"
FORCE = os.environ.get("GDPS_FORCE", "0") == "1"
LAST = os.environ.get("GDPS_LAST_META", "https://rdps.orangecore.net/gdps/meta.json")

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

# the Datamart has two addresses for the same files: by date, and "today" (the last day only) - the first that answers is used
BASES = [lambda run: "%s/%s/WXO-DD/model_gdps/15km/%02d/" % (DD, run.strftime("%Y%m%d"), run.hour),
         lambda run: "%s/today/model_gdps/15km/%02d/" % (DD, run.hour)]
BASE = [BASES[0]]

def dirurl(run, h):
    return BASE[0](run) + "%03d/" % h

def fname(run, h, var, lvl):
    return "%sT%02dZ_MSC_GDPS_%s_%s_LatLon0.15_PT%03dH.grib2" % (run.strftime("%Y%m%d"), run.hour, var, lvl, h)

def find_run():
    """the newest 00Z / 12Z run whose +240 h is out."""
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    for back in range(0, 49, 12):
        c = now - dt.timedelta(hours=back); c = c.replace(hour=c.hour - c.hour % 12)
        for b in BASES:
            try:
                r = S.head(b(c) + "240/" + fname(c, 240, "AirTemp", "AGL-2m"), timeout=30)
                if r.status_code == 200: BASE[0] = b; return c
            except Exception as e:
                log("  check", c, e)
    raise SystemExit("no complete GDPS run found")

# ── the fields: (key, Datamart variable, level) ──
# (2026-12-14, CN) precipitation: the totals since the run start ("-Accum"), not the 3 h files - those stop after about +168 h
# (the first run had no precipitation from +171 h). Each step's amount = this total - the last total; a step without the
# file gets an equal share of the next step's difference.
ACC = ["tp", "rain", "fzra", "pl", "snow"]
ACC_W = [("tpT", "Precip-Accum", "Sfc"), ("rainT", "Rain-Accum", "Sfc"), ("fzraT", "FreezingRain-Accum", "Sfc"),
         ("plT", "IcePellets-Accum", "Sfc"), ("snowT", "Snow-Accum", "Sfc")]
LEVELS = [1000, 925, 850, 700, 500, 300, 250]   # temperature / humidity / height / wind levels of the map tiles
XLEV = [970, 950, 900]                          # the low-level jet: wind and height
def wanted(h):
    W = [("t2", "AirTemp", "AGL-2m"), ("td2", "DewPoint", "AGL-2m"), ("msl", "Pressure_MSL", None), ("sp", "Pressure", "Sfc"),
         ("U10", "WindU", "AGL-10m"), ("V10", "WindV", "AGL-10m"), ("U80", "WindU", "AGL-80m"), ("V80", "WindV", "AGL-80m"),
         ("U120", "WindU", "AGL-120m"), ("V120", "WindV", "AGL-120m"), ("gust", "WindGust", "AGL-10m"),
         ("tcc", "TotalCloudCover", "Sfc"), ("cape", "CAPE", "Sfc"), ("tclw", "CloudWater", "EAtm"),
         ] + ACC_W
    for p in LEVELS:
        L = "IsbL-%04d" % p
        W += [("t%d" % p, "AirTemp", L), ("r%d" % p, "RelativeHumidity", L), ("z%d" % p, "GeopotentialHeight", L)]
        if p != 1000: W += [("U%d" % p, "WindU", L), ("V%d" % p, "WindV", L)]
    for p in XLEV:
        L = "IsbL-%04d" % p
        W += [("z%d" % p, "GeopotentialHeight", L), ("U%d" % p, "WindU", L), ("V%d" % p, "WindV", L)]
    return W

def url_of(run, h, var, lvl):
    if lvl is None:   # "Pressure_MSL": the level is part of the name
        v, l = var.split("_"); return dirurl(run, h) + fname(run, h, v, l)
    return dirurl(run, h) + fname(run, h, var, lvl)

# ── the grid: GDPS lat-lon 0.15 deg -> 0.2 deg tiles (4 nearest points, inverse distance - the same as the RDPS tiles) ──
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
    """the 0.2 deg target tiles, the interpolation weights. (GDPS winds are east / north already: a regular lat-lon grid.)"""
    from scipy.spatial import cKDTree
    t0 = time.time(); nj, ni = lat.shape
    keep = (lat >= LAT0[0] - 1) & (lat <= LAT0[1] + TILE + 1) & (lon >= LON0[0] - 1) & (lon <= LON0[1] + TILE + 1)   # only the source points near the tiles
    src = np.flatnonzero(keep.ravel())
    xyz = lambda la, lo: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)), np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))], -1)
    tree = cKDTree(xyz(lat.ravel()[src], lon.ravel()[src]))
    tiles = [(la0, lo0) for la0 in range(LAT0[0], LAT0[1], TILE) for lo0 in range(LON0[0], LON0[1], TILE)]
    la_t = np.stack([np.repeat((la0 + TILE - np.arange(TP) * RES)[:, None], TP, 1) for la0, lo0 in tiles])
    lo_t = np.stack([np.repeat((lo0 + np.arange(TP) * RES)[None, :], TP, 0) for la0, lo0 in tiles])
    d, idx = tree.query(xyz(la_t.ravel(), lo_t.ravel()), k=4)
    dk = d * 6371.0; w = 1.0 / np.maximum(dk, 0.05) ** 2; w /= w.sum(1, keepdims=True)
    G["idx"], G["w"], G["out"] = src[idx].astype(np.int64), w.astype(np.float32), dk[:, 0] > 25.0
    G["tiles"], G["shape"], G["lat"] = tiles, (len(tiles), TP, TP), la_t.astype(np.float32)
    log("grid: GDPS %d x %d -> %d tiles of %d x %d at %.1f deg, %d s" % (ni, nj, len(tiles), TP, TP, RES, time.time() - t0))

def regrid(v):
    """source field (flat) -> (tiles, TP, TP)."""
    s = v[G["idx"]]; ok = np.isfinite(s); w = np.where(ok, G["w"], 0)
    o = (np.where(ok, s, 0) * w).sum(1) / np.maximum(w.sum(1), 1e-6)
    o[G["out"] | (w.sum(1) < 0.3)] = np.nan
    return o.reshape(G["shape"]).astype(np.float32)

# ── unit conversions (by the GRIB "units" key, with a sanity check on the values) ──
def kelvin(v, u):  return v - 273.15 if (u.startswith("K") or np.nanmedian(v) > 150) else v
def hpa(v, u):     return v / 100.0 if (u.startswith("Pa") or np.nanmedian(v) > 2000) else v
def metres(v, u):  return v * 10.0 if u.lower().startswith("dam") else v
def kt(v, u):
    u = u.lower()
    if "km" in u: return v / 1.852
    if "kt" in u or "knot" in u: return v
    return v * MS2KT                                                      # m s-1
def mm(v, u):      return v * 1000.0 if u.strip() == "m" else v
def pct(v, u):     return v * 100.0 if np.nanmax(v) <= 1.01 else v

# ── map variables: as the RDPS tiles (same names, encodings), the levels GDPS keeps here ──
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
        ("fzra", "u1", 0.05, 0.0, "sqrt"), ("pl", "u1", 0.05, 0.0, "sqrt"),   # freezing rain / ice pellets in the 3 h before, mm
        ("u925", "i1", 1.0, 0.0, "lin"), ("v925", "i1", 1.0, 0.0, "lin"),
        ("u970", "i1", 1.0, 0.0, "lin"), ("v970", "i1", 1.0, 0.0, "lin"), ("z970", "i2", 1.0, 0.0, "lin"),
        ("u950", "i1", 1.0, 0.0, "lin"), ("v950", "i1", 1.0, 0.0, "lin"), ("z950", "i2", 1.0, 0.0, "lin"),
        ("u900", "i1", 1.0, 0.0, "lin"), ("v900", "i1", 1.0, 0.0, "lin"), ("z900", "i2", 1.0, 0.0, "lin")]
VARS += llj.VARS
VARS += [("av500", "i1", 0.5, 20.0, "lin")]
LLJAX = []
MISSING = {"i1": -128, "u1": 255, "i2": -32768}
LIMITS = {"i1": (-127, 127), "u1": (0, 254), "i2": (-32767, 32767)}
NPT = {"i1": "<i1", "u1": "<u1", "i2": "<i2"}

def absvort(u, v, lat, res):
    """500 hPa absolute vorticity (relative + f), 1e-5 s-1, from the wind in kt, tile by tile (as build_rdps.py)."""
    R, D = 6371000.0, math.pi / 180.0
    u = np.asarray(u, np.float64) / MS2KT; v = np.asarray(v, np.float64) / MS2KT; la = np.asarray(lat, np.float64) * D
    dvx = np.gradient(v, axis=-1); duy = -np.gradient(u, axis=-2); cs = np.cos(la)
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
    """tile arrays (tiles, TP, TP) -> one grid over the kept area, NaN where no tile."""
    H, W = int(round((LAT0[1] - LAT0[0]) / RES)) + 1, int(round((LON0[1] - LON0[0]) / RES)) + 1; out = []
    for a in arrs:
        M = np.full((H, W), np.nan, np.float32)
        for i, (la0, lo0) in enumerate(G["tiles"]):
            r0, c0 = int(round((LAT0[1] - (la0 + TILE)) / RES)), int(round((lo0 - LON0[0]) / RES))
            M[r0:r0 + TP, c0:c0 + TP] = np.where(np.isfinite(a[i]), a[i], M[r0:r0 + TP, c0:c0 + TP])
        out.append(M)
    return out

def cover(rh):
    """cloud fraction (%) of a level from its humidity (none under 80 %, full at 100 %) - GDPS gives total cover only."""
    return np.clip((np.nan_to_num(rh) - 80.0) * 5.0, 0, 100)

def main():
    run = find_run()
    rs = run.strftime("%Y-%m-%dT%H:%MZ")
    log("GDPS run", rs, "from", BASE[0](run))
    if not FORCE:
        try:
            old = requests.get(LAST, timeout=20).json().get("run")
            if old == rs:
                log("already built and uploaded (%s) - nothing to do" % old)
                open(os.environ.get("GITHUB_OUTPUT", "/dev/null"), "a").write("skip=1\n"); return
        except Exception as e:
            log("  last run not readable:", str(e)[:80])
    # the model ground height: GeopotentialHeight_Sfc at +0 if the Datamart has it, else from the surface and MSL pressure (below)
    orog = None
    try:
        b = get(url_of(run, 0, "GeopotentialHeight", "Sfc"), tries=2)
        if b: v, u = decode(b); orog = (v, u)
    except Exception as e:
        log("  ground height file:", str(e)[:80])
    elev = None; mp = None; units_seen = {}; t00 = time.time(); nbytes = 0; missing = {}
    # the totals at the step before the first one (the first step's amounts are the difference from them)
    prevT = {}; pend = []; lastF = {}; held = {}
    with ThreadPoolExecutor(8) as ex:
        for (k_, var, lvl), b in zip(ACC_W, ex.map(lambda w: get(url_of(run, STEPS[0] - 3, w[1], w[2]), tries=3), ACC_W)):
            if b is not None: v, u = decode(b); prevT[k_] = regrid(mm(v, u))
    log("precipitation totals at +%d h: %s" % (STEPS[0] - 3, sorted(prevT)))
    def fetch(h):
        out = {}
        jobs = [(k, url_of(run, h, var, lvl)) for k, var, lvl in wanted(h)] + ([("WS10", url_of(run, h, "WindSpeed", "AGL-10m")), ("WD10", url_of(run, h, "WindDir", "AGL-10m"))] if h == STEPS[1] else [])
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
            mp = {n: np.full((NS,) + G["shape"], MISSING[t], NPT[t]) for n, t, *_ in VARS}
        miss = [key for key, *_ in wanted(h) if key not in F]
        if miss: missing[h] = miss
        # (2026-12-14) a field missing at this step (after +144 h some come every 6 h only): the step before's value
        for key in miss:
            if key in lastF and not key.endswith("T"): F[key] = lastF[key]; held[key] = held.get(key, 0) + 1
        lastF = {key: val for key, val in F.items() if not key.endswith("T")}
        R = lambda key, conv=None: (regrid(conv(*F[key]) if conv else F[key][0]) if key in F else np.full(G["shape"], np.nan, np.float32))
        def wind(Ukey, Vkey):
            if Ukey not in F or Vkey not in F: n = np.full(G["shape"], np.nan, np.float32); return n, n
            (U, uu), (V, _) = F[Ukey], F[Vkey]
            return regrid(kt(U, uu)), regrid(kt(V, uu))
        f = {}
        f["t2"], f["td2"], f["msl"], f["sp"] = R("t2", kelvin), R("td2", kelvin), R("msl", hpa), R("sp", hpa)
        f["td2"] = np.minimum(f["td2"], f["t2"])
        if elev is None:
            if orog is not None:
                elev = np.nan_to_num(regrid(metres(*orog)))
                if np.nanmax(elev) < 600: elev = elev * 10.0   # decametres
                log("ground height from GeopotentialHeight_Sfc: max %.0f m (Rockies should be 2000-3500 m)" % np.nanmax(elev))
            else:   # hypsometric: z = Rd Tm / g ln(msl / sp), Tm = the mean of the air column below the ground (from the 2 m temperature, 6.5 K/km)
                z = np.zeros(G["shape"], np.float32)
                for _ in range(3):
                    Tm = f["t2"] + 273.15 + 0.0065 * z / 2
                    z = 287.05 * Tm / 9.80665 * np.log(np.maximum(f["msl"], 1) / np.maximum(f["sp"], 1))
                elev = np.clip(np.nan_to_num(z), -100, 6000).astype(np.float32)
                log("ground height from the surface / MSL pressure: max %.0f m (Rockies should be 2000-3500 m)" % np.nanmax(elev))
        f["u10"], f["v10"] = wind("U10", "V10")
        u80, v80 = wind("U80", "V80"); u120, v120 = wind("U120", "V120"); f["u100"], f["v100"] = (u80 + u120) / 2, (v80 + v120) / 2
        f["gust"] = R("gust", kt); f["tcc"] = R("tcc", pct); f["cape"] = R("cape"); f["tclw"] = R("tclw")
        # (2026-12-15, CN) no-CAPE points come as missing: 0 J/kg wherever the model has data (wx.html then draws the CAPE line)
        f["cape"] = np.where(np.isfinite(f["cape"]), np.maximum(f["cape"], 0), np.where(np.isfinite(f["t2"]), 0.0, np.nan)).astype(np.float32)
        for p in LEVELS:
            f["t%d" % p], f["r%d" % p], f["z%d" % p] = R("t%d" % p, kelvin), np.clip(R("r%d" % p), 0, 100), R("z%d" % p, metres)
            if p != 1000: f["u%d" % p], f["v%d" % p] = wind("U%d" % p, "V%d" % p)
        for p in XLEV:
            f["z%d" % p] = R("z%d" % p, metres); f["u%d" % p], f["v%d" % p] = wind("U%d" % p, "V%d" % p)
        if np.nanmedian(f["z500"]) < 1000:   # decametres
            if k == 0: log("  heights look like decametres (z500 median %.0f) - x10" % np.nanmedian(f["z500"]))
            for p in LEVELS + XLEV: f["z%d" % p] = f["z%d" % p] * 10.0
        # amounts since the last step: total now - total then (a step without the totals: shared out at the next one)
        if "tpT" in F:
            cur = {key: R(key, mm) for key, *_ in ACC_W if key in F}; share = 1.0 / (len(pend) + 1)
            for a in ACC: f[a] = np.maximum(0, cur[a + "T"] - prevT[a + "T"]) * share if (a + "T") in cur and (a + "T") in prevT else (np.full(G["shape"], np.nan, np.float32) if a == "tp" else np.zeros(G["shape"], np.float32))
            for a in ACC: prevT[a + "T"] = cur.get(a + "T", prevT.get(a + "T"))
            fill = pend; pend = []
        else:
            for a in ACC: f[a] = np.full(G["shape"], np.nan, np.float32)
            fill = []; pend.append(k)
        # snowfall as water: what is not rain, freezing rain or ice pellets (the Datamart "Snow" may be depth, not water)
        f["sf"] = np.maximum(0, f["tp"] - np.nan_to_num(f["rain"]) - np.nan_to_num(f["fzra"]) - np.nan_to_num(f["pl"]))
        for kk in fill:   # the steps that had no totals get the same share
            for n in ("tp", "sf", "fzra", "pl"):
                t_, sc, off, tr = next(v[1:] for v in VARS if v[0] == n); mp[n][kk] = pack(t_, sc, off, tr, f[n])
        # cloud layers from the humidity (the levels above the ground): low 1000-850 hPa, mid 700-500, high 300-250
        def cov(levs):
            c = np.zeros(G["shape"], np.float32)
            for p in levs: c = np.maximum(c, np.where(np.nan_to_num(f["z%d" % p]) > elev + 50, cover(f["r%d" % p]), 0))
            return c
        f["lcc"], f["mcc"], f["hcc"] = cov([1000, 925, 850]), cov([700, 500]), cov([300, 250])
        if np.isfinite(f["tcc"]).any():
            f["lcc"], f["mcc"], f["hcc"] = [np.minimum(c, np.nan_to_num(f["tcc"], nan=100)) for c in (f["lcc"], f["mcc"], f["hcc"])]
        f["vis"] = vis_sm(f["t2"], f["td2"], np.hypot(f["u10"], f["v10"]), f["tp"], f["sf"])
        f["vis"] = np.where(np.isfinite(f["t2"]), f["vis"], np.nan)
        try:   # the low-level jet: 100 m, 970 / 950 / 925 / 900 / 850 / 700 hPa
            lev = {p: {"u": f["u%d" % p], "v": f["v%d" % p], "z": f["z%d" % p]} for p in (970, 950, 925, 900, 850, 700)}
            lev[1000] = {"z": f["z1000"]}; lev[925]["t"] = f["t925"]; lev[850]["t"] = f["t850"]
            f.update(llj.fields(f["u10"], f["v10"], f["u100"], f["v100"], elev, f["t2"], lev))
            LLJAX.append(llj.axes(*mosaic(np.hypot(f["llju"], f["lljv"]), f["llju"], f["lljv"]), float(LAT0[1]), float(LON0[0]), RES, wrap=False, max_n=40))
        except Exception as e:
            log("  +%d h low-level jet failed: %s" % (h, e))
            for n in llj.NAMES: f[n] = np.full(G["shape"], np.nan, np.float32)
            LLJAX.append([])
        f["av500"] = absvort(f["u500"], f["v500"], G["lat"], RES)
        for n, t, sc, off, tr in VARS: mp[n][k] = pack(t, sc, off, tr, f[n])
        if k in (0, 1) or h % 24 == 0:
            log("+%03d h: %d files, t2 %.1f..%.1f C, msl %.0f..%.0f hPa, wind10 max %.0f kt, z500 %.0f..%.0f m, tp max %.1f mm, cape max %.0f, tcc mean %.0f %%" % (
                h, len(raw), np.nanmin(f["t2"]), np.nanmax(f["t2"]), np.nanmin(f["msl"]), np.nanmax(f["msl"]), np.nanmax(np.hypot(f["u10"], f["v10"])),
                np.nanmin(f["z500"]), np.nanmax(f["z500"]), np.nanmax(f["tp"]), np.nanmax(f["cape"]), np.nanmean(f["tcc"])))
        if k == 1:
            log("units seen:", json.dumps(units_seen))
            if "WS10" in F and "WD10" in F and "U10" in F:   # wind check: our u / v against the Datamart's own speed / direction at 10 m
                e, n = F["U10"][0], F["V10"][0]; ws, wd = F["WS10"][0], F["WD10"][0]; m = np.isfinite(ws) & (ws > 3) & np.isfinite(e)
                mydir = (np.degrees(np.arctan2(-e, -n)) + 360) % 360; d = np.abs((mydir - wd + 540) % 360 - 180)[m]
                log("wind check (10 m): direction difference median %.1f deg, 95%% %.1f deg" % (np.median(d), np.percentile(d, 95)))
        del raw, F
    pool.shutdown()
    log("downloaded %.0f MB in %d s" % (nbytes / 1e6, time.time() - t00))
    if missing: log("missing files:", json.dumps({str(h): m for h, m in list(missing.items())[:6]}), "(%d steps with gaps)" % len(missing))
    if held: log("filled from the step before (missing at that step):", json.dumps(held))
    if pend: log("no precipitation totals at the last %d steps" % len(pend))
    write(run, elev, mp)

def write(run, elev, mp):
    tiles = G["tiles"]; rs = run.strftime("%Y-%m-%dT%H:%MZ"); made = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    elev_p = np.clip(np.round(elev), -500, 9000).astype("<i2")
    ATTR = "Contains information from Environment and Climate Change Canada (MSC open data, GDPS)."
    vdesc = lambda V: [{"name": n, "type": t, "scale": sc, "offset": off, "tr": tr, "missing": MISSING[t]} for n, t, sc, off, tr in V]
    d = os.path.join(OUT, "gdps"); os.makedirs(d + "/t", exist_ok=True); tot = 0
    for i, (la0, lo0) in enumerate(tiles):
        hdr = json.dumps({"lat0": la0, "lon0": lo0, "n": TP, "res": RES}).encode()
        b = gzip.compress(struct.pack("<4sI", b"APWX", len(hdr)) + hdr + b"".join([np.ascontiguousarray(mp[n][:, i]).tobytes() for n, *_ in VARS] + [np.ascontiguousarray(elev_p[i]).tobytes()]), 6)
        open("%s/t/%d_%d.bin" % (d, la0, lo0), "wb").write(b); tot += len(b)
    meta = {"model": "GDPS", "source": "Environment and Climate Change Canada GDPS 15 km (MSC Datamart), on a 0.2 deg grid, 30-80 N / 170-50 W; low / mid / high cloud from the humidity at the levels, visibility estimated (vis_rules.py)",
            "attribution": ATTR, "vis": "estimated", "run": rs, "made": made, "steps": STEPS, "tile": TILE, "res": RES, "n": TP, "hasElev": True,
            "tiles": ["%d_%d" % t for t in tiles], "vars": vdesc(VARS),
            "order": "per variable: [step][row from north][col from west]; then elevation int16 [row][col]"}
    if len(LLJAX) == len(STEPS):
        meta["llj"] = "llj.json"
        json.dump({"run": rs, "made": made, "steps": STEPS, "axes": LLJAX,
                   "note": "low-level jet core lines (llj.py): per step a list of {k: core speed kt, p: [lat, lon, ...] upstream to downstream}"}, open(d + "/llj.json", "w"), separators=(",", ":"))
    json.dump(meta, open(d + "/meta.json", "w"))
    log("tiles: %d (%.0f MB)" % (len(tiles), tot / 1e6))
    open(os.environ.get("GITHUB_OUTPUT", "/dev/null"), "a").write("skip=0\nrun=%s\n" % rs)

if __name__ == "__main__":
    main()
