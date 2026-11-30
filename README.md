# rdps-tiles

Canada's **RDPS** (Regional Deterministic Prediction System, 10 km, Environment and Climate Change Canada) turned into
small map tiles for [orangecore.net/met/wxchart1](https://orangecore.net/met/wxchart1/) and for Airplot's ECMWF / RDPS
switch (wx.html, wxmap.html, the tephigram).

- `build_rdps.py` - downloads the newest run from the MSC Datamart, puts it on a 0.1° grid, writes the tiles
- `icing_turb.py`, `vis_rules.py` - model icing / turbulence / freezing level and visibility rules (copies of Airplot's)
- `upload_r2.py` - uploads to Cloudflare R2 (bucket `rdps`)
- `.github/workflows/rdps.yml` - runs it after every RDPS run (00 / 06 / 12 / 18Z)

Output: `https://rdps.orangecore.net/wx/meta.json` (map tiles, icing / turbulence) and
`https://rdps.orangecore.net/wxp/meta.json` (tephigram profiles), +0 to +84 h every 3 h.

Data: Contains information from Environment and Climate Change Canada (MSC open data), Open Government Licence - Canada.
