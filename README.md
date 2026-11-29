# G-AIRMET Polygon Generator

Generates G-AIRMET-style hazard polygons (starting with IFR ceiling/visibility
and Mountain Obscuration) as GeoJSON, derived from NOAA's National Blend of
Models (NBM) probabilistic guidance. Intended eventually to feed both a
web map and (longer-term) an N-AWIPS-compatible workflow.

Reference: NWS Instruction 10-811, *En Route Forecasts and Advisories*
(defines official G-AIRMET criteria this project is trying to approximate).

**[docs/METHODS.md](docs/METHODS.md)** covers how the polygons are actually
produced and why — the label-grid polygonizer and its no-overlap guarantee,
the ARTCC gate, the terrain gates and the water-corrected baseline, the
raster closing, the pixel/lon-lat convention, and the export checks. This
file covers running and deploying.

## Status

Currently working:

- [x] `pipeline/polygons.py` — hazard-agnostic grid → polygon → GeoJSON core
- [x] Web app (`webapp/`) — FastAPI backend + Leaflet frontend, dark
      aviation-console theme, layer toggles
- [x] State boundary reference layer (`data/boundaries/us_states.json` —
      real Census-derived data)
- [x] ARTCC boundary reference layer (`data/boundaries/artcc.json` — real
      20-facility CONUS ARTCC boundaries)
- [x] Real NBM fetching (`pipeline/fetch_nbm.py`) — byte-range `.idx`-based
      fetch, deliberately not using `herbie-data` for the actual fetch (see
      that file's docstring for the internal timezone bug we hit and
      couldn't resolve)
- [x] Reprojection (`pipeline/regrid.py`) — NBM's native curvilinear grid
      resampled onto a regular lon/lat grid; also fixes NBM's 0-360
      longitude convention to the -180/180 convention GeoJSON expects
      (found and fixed after seeing real output shifted 360° — see git
      history if curious)
- [x] **IFR hazard definition** (`pipeline/hazards/ifr.py`) — real,
      validated against live NBM data: ceiling<1000ft and visibility<3SM
      probability fields identified from an actual NBM inventory, combined
      via max(), forecaster-adjustable threshold (default 50%)
- [x] **Forecaster-drawn-look post-processing** — raw NBM resolution
      (~2.5km) produces far more detail than a real G-AIRMET forecaster
      draws by hand: lots of tiny separate polygons and jagged edges, not
      the straight-segment, sharp-vertex look of an actual forecaster-drawn
      product. Contour close to native resolution first (preserves real
      sharp features, e.g. a West Coast marine layer's coastal cutoff),
      then merge nearby polygons (`pipeline/polygons.py`, forecaster-
      adjustable radius, default 50nm) — a polygon-level union, not a
      grid-level blur; an earlier grid-blur version inflated isolated
      hazard areas into literal circles (caught by comparing real output
      against an actual G-AIRMET graphic), which polygon-level merging
      avoids since an isolated shape with nothing nearby comes back out
      close to its original form. True geodesic area filtering (default
      matches AIRMET/G-AIRMET's historical 3,000 sq mi "widespread"
      criterion, applied after merging) plus mitre-jointed boundary
      smoothing and a generous simplify pass — sharp corners, not rounded
- [x] **Production driver** (`pipeline/generate_latest_ifr.py`) — finds the
      most recent NBM cycle aligned to G-AIRMET's REAL issuance schedule
      (03/09/15/21Z), then SHIFTS FORWARD one 6-hour G-AIRMET interval to
      produce the UPCOMING cycle from data that already exists, matching
      real forecaster workflow (once 09Z's NBM run posts, you're
      preparing the 15Z product from it, not another 09Z one — the tool
      now advances the same way: after 09Z it serves 15Z, after 15Z it
      serves 21Z). Concretely, requested hour F00 maps to NBM forecast
      hour 6 from the cycle found, F03 to NBM hour 9, and so on — which
      also incidentally eliminates the old F000-doesn't-exist-in-NBM
      problem entirely, since the earliest NBM hour ever requested is
      now 6. The manifest's `model_cycle` reflects the G-AIRMET label
      (e.g. 15Z); a separate `nbm_source_cycle` field (also shown in the
      UI as "NBM SRC") records which underlying NBM run actually fed it
      (e.g. 09Z), for provenance. Also caches each snapshot's
      prepared probability grid (uint8-quantized, ~70x smaller than naive
      float32 storage) so parameters can be re-applied later without
      re-fetching from NBM.
- [x] **Scheduled generation** (`.github/workflows/generate_ifr.yml`) —
      runs every 6 hours, triggered by a Railway cron service that POSTs
      a `workflow_dispatch` at +1:20 after each synoptic hour, timed to NBM's arrival
      (`scripts/dispatch_workflows.py`, [setup](RAILWAY_DISPATCH.md)).
      GitHub delays `schedule:` runs by 2–4.5 hours and the delay is
      growing, so the trigger lives off-platform. If the dispatch fails,
      a second Railway service dispatches again at +2:30, and one
      `schedule:` entry per hazard at +3:37 is the last resort
      ([METHODS §8.9](docs/METHODS.md)). Each run checks whether the
      package it would build is newer than what is already published
      *before* installing anything, waiting for anything, or fetching any
      data — so a run with nothing to do ends in seconds — then polls the
      NBM `.idx` every 5 minutes for up to an hour until its cycle
      appears. Then it force-pushes `ifr_f00.geojson` through
      `ifr_f12.geojson`, their cached `*_grid.npz` grids, and
      `ifr_manifest.json` to the **`data-ifr`** branch (Mountain
      Obscuration publishes the same way to **`data-mtnobsc`**). Nothing
      lands on `main`, so data updates no longer redeploy Railway — the
      running app picks them up on its own (see "How artifacts reach the
      deployed app" below)
- [x] Web app serves real data with a full forecast-hour selector
      (`/api/hazards/ifr/manifest`, `/api/hazards/ifr/{fxx}`) — the map
      viewer's top-left panel lets you switch between F00/F03/F06/F09/F12
      without reloading the page, with graceful fallback to demo data if
      the pipeline hasn't produced output yet
- [x] **Live parameter adjustment** (`/api/hazards/ifr/{fxx}/recompute`) —
      stepper controls in the map viewer let you adjust threshold/neighborhood-
      radius/min-area and see results in about a second, by re-running
      just the cheap threshold→merge→filter→smooth steps
      (`pipeline.hazards.ifr.polygonize_ifr_grid`) against the cached
      grid — no NBM access, no heavy GRIB2 parsing. This is also why
      Railway's `requirements.txt` grew a few lightweight libraries
      (numpy/scipy/shapely/scikit-image/pyproj/geojson) — still never
      the heavy cfgrib/eccodes/xarray stack, which stays pipeline-only
      (see `requirements-pipeline.txt`).
- [x] **Simple XML export** (`pipeline/export_xml.py`, `?format=xml` on
      both `/api/hazards/ifr/{fxx}` and its `/recompute` variant) — for
      handing polygons off to N-AWIPS conversion tooling as a "first
      guess" draft. Deliberately NOT the official NWS USWX/GML/AIXM
      standard (a much heavier lift involving formal geometry/
      observation encoding) — N-AWIPS' own existing software handles
      that downstream from a simpler draft. One `<Polygon>` element per
      hazard polygon (with `<Interior>` sub-elements for holes),
      metadata as root attributes. Confirmed against real pipeline
      output that some polygons genuinely come out as GeoJSON
      `MultiPolygon`s (not just simple `Polygon`s) — most likely
      `smooth_polygon_boundary()`'s buffer operations occasionally
      pinching a thin-necked shape into two pieces — so the converter
      splits those into separate `<Polygon>` elements rather than
      assuming every feature is already simple.
- [x] **PGEN feature tracking** (`pipeline/tag_tracking.py`) — the `tag`
      on each `Gfa` element links F00/F03/F06/F09/F12 into one evolving
      hazard, which is what NMAP2 draws through time and what the BUFR
      smear is built from. A polygon inherits the tag of a previous-hour
      polygon it intersects (any contact, edge-touching included); a
      split gives every child the parent's tag, a merge takes the lowest
      parent tag, anything touching nothing takes the next unused
      integer, and ended numbers are never reused. Rules and decisions
      are from the AWC snapshot/tagging training doc — see
      [METHODS §6](docs/METHODS.md). Replaces unique-sequential tags,
      which could not express "same hazard, three hours later" at all.
- [x] **Ceiling vs. visibility cause attribution** — each polygon
      carries a `cause` property ("CIG", "VIS", or "CIG/VIS"), matching
      how real forecaster-drawn G-AIRMET graphics annotate what's
      actually driving an IFR area rather than drawing an unlabeled
      blob. Required keeping ceiling and visibility probability grids
      SEPARATE all the way through polygon generation (previously
      combined via `max()` and discarded early) — see
      `pipeline.hazards.ifr._determine_cause`, which rasterizes each
      final polygon back onto the original grids using
      `skimage.draw.polygon()` to check which one(s) actually crossed
      threshold within that polygon's footprint.
- [x] **Weather-type attribution (PCPN/BR/FG)** — polygons whose cause
      includes VIS additionally carry a `weather_type` property. This is
      a deliberately custom heuristic, NOT NDFD's or NBM's own
      categorical "Predominant Weather" grid — both use an identical,
      genuinely complex GRIB2 "Local Use Section" encoding (confirmed
      directly: NBM's own docs use the same wording as NDFD's) that
      would have required a fragile new dependency chain (`grib2io` →
      `libg2c` → `gfortran` → `iplib`, confirmed to fail to build
      cleanly without real effort — see git history for the full
      investigation). Instead, built from three simple NBM probability
      fields already accessible through the existing fetch pipeline:
      measurable precipitation (`APCP:...:prob >0.254`, using the
      RECENT 1-hour accumulation window specifically, not the
      cumulative one, so it reflects "is it precipitating right now"
      rather than "did it rain at some point since the model run
      started"), visibility < 3SM (already fetched for cause
      attribution), and a new visibility < 1SM field for fog (v2 tags
      FG by the ratio P(<1SM) ≥ 0.5 × P(<3SM), not by threshold, and
      splits areas by attribute group and absolute area — see
      docs/METHODS.md §2.1–2.2). HZ/FU/
      BLSN are deliberately not covered — per confirmed AWC practice,
      rare enough to add manually within NMAP when finalizing a
      first-guess draft.
      Two AWC labeling conventions confirmed directly (not assumed)
      before building this: BR is a catch-all, always included
      alongside more specific descriptors when visibility crosses the
      3SM threshold at all (never replaced by FG — a foggy area shows
      "BR/FG", not just "FG"); and where PCPN and FG conditions
      genuinely overlap in the same location, PCPN wins (precipitation
      is the more likely actual cause of reduced visibility when it's
      genuinely occurring there).
      **Geographic splitting by cause**: rather than one merged "is
      this IFR" polygon set with a multi-tag label bolted on afterward,
      polygons are generated from THREE INDEPENDENT layers (CIG, PCPN,
      and visibility-non-precip), each fed real (not boolean-flattened)
      probability values so marching squares still produces genuine
      sub-pixel-accurate contours. This means precip-driven and
      fog-driven visibility restriction areas come out as genuinely
      separate polygon shapes when they're geographically distinct —
      confirmed directly with a test asserting exactly 2 separate
      polygons (not one merged blob) for two far-apart regions. One real
      bug caught during testing: ceiling and visibility restrictions
      coinciding (e.g. a stratus deck) is common, not rare, and an
      earlier version of the layer logic generated a redundant,
      perfectly-overlapping duplicate polygon in that case (one from the
      CIG layer, one from the visibility layer) — fixed by excluding
      visibility-affected cells from the CIG layer specifically (cause
      attribution still correctly shows "CIG/VIS" there regardless of
      which layer produced the polygon's shape). `pipeline.polygons.
      save_grid_cache`/`load_grid_cache` were generalized from a single
      array to a dict of named grids to support all of this — both the
      scheduled pipeline and the web app's live-recompute endpoint need
      all four grids (ceiling, visibility×2 thresholds, precipitation),
      not just a combined max. Benchmarked at under 1 second on
      realistic full-CONUS-scale data despite running the full merge/
      filter/smooth pipeline three times instead of once — still within
      the range where an APPLY in the adjustment UI feels immediate.
- [x] **"Generate" button** in the ADJUST panel — downloads both
      GeoJSON and XML for whatever is applied in the adjustor, not just
      the default scheduled version. Client-side only (fetches from the
      same `/recompute` endpoint APPLY already uses); nothing is
      saved server-side.
- [x] **Raster-to-vector polygonization uses scikit-image, not rasterio** —
      rasterio bundles GDAL, which broke Railway deployment
      (`ImportError: libexpat.so.1`) since GDAL dynamically links
      against system libraries not guaranteed to exist on every
      deployment target. A `nixpacks.toml` fix targeting that specific
      library did NOT resolve it. `skimage.measure.find_contours()` has
      zero system dependencies and benchmarked faster besides — see
      `pipeline/polygons.py`'s module docstring for the full story,
      including how hole detection works without rasterio's built-in
      handling for it.
- [ ] Terrain/DEM sourcing for Mountain Obscuration
- [ ] Mountain Obscuration hazard definition (`pipeline/hazards/mtn_obsc.py`)
- [x] **Dependencies are locked.** One generated `requirements.lock`, for
      Python 3.12 (`.python-version`), constrains every install: CI, the
      pipeline and terrain workflows, and Railway. Versions move only in a
      deliberate upgrade PR — see "Requirements files and the lock" below.
      (Before this, each installed whatever was newest that day;
      starlette 1.10.0 turned CI red on code nobody had changed.)

## Running the web app locally

```bash
pip install -r requirements.txt
uvicorn webapp.main:app --reload --port 8000
```

Then open http://localhost:8000 in a real browser.

## Running the data pipeline locally

```bash
pip install -r requirements-pipeline.txt
python3 pipeline/generate_latest_ifr.py
```

Writes `output/ifr_f00.geojson` through `ifr_f12.geojson` (one per real
G-AIRMET valid-time offset) plus `output/ifr_manifest.json` describing
them. Requires real internet access to NOAA's servers (won't work from a
sandboxed dev environment without egress).

`output/` is gitignored now (see "How artifacts reach the deployed app"),
so these stay local and are never committed — but the web app still reads
them from there in preference to anything it fetched from the data
branches, so a local run shows up in the local map as usual.

## Forecaster-adjustable parameters

All three can be overridden per-run via the "Run workflow" button on the
Actions tab (`generate_ifr.yml`), without editing any code:

| Parameter | Default | What it controls |
|---|---|---|
| `threshold_pct` | 50% | Probability above which a grid cell counts as hazard |
| `neighborhood_radius_nm` | 50 nm | Real-world radius used to pull nearby smaller hazard areas into larger ones. Applied to the raster, not to finished polygons, and every gate is re-applied afterwards — so for MTN OBSC it can no longer bridge across water or non-mountainous ground ([METHODS §4.4](docs/METHODS.md)) |
| `min_area_sq_mi` | 3,000 sq mi | Minimum true geodesic polygon area (matches AIRMET/G-AIRMET's historical "widespread" criterion) |

## Boundary reference layers

| File | Layer | Role |
|---|---|---|
| `us_states.json` | STATE BOUNDARIES | Reference, and the land/water gate for MTN OBSC |
| `artcc.json` | ARTCC BOUNDARIES | Reference **only** since the AOR change; it was the area-of-responsibility gate before |
| `conus_aor.json` | — (not drawn) | The area-of-responsibility gate for every hazard: the U.S. domestic FIR. See [METHODS §3](docs/METHODS.md) |
| `legacy_mtnobsc.json` | LEGACY MTN OBSC | Reference **only** — never a gate. See [`LEGACY_MTNOBSC.md`](data/boundaries/LEGACY_MTNOBSC.md) |

`data/boundaries/artcc.json` — 20 domestic CONUS ARTCC polygons, each with
a `name` property (e.g. `ZTL` for Atlanta Center). Sourced from the
project owner's own `model-viewer` repo rather than FAA's ArcGIS Hub
(which requires their web UI or an authenticated API export, neither
reachable from a sandboxed dev environment during initial development).

`data/boundaries/conus_aor.json` — the U.S. domestic FIR, built by
`scripts/build_aor_boundary.py` from the FAA ADDS Airspace Boundary file
and Natural Earth admin-0 countries (both public domain, neither
committed). The rule, the Mexico decision and the known gaps are in
[METHODS §3](docs/METHODS.md).

The legacy MTN OBSC layer is off by default and exists so a forecaster can
compare derived areas against the pre-automation ones during calibration.
Terrain-derived areas outside it are not assumed wrong — the legacy areas
are broad-brush because the resolution to do better never existed.

## How artifacts reach the deployed app

Generated output is **not** in `main` and not part of a deploy. Each
hazard workflow force-pushes its own artifacts to its own data branch,
and the running web app fetches them over HTTP.

| | |
|---|---|
| IFR artifacts | `data-ifr` branch, files at the branch root |
| Mountain Obscuration artifacts | `data-mtnobsc` branch, files at the branch root |
| Manifest URL the app polls | `https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{hazard}_manifest.json` |
| Poll interval | every 5 minutes, plus once at startup |

`webapp/artifacts.py` compares each manifest's `model_cycle` against
what's loaded, downloads that hazard's set when it changes, and swaps it
in by directory rename so a request never sees half a cycle. The initial
download runs on a background thread — startup and Railway's health check
never wait on it — and a failed refresh keeps serving the last good
cycle. `/api/data/status` reports what's loaded, where it came from, and
why the last refresh failed if it did.

This replaced committing `output/` back to `main` 8x/day. `.npz` files
don't delta-compress, so every run stored full fresh copies; `main`
reached 2.2 GB against a 23.5 MB working tree, and Railway began failing
at its "Snapshot code" step because the clone timed out. The data
branches are rebuilt from scratch each run (`git init` in a scratch
directory, then a force-push), so they are permanently one commit deep
and never grow.

Because that push is a force-push, it is guarded so a branch's cycle can
only move forward: the publish step reads the branch's current manifest
first and skips the push (cleanly, exit 0) if it already holds a
`model_cycle` newer than or equal to the one being published. That covers
what each workflow's `concurrency:` group can't — re-running an *old*
workflow run from the Actions tab, which republishes that run's original
artifacts and would otherwise walk the live site backwards. See
`.github/scripts/should_publish_cycle.py`.

### Configuration

All defaults are sensible; override via environment variables on the
deployment if you fork the repo or rename a branch.

| Variable | Default | Purpose |
|---|---|---|
| `ARTIFACT_REPO_OWNER` | `scottaminnick` | Owner of the repo holding the data branches |
| `ARTIFACT_REPO_NAME` | `gairmet-polygons` | Repo holding the data branches |
| `ARTIFACT_BRANCH_IFR` | `data-ifr` | Branch IFR artifacts are published to |
| `ARTIFACT_BRANCH_MTN_OBSC` | `data-mtnobsc` | Branch Mountain Obscuration artifacts are published to |
| `ARTIFACT_REFRESH_SECONDS` | `300` | How often to poll each manifest |
| `ARTIFACT_CACHE_DIR` | `.artifact-cache/` | Where downloads are cached (ephemeral; re-downloaded on restart) |
| `ARTIFACT_HTTP_TIMEOUT_SECONDS` | `60` | Per-request timeout |
| `ARTIFACT_FETCH_ENABLED` | `1` | Set to `0` to never touch the network (offline work) |

Locally, none of this normally matters: if `output/` already holds a
hazard's manifest from your own pipeline run, the app serves **that**
hazard entirely from `output/` and skips fetching it. Run the pipeline,
run the app, see your own output — exactly as before.

## Deploying to Railway

Point a Railway project at this GitHub repo; it auto-detects the
`Procfile` and `requirements.txt` (the lightweight web-app-only one —
Railway never installs the heavy pipeline dependencies, see
`requirements-pipeline.txt` vs `requirements.txt` below). Deploys are now
triggered only by real code changes on `main`; fresh forecast data
arrives at runtime instead, within 5 minutes of the pipeline publishing
it, with no redeploy.

## Requirements files and the lock

Four **human-edited** inputs name what each environment needs, and one
**generated** lock decides the exact versions:

| File | Edited by | Installed by |
|---|---|---|
| `requirements.txt` | people | Railway (web app and dispatchers), CI |
| `requirements-dev.txt` | people | CI, on top of `requirements.txt` (pytest, pyyaml) |
| `requirements-pipeline.txt` | people | the generate workflows, the live IFR test |
| `requirements-terrain.txt` | people | the terrain fetch and radius-sweep workflows |
| `requirements.lock` | `scripts/lock_requirements.py` only | nobody directly: each input starts with `-c requirements.lock` |
| `.python-version` | people | `actions/setup-python` (every workflow) and Railpack |

The `-c requirements.lock` line makes every `pip install -r <input>`
install the locked version of everything it pulls in, without installing
anything the input doesn't ask for, so each set stays as light as before.
After installing, every workflow and the Railway build run
`python3 scripts/lock_requirements.py --check-installed`, which fails if
anything installed is not the locked version, was never locked, or if
Python is not the version in `.python-version`. `railpack.json` copies the
lock into Railpack's install step, because Railpack otherwise copies
`requirements.txt` alone.

**Adding a package:** add its name to the right input, run
`python3 scripts/lock_requirements.py` (needs
[uv](https://docs.astral.sh/uv/)), and commit both. Existing pins don't
move. `tests/test_dependency_lock.py` fails if an input names a package
the lock doesn't cover.

**Upgrading, deliberately:** one PR that runs
`python3 scripts/lock_requirements.py --upgrade` (or
`--upgrade-package <name>` for one) and commits the regenerated lock. CI
then runs the full suite against the new versions, and merging it is the
upgrade. To move Python, change `.python-version` and `PYTHON_VERSION` in
the script, then re-lock with `--upgrade`, in the same kind of PR.

**No hashes in the lock.** pip treats hashes in a constraints file as
hash-checking mode for the whole install, which then rejects the unpinned
names in the human files. The lock pins exact versions; that is what makes
the installs reproducible.

### Why there are separate requirements sets

- `requirements.txt` — `fastapi` + `uvicorn` plus a handful of
  lightweight geospatial libraries (`numpy`, `scipy`, `shapely`,
  `scikit-image`, `pyproj`, `geojson`) needed for live parameter
  adjustment (re-processing an already-cached grid — see
  `polygonize_ifr_grid`). What Railway installs to run the web app.
  Still deliberately excludes the heavy GRIB2 stack below — the web app
  never fetches from NBM directly, it only reads/reprocesses what's
  already on disk. The runtime artifact fetcher
  (`webapp/artifacts.py`) adds nothing here on purpose: it uses stdlib
  `urllib` rather than `requests`/`httpx`, so the deployed dependency
  set is unchanged.
- `requirements-pipeline.txt` — the heavy stuff (`cfgrib`, `eccodes`,
  `xarray`, `herbie-data`, `requests`, etc.) needed to actually fetch and
  parse NBM grib2 data from NOAA. Only installed by GitHub Actions
  workflows, never by Railway.

## Why the code is split this way

`pipeline/polygons.py` deliberately knows NOTHING about NBM, grib2, or
aviation weather — it just converts "a grid of numbers + a threshold" into
polygons. That means:

- It's fully unit-testable with fake data (see `tests/`), no NOAA access
  needed.
- Adding a new hazard later is just "write a new grid + call this module."
- The one-time reprojection/regridding of NBM's native Lambert Conformal
  Conic grid onto a plain lon/lat grid lives elsewhere (`pipeline/regrid.py`),
  keeping this module simple.

## Development

```bash
pip install -r requirements-pipeline.txt
python3 -m pytest tests/ -v
python3 tests/demo_visualize.py   # produces docs/images/polygon_extraction_demo.png + data/sample/demo_ifr_polygons.geojson
```

## Getting this onto GitHub (historical -- already done for this repo)

For reference, if you're ever starting a similar project from scratch:

1. Create a new **empty** repo on github.com (no README/gitignore — we
   already have our own), e.g. `gairmet-polygons`.
2. From this folder:

   ```bash
   git init
   git add .
   git commit -m "Initial commit: core polygon-generation module + tests"
   git branch -M main
   git remote add origin https://github.com/<your-username>/gairmet-polygons.git
   git push -u origin main
   ```
