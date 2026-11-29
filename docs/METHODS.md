# Methods

How the polygons are actually produced, and why each step is the way it is.
The README covers running and deploying this; everything here is about the
algorithms and the decisions behind them.

Each section names the code that implements it, so this stays checkable
rather than becoming a parallel account that drifts.

---

## 1. Shape of the pipeline

Both hazards split into an **expensive, data-dependent phase** and a
**cheap, data-independent phase**:

| Phase | IFR | MTN OBSC | Needs |
|---|---|---|---|
| Prepare | `prepare_ifr_grid()` | `prepare_mtn_obsc_grid()` | NBM fetch, cfgrib/xarray, network |
| Polygonize | `polygonize_ifr_grid_active()` | `polygonize_mtn_obsc_grid()` | numpy/shapely/scipy only |

The split exists so the web app can re-run the second phase live against a
cached grid while a forecaster drags a slider, without re-fetching from NBM.
It is also why `pipeline/hazards/ifr.py` defers its `xarray` import into the
function that needs it: the deployed app imports the module for the cheap
phase and does not have the GRIB2 stack installed.

The three forecaster-adjustable parameters — `threshold_pct`,
`neighborhood_radius_nm`, `min_area_sq_mi` — are all applied in the cheap
phase, which is what makes them adjustable at all.

**What is published is polygonized from the cache, read back.** The cache
stores probabilities rounded to whole percent, and the web app recomputes
from it. The drivers used to polygonize the full-precision grids and write
the cache afterwards, so a revisited hour (which the viewer recomputes)
redrew a different map at the same settings: a cell between 49.5% and 50%
flips at a 50% threshold, and for MTN OBSC a cell at 50.4% reads back as
exactly 50%, which a contour at 50 does not enclose. Measured on
2026-11-10 15Z by re-running the pipeline on the original NBM data: IFR F00
from full precision reproduced the published file (3 polygons); the same
grids read back from the cache gave 10, the viewer's revisit, and every
hour's large IFR polygons differed by 1–2% in area. MTN OBSC kept its
counts but differed by up to ~0.5%. `cache_and_polygonize_ifr()` and
`cache_and_polygonize_mtn_obsc()` now write the cache, read it back and
polygonize that, as TANGO's `cache_and_polygonize()` does (§4A), and
`tests/test_publish_equals_recompute.py` checks the published snapshot
against the real recompute route at every hour. The cost is the rounding
itself: a published snapshot now carries the cache's 0.5-point resolution.

**MIN AREA judges whole areas; splitting must not add fragments.** MIN AREA
is applied once, to whole areas at the fine-grid stage, before coarsening and
simplification (IFR: whole components, then class regions, §2.2 steps 3–4;
MTN OBSC and TANGO: the fine-grid contours, before boundary smoothing). Every
layer then runs steps that can split a polygon, and those pieces used to be
published:

| Layer | Step that splits | Measured |
|---|---|---|
| IFR v2 | class partition (§2.2 step 4): a passing component split into sub-minimum regions | 2026-11-11 09Z F00: 3,128 sq mi → 1,538 + 1,589, published as 1,455 and 1,275 |
| IFR v2 | 0.1° majority reduce erases a neck narrower than one coarse cell; the relabel splits the region | 2026-11-10 09Z F00 (cache path): one 197,800 sq mi region → 9 pieces, 7 of them 17–339 sq mi |
| MTN OBSC, TANGO | boundary smoothing splits a polygon into a MultiPolygon | 2026-11-10 15Z F00: 17 sq mi part (MTN OBSC), 22 sq mi part (LLWS); 2026-11-11 09Z F09: 58 sq mi part (MTN OBSC) |

Two changes close that. IFR v2 absorbs a class sub-region below the minimum
into its neighbour (§2.2 step 4), so a component that passed is drawn as one
polygon. And each polygonizer ends with `drop_split_fragments()`
(`pipeline/polygons.py`): of the pieces that came from one area — the parts
of one MultiPolygon, or in IFR v2 every piece of one fine-grid region — the
largest always stays and any other below `min_area_sq_mi` goes.

**What it deliberately leaves alone:** a whole area whose emitted shape came
out under the line. The coarse trace and simplification shave a few percent
off a small area — the 3,128 sq mi IFR area above is emitted at 2,923 — and
that area is still drawn, because it was judged whole, before those steps.
Likewise the 274 sq mi LLWS F03 polygon (2026-11-11 09Z) under a 300 minimum:
a whole polygon that passed before simplification, so it stays.

On the current cycle's caches (2026-11-11 09Z, all hours) the change removes
one 58 sq mi MTN OBSC part (F09) and nothing else; on the full-precision IFR
F00 grids it turns the 1,455 + 1,275 pair into one 2,923 sq mi polygon.
`tests/test_min_area_final.py` checks every layer: no split fragment below
the minimum, and a whole area that passed stays drawn however much its
emitted shape shrank.

---

## 2. IFR

### 2.1 Fields and criteria

NWSI 10-811 defines IFR as *ceiling below 1,000 ft and/or visibility below
3 SM*. Four real NBM probability fields carry that:

| Meaning | NBM field |
|---|---|
| ceiling < 1,000 ft | `CEIL:cloud ceiling:…:prob <304.8` |
| visibility < 3 SM | `VIS:surface:…:prob <4828.03` |
| visibility < 1 SM | `VIS:surface:…:prob <1609.34` |
| measurable precip | `APCP:surface:…:prob >0.254`, recent 1-hour window |

The 1 SM field exists only to separate FG from BR; the precip field only to
separate PCPN from both. Neither is a hazard criterion on its own.

**FG is a ratio, not a threshold (v2).** A cell already IFR by visibility is
FG when P(vis < 1 SM) ≥ `FG_VIS_RATIO` × P(vis < 3 SM), with
`FG_VIS_RATIO` = 0.5 — "at least half the chance of being under 3 SM is the
chance of being under 1 SM". The old rule, P(vis < 1 SM) ≥ threshold, never
fired in California fog: NBM's 1 SM probability is much more cautious than
its 3 SM one, and on the 2026-11-28 21Z package (NBM 28/15Z), F12, it
peaked at 36% anywhere in the state under widespread Central Valley fog.
So 66/36 is FG and 60/20 is BR. The ratio is a fixed constant rather than a
control, and does not move with the threshold slider: the threshold decides
*which* cells are IFR, not *what kind*. It is written as a multiply, so 0/0
needs no special case. PCPN still wins where precip crosses. v1 keeps the
old rule.

### 2.2 Two polygonizers

`USE_LABEL_GRID_POLYGONIZE` selects between them, and
`polygonize_ifr_grid_active()` is what production calls, so reverting is a
one-line change.

**v1, `polygonize_ifr_grid()`** — three cell-disjoint layers (CIG, PCPN,
visibility-non-precip), each closed by `merge_nearby_polygons()` and
contoured separately. It can emit overlapping and nested polygons, and the
cause is structural: the closing runs in vector space, per layer, so it
re-fills the holes the visibility mask punched in the ceiling layer. Both
layers then cover the same ground and are attributed identically, because
attribution runs on the final hole-filled shapes. Overlap count scales with
the radius slider.

**v2, `polygonize_ifr_grid_v2()`** — the current default. Every topology
decision moves into raster space and the output is contoured once:

1. **One class per cell.** Cause (`CIG`, `VIS`, `CIG/VIS`) crossed with
   primary weather (`PCPN`, `FG`, `BR`) gives seven classes plus 0 — see
   `IFR_CLASS_LABELS`. A cell has exactly one value, so two polygons can
   never claim the same ground.
2. **Close the envelope once.** The neighborhood radius is applied to the
   union of all hazard cells, not to each layer, so a closing cannot
   re-fill another layer's holes. Cells the closing adds inherit the class
   of the nearest original hazard cell.
3. **Connected components, then the area filter applied to whole
   components.** A component below `min_area_sq_mi` goes entirely. Nothing
   is dropped out of the middle of an area — v1's other failure mode.
4. **Split by attribute group, judged by absolute area.** The seven
   classes fall into three groups (`IFR_CLASS_GROUPS`): ceiling-only
   {1}, PCPN {2, 5}, mist/fog {3, 4, 6, 7}. Each group's 4-connected blobs
   are labelled. One **split floor**, max(`min_area_sq_mi`,
   `MIN_SPLIT_AREA_SQ_MI`), governs both splitting and survival;
   `MIN_SPLIT_AREA_SQ_MI` is 500 sq mi, a constant, so that MIN AREA 0
   neither splits off nor keeps every speck.
   - *Splitting:* if fewer than two blobs reach the floor, the component is
     drawn whole.
   - *Survival:* otherwise every blob is a sub-region, and sub-regions
     absorb anything enclosed by another region regardless of size, and
     anything below the floor, into the largest-perimeter-sharing
     neighbour. Those are the only two absorption triggers.

   So a piece too small to cause a split is also too small to survive one.
   At MIN AREA 0, a 100 sq mi PCPN blob on the edge of a component that
   splits is absorbed, not drawn as its own polygon.

   *Why absolute area:* the rule this replaced judged by fraction of the
   whole — one class at ≥ `DOMINANT_FRACTION` (0.50, now retired) drew the
   component whole, and a sub-region under `INCLUDE_FRACTION` (0.25) was
   absorbed. That makes valley fog lose to any large enough neighbour. On
   the 2026-11-28 21Z package, F12, a 6,376 sq mi San Joaquin fog area was
   folded into a 22,179 sq mi coastal-stratus polygon (29% of it). Whether an area
   deserves its own polygon shouldn't depend on how big the area next to
   it happens to be. `INCLUDE_FRACTION` still sets labels (§2.3). v1 keeps
   the old rules.
5. **One contour per region**, traced from a copy of the region grid
   coarsened to `CONTOUR_RESOLUTION_DEG` (0.1°, ≈6 nm).
6. **Shared-arc simplification**, then **clip to the AOR** (holes
   filled) buffered by `AOR_CLIP_BUFFER_DEG` (0.02°, §3.7) — the same
   geometry for every class, so shared arcs stay shared — then **split
   fragments dropped**: coarsening or the clip can pinch a small piece off a
   region; of each region's pieces the largest stays and any other below
   the minimum goes (§1, "MIN AREA judges whole areas").

**Why enclosure absorption is mandatory, not cosmetic:** a G-AIRMET GFA
element is a simple ring and cannot carry a hole. A region wrapping another
would need an interior ring, which either fails to export or silently loses
the hole. After absorption no region encloses another, so `find_contours`
returns exactly one ring per region — and the code raises if it ever
returns more, rather than dropping the extra ring quietly.

The rule is implemented as "does this region have holes of its own"
(`binary_fill_holes` minus itself), which also catches a region wrapping
*several* others. A pocket enclosed **jointly** by two regions is not
absorbed and does not need to be: neither neighbour ends up with a hole, so
every region still contours to a single ring. Both cases are pinned in
`tests/test_ifr_label_grid.py`.

**Why nothing is smoothed or simplified per polygon:** adjacent regions
share their boundary exactly, because the 0.5 isoline between an A cell and
a B cell is the same geometric line from either side. Per-polygon smoothing
moves each polygon's copy of that shared edge independently, which is
precisely what would break it. `BOUNDARY_SMOOTHING_DEG` and
`FINAL_SIMPLIFY_TOLERANCE_DEG` are v1-only for this reason.
`ADJACENT_REGION_EROSION_DEG` exists as an escape hatch (shrink each region
by a hairline if some downstream tool ever rejects coincident vertices) and
is deliberately 0.

**Vertices are thinned by shared arc instead.** Marching squares emits a
staircase — one vertex per coarse cell step of perimeter — so a
CONUS-scale area still carried several hundred vertices at the 0.1°
contour grid (484 across F03 and 1,064 across F09 on the 13/03Z cycle,
largest ring 615), and the NMAP2 VG converter fell over on the count while
MTN OBSC, thinned to 25 per ring on export, went through.
`simplify_shared_arcs()` (pipeline/polygons.py) cuts every ring into arcs
between junctions — the points where the set of neighbouring areas
changes — simplifies each arc **once** with Douglas-Peucker, and rebuilds
every ring from the same simplified arcs. Two areas that shared an edge
still share it vertex for vertex, because both read the same arc. Arc
endpoints are never moved, so three-way junctions stay points. A ring that
shares nothing is split into two arcs at its farthest vertex so
Douglas-Peucker has real endpoints.

`ARC_SIMPLIFY_TOLERANCE_DEG` is 0.15° (~9 nm), chosen against the real
cycle: F03 484 → 45 vertices, F09 1,064 → 85, largest ring 44 — in the
6–26-point range of hand-drawn G-AIRMETs for the typical area. Set it to 0
to disable. Because Douglas-Peucker can in principle pinch a narrow neck
into a crossing, `_simplify_regions()` validates the result (every ring
valid, pairwise disjoint interiors) and halves the tolerance on failure,
falling back to the raw rings after `ARC_SIMPLIFY_RETRIES`. The invariant
is therefore checked, not assumed; the export's own
`assert_rings_disjoint()` still runs after it. Pinned in
`tests/test_ifr_arc_simplify.py`, with per-ring Douglas-Peucker as the
control that does unshare an edge.

### 2.3 Labels

Labels are the only place fractions still apply in v2 — splitting is by
absolute area (§2.2 step 4). Cause: include `CIG` if cells whose class includes CIG cover at least
`INCLUDE_FRACTION` of the region, `VIS` likewise, both → `CIG/VIS`. If
neither clears the floor, whichever is larger wins, so every region gets a
cause.

Weather (only when `VIS` is in the cause): `PCPN` and `FG` each need
`INCLUDE_FRACTION`; **`BR` is included whenever visibility crosses anywhere
in the region**, with no fraction test. That last one is an interpretation
rather than a rule handed down — it follows AWC's convention that BR is a
catch-all appearing alongside more specific descriptors rather than being
replaced by them. It is one line in `_region_cause_and_weather()` if that
turns out to be wrong.

Fractions are measured against the region's **classes**, not the raw
probability grids: cells the closing added inherit a class but were never
above threshold, so a heavily-closed region measured against the raw grids
could report 0% of everything.

---

## 3. Area of responsibility (every hazard)

`data/boundaries/conus_aor.json` (`pipeline.boundaries.CONUS_BOUNDARY_PATH`)
— the U.S. domestic FIR, built against the Natural Earth **1:10m** country
outlines (§3.2; rebuilt from 1:110m on 2026-11-11, §3.4). NWSI 10-811 §3 defines AWC's area as "Twenty (20)
domestic Air Route Traffic Control Center (ARTCC) Flight Information Regions
(FIRs) covering the conterminous U.S. and adjacent coastal waters", and the
forecaster confirmed that the forecast area is that domestic FIR.

NBM's CONUS grid has real coverage well past that (the Pacific, Canada, the
Atlantic), and the terrain grid's bounding box is deliberately generous.
IFR conditions and real relief out there are real data this product simply
isn't responsible for, so every hazard gates on this boundary. The mask is
memoized in `pipeline/boundaries.py`, one lock per mask so concurrent first
callers compute it once.

**Rasterizing a mask is slow, so the web app warms them at start-up.** One
CONUS-sized mask takes ~38 s, nearly all of it in `skimage.draw.polygon`
(which tests every cell in the polygon's bounding box against every edge),
and it holds the GIL throughout: the first APPLY after a deploy used to
stall every request on the server, health check included, for that long.
`webapp/main.py` now computes the masks each published grid needs in a
child process as soon as that hazard's artifacts are on disk (three masks,
~87 s, in the background), and a recompute that arrives meanwhile waits for
that result rather than starting its own. Measured on real artifacts:
health-check latency under 0.02 s throughout, and the first recompute per
hazard 0.35–1.4 s. `BOUNDARY_MASK_WARM=0` turns it off. The scheduled
pipeline still pays the full cost per mask per run.

### 3.1 Why not the 20-ARTCC union

The gate used to be `data/boundaries/artcc.json`, the plain union of the 20
ARTCC polygons. Three things were wrong with it:

- **Holes.** The union had 9 interior rings, the biggest ~32,500 sq mi over
  NE PA, NJ and S NY, where neighbouring ARTCC polygons fail to meet. The
  loader rasterizes exterior rings only, so the hole came out "inside" — by
  accident.
- **Canadian spill.** ARTCC polygons include airspace Canada delegates to
  the U.S. (Rainy River, the Canadian side of Lake Erie, New Brunswick next
  to Maine): ~17,900 sq mi over Canada, mostly in ZOB, ZMP and ZBW. An ARTCC
  controlling that airspace does not make it part of the U.S. FIR.
- **U.S. Lake Superior missing.** ~8,700 sq mi of U.S. water was outside.

`artcc.json` stays in the repo: the viewer's ARTCC reference layer draws
it, and pointing `CONUS_BOUNDARY_PATH` back at it is the rollback.

### 3.2 The rule

`scripts/build_aor_boundary.py` builds the file:

```
AOR = ( ARTCC_L union  −  ( Canadian FIRs − U.S. territory ) )
      ∪ ( U.S. territory north of 41°N  ∩  buffer(ARTCC_L union, 2°) )
```

Subtract Canadian FIR airspace everywhere except over U.S. territory, then
add back U.S. territory the ARTCC polygons miss in the north. Subtracting
the Canadian FIRs alone would not do: they are coarse enough to swallow
Caribou, ME and Detroit.

- **Mexico is not subtracted, and the add-back stops at 41°N.** The first
  version added U.S. territory back everywhere. The 1:110m Natural Earth
  U.S. outline it was then built from overshoots the Rio Grande by a few miles, so that pulled
  ~1,600 sq mi of Mexico into the AOR (Big Bend, the lower Rio Grande
  valley, El Paso–Juárez). Subtracting the Mexican FIR instead does not
  help either: it and the ARTCC edge disagree along the Rio Grande at this
  resolution, and the net effect was spill, not improvement. So south of
  41°N the AOR is exactly the FAA ARTCC_L union.
- **The ocean edge is the FAA ARTCC_L edge**, unchanged in principle. It
  does differ slightly from the old `artcc.json` edge, because the FAA file
  is newer and is the authority: 472 sq mi less off southern California,
  69 sq mi less at the Florida corner/Gulf, 16 sq mi more in the Atlantic.
  These are accepted.
- **Oceanic FIRs are deferred.** Oakland, New York and Miami oceanic, and
  the Gulf of Mexico beyond the ARTCC edge, are outside this AOR. Covering
  them is a separate decision.

Inputs (not committed; both public domain): the FAA ADDS **Airspace
Boundary** GeoJSON (U.S. government work), and the **Natural Earth**
admin-0 countries shapefile at **1:10m** (Natural Earth is public domain).
Run as `python scripts/build_aor_boundary.py --faa Airspace_Boundary.geojson
--ne ne_10m_admin_0_countries.shp --out data/boundaries/conus_aor.json`.

**Canadian land inside the boundary: 1,150 sq mi**, measured against the
Natural Earth 1:10m Canada outline. The 1:110m-built file, measured the
same way, had 2,610 sq mi; the 20-ARTCC union it replaced spilled ~17,900.

### 3.3 Holes are filled on purpose

`load_boundary_mask()` rasterizes exterior rings only. That is now a stated
choice: an area of responsibility has no legitimate holes, and the ones a
union produces are slivers (`conus_aor.json` has 22, the largest 1.5 sq mi).
The cost is that a real hole would be filled silently, which is how the
32,500 sq mi one went unnoticed. So `tests/test_aor_boundary.py` fails if
the active file has any interior ring over `MAX_BOUNDARY_HOLE_SQ_MI`
(100 sq mi), and checks that the guard does fire on the old union.

### 3.4 What changed, measured

On the production grid (0.025°), old mask vs new:

| | sq mi | Where |
|---|---|---|
| Removed | 17,049 | Canadian side of Lakes Erie and Ontario 8,200; New Brunswick 3,780; Rainy River, ON 3,490; smaller pieces along the border; 544 on the ocean edge (above) |
| Added | 9,805 | U.S. Lake Superior 8,700; Northwest Angle/Lake of the Woods 480; Niagara 289; northern Maine ~250; 16 Atlantic |

Recomputing the cached grids on the data-* branches (IFR and MTN OBSC
2026-10-27 15Z, TANGO 2026-10-04 15Z; F00–F12) with each boundary:

| Layer | Polygons old → new | Area, sq mi, old → new | Change |
|---|---|---|---|
| IFR | 27 → 28 | 1,226,596 → 1,208,771 | −17,825 (−1.5%), F03–F12 |
| MTN OBSC | 12 → 12 | 757,089 → 757,089 | none |
| TANGO surface wind | 0 → 0 | — | none (no polygons that cycle) |
| TANGO LLWS | 1 → 1 | 1,312 → 1,161 | −151, F12, New Brunswick |

Every change is on the Canadian border. For IFR, per forecast hour:
~3,900–4,100 sq mi less at Rainy River, ON; 130–210 sq mi more at the
Northwest Angle and along 49°N; **over Lake Superior, 62–505 sq mi more**
(F03 386, F06 505, F09 62, F12 65 sq mi of polygon now over U.S. lake water
that was outside the old boundary), with 110–210 sq mi less along the north
shore near Grand Marais as the shape shifts; and in the Strait of Juan de
Fuca, up to 249 sq mi less where the FAA edge moved in the strait. The one
extra polygon is a 16 sq mi IFR F03 fragment near Neah Bay, split off at
that strait edge.

Some changed pieces reach past cells whose mask changed: wedges along the
Olympic coast, and (in the 2026-10-27 09Z cycle) an IFR edge from Lake
Superior into central Minnesota. That is the closing and the polygon
simplifier, not the boundary: when a polygon's vertices at the border move,
the simplifier can drop a vertex further along and a long edge pivots.

**The 1:10m rebuild (2026-11-11).** Same build, same FAA input; only the
Natural Earth outlines went from 1:110m to 1:10m. The boundary moved only
along the Canadian border, land and lake water line; nothing on the
Mexican border, the Pacific, the Gulf or the Atlantic, and the 22 interior
holes are unchanged.

| | Vector, sq mi | Mask, IFR grid / TANGO–MTN OBSC grid, sq mi | Where |
|---|---|---|---|
| Removed | 1,471 | 1,328 / 1,319 | MN–ON: Boundary Waters 505, Lake of the Woods 171, Rainy River/Lake 126; 49°N in ND/MN 110 (a strip under half a mile wide along 5.4° of longitude); St Croix River, ME–NB 92; Lake Erie water line 86; Detroit River 62; St Marys River 92; ME–QC 35; smaller pieces |
| Added | 614 | 567 / 632 | Sault Ste. Marie, MI 98; Calais–St Croix, ME 92; Lake Superior water line 69; northern Maine (St John River, Jackman) ~130; Niagara 36; St Lawrence ~48; smaller pieces |

Border towns: International Falls, MN, Sault Ste. Marie, MI, Niagara Falls,
NY and Madawaska, ME move inside; Windsor, ON moves outside; none moves out
of the boundary. The changed-mask clusters farthest from U.S. land (up to
130 km, in Lakes Superior, Huron, Erie and Ontario) all lie within 0–3 km of
both the old and new lines: the international water border, re-traced.

Recomputing the 2026-11-11 15Z caches (F00–F12) with each boundary:

| Layer | Polygons old → new | Area, sq mi, old → new | Gained / lost |
|---|---|---|---|
| IFR | 15 → 15 | 505,083 → 505,083 | 0 / 0 |
| MTN OBSC | 10 → 10 | 180,046 → 180,066 (+20) | +98 / −77, F00 and F03, Maine–Quebec |
| TANGO surface wind | 3 → 3 | 44,899 → 44,899 | 0 / 0 |
| TANGO LLWS | 13 → 13 | 34,701 → 34,701 | 0 / 0 |

One MTN OBSC change reaches well inside the border: at F03 a 17.8 sq mi
sliver ~0.3 mi wide runs ~100 km along the northern edge of a 6,699 sq mi
polygon in western Maine, out to 72 km from the nearest cell whose mask
changed. That polygon contains 4.2 sq mi of the change. MTN OBSC applies the
mask before its 50 nm (93 km) raster closing, so a border cell can reshape
the closed envelope up to one radius inland (49 km here with the final
simplification off), and the 0.05° simplification then re-picks vertices
along the rest of that edge (72 km with it on). Accepted.

**Reading a boundary gate:** a change within about one closing radius of a
boundary change (50 nm for MTN OBSC and IFR, the layer's own radius for
TANGO), on a polygon that touches that change, is expected; the
stop-and-report rule applies only to changes with no such link.

### 3.5 Known gaps

- **Border towns.** International Falls, MN and Sault Ste. Marie, MI were
  outside the 1:110m-built boundary (~1 mi and ~5.6 mi); the 1:10m rebuild
  puts both inside, and `tests/test_aor_boundary.py` now pins them as
  ordinary passing tests.
- **Slivers along the border.** Against `us_states.json` (a coarse
  outline), ~2,080 sq mi of CONUS land falls outside the AOR (1,660 with
  the 1:110m build), ~1,580 of it in strips under 2 mi wide, below the
  0.025° grid's ~1.7 mi cell. The increase is the 1:10m line disagreeing
  with that coarser outline, not lost territory: every border town checked
  is inside.
- **Fort Frances, ON** and International Falls face each other across the
  Rainy River; the town is 0.8 mi from the edge, under one grid cell. The
  test pins (−93.4, 48.75) instead, 10.6 mi outside.
- **Canadian land inside the AOR is 1,150 sq mi**, against the Natural
  Earth 1:10m Canada outline (2,610 sq mi with the 1:110m-built file,
  measured the same way; it needs the Natural Earth file, which is not
  committed). The old 20-ARTCC union spilled ~17,900 sq mi.

### 3.6 Applying the gate to IFR v2

**Applied twice in v2.** The fine-grid application guarantees no hazard
*cell* is outside the boundary, but a contour runs along coarse cell
*edges*, so a coarse cell straddling the line drew up to half a coarse cell
(~5 km) outside it. `_fully_inside_downsample()` keeps only coarse cells
whose every fine cell is inside, which pushes the quantization inward:
under-covering our own AOR is a forecaster edit, drawing outside it is a
product error.

**The residue, stated honestly.** Marching squares draws its isoline
halfway between cell *centres*, so at a staircase corner it cuts the corner
diagonally and a triangular sliver of the first excluded block can still
fall inside. Measured over the Great Lakes at 100 nm — the worst concavity
in CONUS — that is 0 outside cells covered, against 129 with the majority
rule alone. It was 1 before the coordinate-convention fix (§5). The residue
is a property of contouring a cell-centred raster at all, not of a closing
jumping the line, and it cannot grow with the radius.

### 3.7 How far a polygon may reach past the AOR

The raster gate decides which *cells* are inside; the polygon drawn around
them can still reach a little past the line. Measured on the 2026-11-12 09Z
cycle against the AOR as the pipeline applies it (holes filled, §3.3):

| Layer | Farthest past the AOR | Created by | Treatment |
|---|---|---|---|
| IFR | 3.97 mi before the clip (Haro Strait / Strait of Georgia); ~0.15° (~10 mi) in principle | step 6's shared-arc simplification (0.15°) drawing a straight edge across a notch in the boundary | **clipped**, below |
| MTN OBSC | 0.85 mi (0.0124°) | the contour: drawn at the 0.5 level between the last cell inside the mask and the first outside, i.e. half a fine cell (0.0125°, ~0.86 mi) past the last mask cell; smoothing and simplification add nothing measurable | **accepted, unclipped** |
| TANGO (both layers) | none that cycle; bounded the same way as MTN OBSC (same contour step) | same | **accepted, unclipped** |

**IFR is clipped, and only IFR.** After step 6, every IFR polygon is
intersected with the AOR, holes filled, buffered by `AOR_CLIP_BUFFER_DEG`
= 0.02° (`pipeline/hazards/ifr.py`; the geometry is built once per boundary
file by `pipeline.boundaries.get_aor_clip_geometry`). The goal is to
**bound** the overshoot, not to trace the border: a few miles into Canada
is acceptable because forecasters fix edges in PGEN. 0.02° is ~1.4 mi
north–south (~1.0 mi east–west at 45°N), under one NBM grid cell (2.5 km,
1.55 mi) and one fine cell, so the clip only removes an edge that cut a
corner, never area the raster put there; it also clears the 0.07 mi the
unsimplified coarse contour reaches. Details:

- **Same clip for every class.** An arc two classes share is cut at the same
  points on both sides, so it stays shared: no gap or overlap opens. The
  only difference from an exact intersection is the GeoJSON writer's
  6-decimal rounding (~10 cm) along the curved clip edge.
- **Before MIN AREA's fragment rule.** A clip can split a polygon; the
  pieces keep their region's group, so step 6's rule judges them like any
  other split. MIN AREA and the radius stay adjustable exactly as before.
- **One code path.** The clip is inside `polygonize_ifr_grid_v2`, which
  both the scheduled run and the web app's recompute call, so the published
  snapshot still equals the default recompute (§1).
- **An exact no-op** wherever nothing exceeds the buffer: a polygon inside
  is passed through untouched.

Measured on 2026-11-12 09Z, IFR F00–F12, against the 1:110m boundary that
cycle was built with and against the current 1:10m one (identical here):

| | Before | After |
|---|---|---|
| Farthest past the AOR | 3.97 mi | 1.35 mi |
| Area outside (sum of hours) | 247.1 sq mi | 193.0 sq mi |
| Polygons | 26 | 26 |
| Vertices | 488 | 528 (+40, +8%: ~12 per clipped hour, from the buffer's rounded corners) |
| Overlap between classes | 0 | 0 |

Most of the remaining area outside is the 0.07 mi strip along 49°N, inside
the buffer and untouched by design. MTN OBSC and TANGO output was
byte-identical before and after. `tests/test_ifr_aor_clip.py` reproduces
the Strait of Georgia failure with a synthetic notch (3.97 mi without the
clip, 1.38 mi with it) and checks the bound, the seams, the no-op, the
published = recompute equality, and that MTN OBSC and TANGO never build
the clip.

**MTN OBSC and TANGO are left unclipped on purpose.** Their overshoot is
bounded by construction at half a fine cell (~0.86 mi), smaller than the
IFR clip's own buffer, and a clip would add vertices and a second boundary
treatment for nothing a forecaster would notice.

---

## 4. Mountain Obscuration

### 4.1 The relational problem

IFR is a flat AGL threshold at each cell. Mountain obscuration is
relational: a 6,000 ft MSL cloud base is unremarkable over a 2,000 ft
valley and completely obscures a 9,000 ft ridge a few miles away. NBM's
ceiling fields are AGL relative to whatever it considers the surface at
that cell and cannot see a nearby ridge, so this needs terrain:

- `ridge_elevation_ft` — highest point within `TERRAIN_RADIUS_NM`, from a
  max filter over a **circular** footprint (§4.5), so it is already "the
  highest nearby peak", not this cell.
- `baseline_elevation_ft` — the ground here (§4.3).
- `critical_ceiling_agl = ridge − baseline + clearance_margin_ft`, then
  NBM's five published ceiling-probability thresholds are interpolated to
  that per-cell height. The interpolation refuses to extrapolate past
  6,600 ft rather than projecting a line with no data behind it.

### 4.2 The four gates

A cell participates only if all of these hold:

1. **Relief** ≥ `mountainous_relief_ft`, defaulting to
   `MOUNTAINOUS_RELIEF_THRESHOLD_FT` (500 ft, still a placeholder — see
   §4.7, where it is now a forecaster-settable input rather than a fixed
   rule).
2. **Land** — `data/boundaries/us_states.json`, a real coastline. This is
   the primary water exclusion and has to be polygon-based: smoothing
   bleeds coastal peak elevations into adjacent ocean cells, so those cells
   show high relief *and* positive baseline, defeating any elevation test.
3. **Deep-water backstop** — `baseline ≥ MIN_BASELINE_ELEVATION_FT`
   (−500 ft). Deliberately *not* sea level: that seems like the natural
   cutoff and silently dropped Death Valley (−255 ft floor, 10,065 ft of
   relief) and the Salton Sea shore.
4. **Area of responsibility** (the U.S. domestic FIR) — §3.

### 4.3 Baseline is a land-only mean

`baseline_elevation_ft` is a block mean, and it used to include water
surface. Ocean and lake cells sit at or near 0 ft, so the mean dragged
every coastal and lakeside block toward the water surface — and since
relief is ridge minus baseline, that **inflates relief** in a band along
every coast and every large lake. For a block with land fraction *f* and
land at elevation *E*, the false relief is about (1 − *f*)·*E*: a
half-water block over 1,000 ft land invents ~500 ft, which is the entire
relief threshold.

Both averaging steps in `compute_output_grids()` now average over land
cells only. The land mask is evaluated on the **30 arcsec mosaic grid**,
which is the grid the averaging actually runs on — not the 0.025° output
grid, which is 3× coarser and could not tell which cells inside a block are
land.

A block with **no** land cells gets **NaN**, not a substituted value. Water
cannot be mountainous, and NaN fails the relief gate without special-casing
(`NaN >= threshold` is False). Substituting 0 ft would instead hand the gate
a plausible sea-level baseline under whatever ridge height the max filter
reached from the nearest shore — exactly the false relief this removes. The
stored format is int16, which has no NaN, so it is carried on disk as
`NO_LAND_BASELINE_SENTINEL` and converted back in `load_terrain_grid()`,
which is the only reader.

> **This takes effect only when the terrain grid is regenerated.** The
> committed `data/terrain/terrain_grid.npz` was produced by the old code.
> Re-run the `Fetch Terrain Grid` workflow to pick it up.

Measured on a synthetic North Shore profile with the real coastline (land
rising 600 → 1,150 ft over 20 km): coastal-band baseline 684 → 729 ft,
relief 433 → 389 ft, mountainous cells 796 → 378 on land and 13,502 → 497
on water. Reduced, not eliminated — which is the intent, since relief there
should be measured against local land rather than against the lake surface.

### 4.4 The neighborhood radius is applied to the raster

`merge_nearby_polygons()` closes in vector space, *after* every gate, so it
can push a polygon straight back over ground a gate removed. That is what
put MTN OBSC areas on Lake Superior in the 09Z run: the land mask excludes
the lake correctly, and the closing bridged across it anyway. Same failure
mode IFR v2 was rewritten to remove.

`USE_RASTER_CLOSING_MTNOBSC` (default on; flip for a one-line revert)
closes the raster instead and then re-applies every gate:

```python
closed &= on_land_mask
closed &= within_conus_mask
closed &= mountainous_mask
```

The mountainous re-mask matters as much as the water one: a closing that
reaches across a valley must not invent mountainous terrain where the
relief gate said there is none.

Measured over Lake Superior at 50 nm with both shores mountainous: open
water covered drops from **8,391 cells to 150**. Two ranges either side of
a ~69 nm flat valley stay two polygons instead of merging into one that
covers the valley.

**Consequence worth knowing:** the radius now smooths over *probability*
gaps within mountainous terrain only — it can no longer merge two ranges
across non-mountainous ground. Where probability is fairly uniform, the
slider does very little for MTN OBSC. That is the requested behaviour
(confirmed with the forecaster: areas should follow terrain rather than
span valleys), but it is a visible change: expect more, smaller polygons
than 09Z produced. §4.5 and §4.6 are the two follow-ons that fall out of
it.

**Small enclosed valleys are filled back in.** The mountainous re-mask is
right at the scale of the Central Valley and wrong at the scale of the
Shenandoah: inside a mountain mass it punches out every valley floor under
the relief threshold, and the Appalachian polygon came out as Swiss cheese
— on the 13/03Z cycle, 39 holes carrying 234 vertices against a
159-vertex outline. No hand-drawn G-AIRMET shows that, none of it is
legible on aviationweather.gov, and a downstream converter crashed on the
point count. `fill_enclosed_gaps()` (pipeline/polygons.py) now runs after
the re-mask: connected regions of excluded cells that are completely
surrounded by hazard and smaller than **`min_area_sq_mi`** are set back
to hazard. Same number as the polygon filter, on purpose — a gap too
small to be a polygon is too small to be a gap — and no new control.
Gaps that reach the outside (bays in the outline) are never filled, so the
Central Valley test above still holds; gaps at or over the limit survive.

Measured on the 13/03Z cycle, all five hours: 47–316 enclosed gaps per
hour, median 2 sq mi, 90th percentile under 25; the fill adds 0.4–1.6 %
to the hazard area. The only gap over 3,000 sq mi in the whole cycle is
the Columbia Basin at F09 (12,700 sq mi), which is kept. Small inland
lakes inside a mountain mass are filled too, which is the right call for
an obscuration area. The mountainous-area figure (§4.7) deliberately does
**not** count filled ground — a filled valley is inside the polygon and
still not mountainous. `tests/test_mtn_obsc_gap_fill.py` pins the fill,
its ordering after the re-mask, and that figure.

Left open: the *outline* is still notched wherever a valley reaches the
edge of the mass, since those are bays rather than holes. If the vertex
count is still a problem after this, the next lever is
`FINAL_SIMPLIFY_TOLERANCE_DEG` for MTN OBSC (0.05° now); its polygons do
not share edges, so simplifying them harder is safe in a way IFR's
label-grid output is not.

### 4.5 The ridge search footprint is a circle

`maximum_filter(size=...)` is a rectangle, so the search reached √2 ≈
1.41× the nominal radius into its corners and 1.0× along the axes — a
17 nm reach at a nominal 12 nm. That was a deliberate v1 simplification,
over-generous in the safe direction for hazard detection, and it was
invisible while the closing was bridging across valleys. With bridging
suppressed it prints grid-aligned boxy edges directly onto
terrain-following polygons: one peak just past the radius on the diagonal
drags a square of cells up to ridge height.

`_disc_footprint()` builds a boolean disc that is a circle **on the
ground**, which is an ellipse in index space — a lon/lat cell is not
square, and the aspect ratio follows cos(latitude), so the footprint is
rebuilt per latitude band alongside the existing `_radius_deg()` call.

A disc is not separable, and scipy's footprint path visits every one of
its ~2,550 True cells per pixel. `_footprint_maximum_filter()`
decomposes it into rows instead — one horizontal running max per distinct
half-width, then a vertical max over the shifted results. Measured over
the mosaic: **~9 s, against ~2 min through scipy's footprint path and
~1 s for the rectangle**, all noise against the ~90 minute tile fetch.
The decomposition is checked against `maximum_filter(footprint=...)` at
six aspect ratios in `tests/test_fetch_terrain.py`.

> **Baked in at fetch time.** Like `TERRAIN_RADIUS_NM`, the footprint
> shape is applied when the terrain grid is built, so this only takes
> effect on the next `Fetch Terrain Grid` run.

### 4.6 The minimum-area filter is MTN OBSC's own

`DEFAULT_MIN_AREA_SQ_MI` is now a separate constant from IFR's default,
settable end to end (`MTN_OBSC_MIN_AREA_SQ_MI`, or the workflow input,
both falling back to that one constant) without touching IFR.

Its value is **still 3,000 sq mi and still a placeholder**, in the same
sense as `MOUNTAINOUS_RELIEF_THRESHOLD_FT`. 3,000 is AIRMET/G-AIRMET's
historical "widespread" criterion, adopted for IFR, and it was in place
while the vector closing was inflating terrain into blobs. Terrain-
following areas are long and thin — a 100 × 10 nm ridge is about 1,300
sq mi, a 60 × 8 nm one about 640 — so at 3,000 the filter removes real
ridges rather than noise.

`scripts/mtn_obsc_area_sweep.py` reports the trade against the real
cached terrain grid so the number can be chosen from evidence. Run it
both ways: `uniform` probability isolates the terrain, `varying` adds a
smooth synthetic field and shows the small-polygon population the filter
actually meets.

### 4.7 The relief threshold is forecaster-settable, and reported

The relief gate decides how much ground the hazard may claim *before any
weather is consulted*, so it sits upstream of clearance, radius and
min-area — all three act only on terrain it has already admitted. At 500
ft it admits river bluffs and the Ozark and Appalachian foothills, not
just terrain a pilot would call mountainous, which is why the western US
comes out as one million-plus-square-mile area under uniform probability.

It is applied **at recompute time**, once, in `polygonize_mtn_obsc_grid`,
against `ridge − baseline` from the cached grid. `fetch_terrain.py` never
reads it. That separation is what makes it adjustable live at all: the
cached grid stores ridge and baseline *elevations*, not a pre-computed
mountainous mask, so moving the threshold does not require re-fetching
terrain. (Contrast `TERRAIN_RADIUS_NM`, which *is* baked in at fetch time
and therefore cannot be a slider.) `tests/test_mtn_obsc_relief.py` pins
that, because a later change moving the gate upstream would break the
slider with no visible symptom — the control would still move and the map
would simply stop responding.

The viewer carries it as a RELIEF stepper (500–5,000 ft, 250 ft steps)
directly above CLEARANCE, with the same per-hour state and reset
semantics as every other parameter. Beside it is the **mountainous area at
the current threshold**, in square miles, measured after all four gates
and returned as a `mountainous_area_sq_mi` foreign member on the
FeatureCollection. It is a collection member rather than a feature
property because it describes the mask the polygons were cut from: at a
threshold high enough to leave no mountains there are no features to hang
it on, and that is exactly the reading worth showing.

Two reference points make the figure legible: the legacy broad-brush
MTN OBSC areas total about **1.20M sq mi**, and CONUS land is about
**3.12M**. Both appear next to the number in the panel.

`scripts/mtn_obsc_area_sweep.py --sweep relief` reports mask area,
polygon count, total area, median and largest across a range of
thresholds. **Choosing the value is a meteorological judgment and is
deliberately left open.**

One consequence worth knowing: no snapshot written before this change
carries `mountainous_relief_ft`, and the viewer re-seeds an hour's
controls from its snapshot's properties. `makeHourStore.fromProps` now
falls back to the control's *default* rather than its current value for an
absent property, so RESET restores 500 ft instead of silently leaving the
control where the forecaster put it.

---

## 4A. TANGO: surface wind and LLWS

Two first-guess layers in the TANGO category: strong surface wind
(NWSI 10-811 §7.1, "STG SFC WND") and low-level wind shear ("LLWS
POTENTIAL"). Code: `pipeline/hazards/tango_common.py` holds the logic,
`sfc_wind.py` and `llws.py` are configs, `pipeline/generate_latest_tango.py`
is the driver, `.github/workflows/generate_tango.yml` the workflow
(manual trigger only for now; see the Task 1 report for what scheduling
needs).

This section records the *reasoning*, because most of these choices look
arbitrary from the code alone.

### 4A.1 Why NBM core and not the probabilistic (QMD) wind

Both layers are deterministic NBM **core** wind, thresholded to a yes/no
mask, on the same source cycle as IFR and MTN OBSC (F00..F12 map to NBM
f006..f018). There are no probabilities.

The probabilistic wind products (QMD) were considered and rejected on
timing, not quality. QMD posts **7.2–8.4 hours** after the cycle time. The
run window is built around core data, which is available hours earlier, so
a QMD-based layer could only use a cycle that has already finished
posting: the usable cycle would be the **label minus 15 hours** instead of
the label minus 6. Fifteen-hour-old guidance for a wind forecast whose
valid times run out to F12 is not a first guess a forecaster would want.
The deterministic core field is available on the same cycle as everything
else and keeps the three hazards consistent.

The cost is real and accepted: a deterministic threshold has no notion of
confidence. Whether that is good enough is a forecaster's call.

### 4A.2 The two fields, and the 610 m trap

| Layer | NBM core field | idx filter |
| --- | --- | --- |
| STG SFC WND | `WIND`, 10 m above ground, deterministic | `:WIND:` + `:10 m above ground:`, excluding `std dev` |
| LLWS POTENTIAL | `WIND`, `surface - 610 m above ground` (NBM's LLWS *speed*, see below) | `:WIND:` + `surface - 610 m above ground` |

`find_message` matches substrings anywhere in the idx line, and the bare
text `10 m above ground` is **also inside `surface - 610 m above ground`**.
A loose surface-wind filter therefore matches the LLWS field as well as the
10 m field and its ensemble-spread sibling: three lines in the saved idx.
The filter keeps the colons (`:10 m above ground:`), excludes `std dev`,
and `tests/test_tango.py` pins each layer to exactly one line of a saved
real idx (`tests/fixtures/nbm_core_20261004_06z_f006.idx`), with a control
that proves the trap exists in that file.

Speeds arrive in m/s and are converted with 1.943844 kt per m/s.

**What the LLWS field actually is.** Not a wind at 610 m and not a shear:
it is the *speed* half of NBM's TAF low-level wind shear guidance.

*The message* (NBM 2026-11-13 03Z f006, fetched with Phase A's byte-range
route, read with eccodes): discipline 0, category 2, number 1 (`ws`, wind
speed, m/s); product definition template 0 (an instantaneous value);
first fixed surface type 1 (ground) at 0, second type 103 (height above
ground) at 610 m. Packing is 9 bits at 0.4 m/s steps.

*It has siblings.* Two more messages share the exact level: `WDIR`
(0/2/0, wind direction, degrees true, in 10° steps) and `DIST` (0/3/6,
geometrical height above ground, m; 304–608 m, about 1,000–2,000 ft, in
34 distinct values). On that one cycle all three were nonzero in exactly
the same 104,494 of 3,744,965 cells and zero everywhere else — the three
parts of a TAF `WShhh/dddffKT` group. (An earlier version of this section
and of `llws.py` said the field had no siblings; it has two. The filter
keeps `:WIND:`, so it still matches one line.)

*NBM's own definition.* The NBM Weather Elements page lists LLWS Height,
Speed and Direction, each "Intended to provide Low Level Wind Shear
[Height | Speed | Direction] guidance (up to 2,000 feet AGL) for WFO TAFs"
([VLab, MDL](https://vlab.noaa.gov/web/mdl/nbm-weather-elements)). The
algorithm, from the NBM v3.2 briefing
([Craven, NWS](https://www.weather.gov/media/psr/Craven%20SAWS8_%20%20NBM%20v3.2%20DAS.pdf),
slides 19–20), uses each model's winds at the surface, 500, 1,000, 1,500
and 2,000 ft:

> "2. Calculate the wind speed at each height and determine the wind speed
> differences between all possible layers … 3. The models for any
> particular layer whose wind speed differences are less than 30 knots are
> ignored … 5. Tabulate which model has the greatest wind speed shear for
> any given layer and assign the wind speed found at the top of that layer
> as the LLWS Speed. The LLWS height is simply assigned to the top of this
> layer."

The 30 kt matches the TAF criterion in
[NWSI 10-813](https://www.weather.gov/media/directives/010_pdfs/pd01008013curr.pdf)
§B2.8: "The TAF should identify the lowest layer where the wind shear is
at least +/- 30 kts within 2,000 ft AGL."

| | |
|---|---|
| **Known** | The field is a wind speed over the surface–610 m layer; WDIR and DIST share its level and its nonzero cells; NBM documents the three as LLWS height, speed and direction guidance for TAFs; the v3.2 algorithm keeps only layers with a ≥ 30 kt speed difference and outputs the speed at the top of the strongest-shear layer. |
| **Inferred** | Zero means no LLWS diagnosed, not calm. Every nonzero cell is an NBM ≥ 30 kt shear event, which is why no value is under 30 kt (smallest seen 30.3 kt). The shear magnitude itself is not in the GRIB2. NBM's shear is a scalar speed difference, whereas NWSI 10-813 and ICAO call for a vector difference. |
| **Unknown** | Whether NBM v4.x still uses the v3.2 algorithm: v3.2 can only place the top at 500/1,000/1,500/2,000 ft, yet DIST has 34 distinct heights (none under 1,000 ft in the sample), so v4 may blend or interpolate. How models are combined now (VLab gives "Equal-weighted" for direction, nothing for speed or height). Whether the 30 kt cut, the layers and the normalisation are unchanged. |

**The limit, plainly.** The G-AIRMET LLWS criterion is "air speed loss or
gain of 20 kts or more below 2000 ft AGL". NBM never flags shear between 20
and 30 kt, so an NBM-based LLWS first guess is a **conservative subset** of
the operational criterion: it can only show events NBM rated at ≥ 30 kt,
and no threshold on this field recovers the 20–30 kt cases.

**So the threshold filters on top-of-layer wind, not on shear.** Because
every nonzero value is already a ≥ 30 kt shear event, the default is the
field's floor, 30 kt: `>= 30` selects exactly the cells NBM flags. Raising
it keeps only events whose *top* wind is stronger, which says nothing more
about the shear. The old 40 kt default discarded 48.7% of flagged cells
across 15 native grids (2026-11-12 15Z, 21Z and 2026-11-13 03Z, f006–f018)
and 39.3% in our CONUS cache (2026-11-13 09Z package). Native distribution
of the nonzero values: p1 31.9, p10 35.0, median 40.4, p90 48.2, max 75.4 kt.

### 4A.3 Why `nearest` for LLWS and `linear` for surface wind

The LLWS field is a **sparse event field**, and now we know why (4A.2): it
is zero wherever NBM diagnosed no LLWS, and the top-of-layer wind of a
≥ 30 kt shear event elsewhere. About 97–99.7% of cells are zero (99.7% on
2026-10-04 06Z f006; 97.2–98.2% on the November 2026 cycles checked), and
the smallest nonzero value is 30.3 kt. It is a flag that carries a
magnitude, not a wind speed with shoulders. Linear interpolation
between a 0 and a 30 invents 15 kt values that do not exist in the model
and blurs thin features into their neighbours, so the regrid is `nearest`:
every output value is a value NBM actually produced.

Surface wind is an ordinary smooth field, and `linear` is what a smooth
field wants. It is also the slow path: `linear` builds a Delaunay
triangulation of the whole native grid (the 140–198 s per field cost
documented in `pipeline/hazards/mtn_obsc.py`), so the surface-wind job is
expected to be the long pole of the workflow. The 120-minute job timeout is
a hand-picked ceiling until a real run has timed it.

### 4A.4 Why the mask is smoothed, not the speeds

Neither layer is smoothed in Phase A. The cache holds the raw speed so
every Phase B parameter stays live.

In Phase B the smoothing is applied to the **yes/no mask** (a 0/1 grid,
Gaussian, re-cut at 0.5), not to the speed values:

| Smoothing | Effect on a real LLWS area at sigma 1.5 |
| --- | --- |
| Gaussian on the *speed values*, then threshold | area shrank **55%** |
| Gaussian on the *mask*, re-cut at 0.5 | area shrank **14%** |

Value smoothing fails on a sparse field because a 40 kt cell next to zeros
averages down below any threshold: the feature's own peak is what gets
smoothed away. Smoothing the mask asks the question that is actually wanted
("are most of the cells around here a yes?") and removes single-cell
specks and ragged edges without eroding the feature. (Figures are from
testing on that real LLWS area; the synthetic area-retention test in
`tests/test_tango.py` pins the same behaviour on a constructed field.)

The *unthresholded* smoothed mask is kept and is what gets contoured at
0.5, which places the polygon edge between cells (sub-pixel) instead of
on a cell boundary.

### 4A.5 Order of operations, and why

1. `mask = speed_kt >= threshold`
2. smooth the mask, re-cut at 0.5
3. re-apply the gate (ARTCC area of responsibility)
4. raster closing at the neighborhood radius, gate re-applied, then fill
   enclosed gaps smaller than the minimum area
5. contour the real-valued layer at 0.5, filter by area, smooth the boundary
   (0.02°), simplify (0.05°), then drop any part smoothing split off a
   polygon that is below the minimum area — never the largest part (§1)
6. per-polygon properties (`peak_speed_kt` from the *raw* grid,
   `area_sq_mi`, `category`, `phenomenon`)

This is MTN OBSC's raster path (§4.4) with the smoothing step added. The
gate comes *after* smoothing because smoothing bleeds across the boundary;
it is applied again after the closing for the reason §4.4 gives. The gate
is ARTCC only: **no land mask**, because neither hazard is a terrain
hazard and a coastal-waters wind or shear area is exactly what should be
drawn. This was confirmed with the forecaster.

### 4A.6 Why `>=`

The directive's wording is "30 knots **or greater**". A cell at exactly the
threshold is therefore a yes, and `tests/test_tango.py` checks both sides:
a block at exactly 30.0 kt produces a polygon, one at 29.99 does not.

### 4A.7 Why the cache stores knots × 2

`save_grid_cache` has always quantized to `uint8` and assumed 0–100
percentages. Wind speed in whole knots would throw away half-knot
resolution that matters right at a 30 kt threshold, and float32 is ~70×
larger. The optional `scale` argument stores `round(value × scale)` as
`uint8` and divides on load; Tango uses `scale=2`: **0.5 kt resolution,
127.5 kt ceiling**, same file size class as the probability caches. Values
above the ceiling are clipped, not wrapped (the default path wraps, which
would turn a 130 kt cell into 4 kt). The scale is written into the file,
so a mismatched load raises instead of silently returning knots × 2. With
`scale=None` the function is bit-identical to what it was.

**The 0.5 kt resolution moves the effective threshold down by 0.25 kt.**
Speeds are rounded to the nearest half knot when the cache is written, and
the threshold is then applied to the rounded value (`>=`, §4A.6). A cell is
therefore flagged from `threshold - 0.25 kt` upward: at a 30 kt threshold a
29.8 kt cell is stored as 30.0 and counts, while 29.74 kt is stored as 29.5
and does not. (For LLWS this cannot matter at the default: the field has no
values between 0 and 30.3 kt.) Reported peaks are likewise multiples of 0.5 kt (a 43.3 kt cell
is reported as 43.5). `tests/test_tango.py` pins both.

**Snapshots are built from the reloaded cache.** The driver writes the cache
first, reads it back through the same `load_grid_cache(scale=...)` call the
web app uses, and polygonizes that grid (`cache_and_polygonize` in
`tango_common.py`), so a published snapshot equals the web app's default
recompute by construction. Before this, the snapshot came from the in-memory
float grid and could differ from the recompute by one of the two rounding
effects above.

### 4A.8 Uncalibrated placeholders

**Everything below is a first guess. None of it has been checked with a
forecaster or against legacy products.** TANGO now publishes on the same
six-hourly schedule as IFR and MTN OBSC, so these placeholders reach the
data branch every cycle; both TANGO manifests carry `"uncalibrated": true`
to say so in the data itself.

| Parameter | Default | Live range |
| --- | --- | --- |
| STG SFC WND threshold | 30 kt (the directive's number, but whether NBM 10 m sustained wind at 30 kt matches the product is untested) | 20–50 |
| LLWS threshold (minimum top-of-layer wind of NBM-flagged events) | 30 kt: the field's floor, so it selects exactly the cells NBM flags (4A.2) | 30–60 |
| Mask smoothing sigma, STG SFC WND | 1.5 cells | 0–3, step 0.5, 0 = off |
| Mask smoothing sigma, LLWS | 1.0 cells (see below) | 0–3, step 0.5, 0 = off |
| Neighborhood radius, STG SFC WND | 50 nm (borrowed from MTN OBSC) | — |
| Neighborhood radius, LLWS | 15 nm, set with the 30 kt threshold from five cycles in two regimes (November 2026); was 25 nm, chosen by eye at 40 kt from two frames in one regime (SW AZ/NM, 2026-10-04); see 4A.9 | — |
| Minimum area, STG SFC WND | 1,000 sq mi | — |
| Minimum area, LLWS | 300 sq mi (see below) | — |

LLWS is now grounded at the threshold and still a placeholder everywhere
else. The field *is* a shear diagnostic, NBM's TAF LLWS guidance (4A.2),
and the 30 kt default shows everything NBM flags; but NBM's own cut is
30 kt against G-AIRMET's 20 kt, so the layer is a conservative subset of
the product criterion, and sigma, radius and minimum area are untested
against it. The radius was changed with the threshold (25 → 15 nm) because
the two are one default pair: at 30 kt the old 25 nm hulled the extra,
scattered cells (4A.9).

**LLWS sigma 1.0 and minimum area 300.** LLWS events are small and sparse,
and the shared 1.5 / 1,000 defaults were set with surface wind in mind. The
measured effect, on one real cycle (package 2026-11-10 15Z, NBM 09Z, the
first scheduled TANGO run), recomputed from its published caches:

| | Old (σ 1.5, 1,000) | New (σ 1.0, 300) |
| --- | --- | --- |
| F00 | 8 polygons, 25,386 sq mi | 8, 35,551 |
| F03 | 2, 12,395 | 3, 18,662 |
| F06 | 2, 10,313 | 3, 11,701 |
| F09 | 5, 21,750 | 5, 25,096 |
| F12 | 5, 34,551 | 10, 42,336 |
| **All hours** | **22, 104,395** | **29, 133,346** |

The two changes do different things. Sigma alone (1.0, 1,000) keeps the
count at 22 and adds ~25% area, because less smoothing erodes thin LLWS
features less. The minimum area alone (1.5, 300) adds 6 polygons and ~3%
area: 7 of the 29 new-default polygons are under the old 1,000 sq mi floor,
the smallest 350 sq mi. One cycle in one regime -- a check, not a
calibration.

### 4A.9 What the neighborhood radius does, and two known behaviors

**The radius is a morphological closing, so it bridges gaps up to about
twice its value.** `close_mask` dilates the mask by `neighborhood_radius_nm`
and then erodes it by the same amount. Two flagged areas closer together
than roughly 2 x radius grow into each other during the dilation and stay
joined after the erosion, and so does any concave notch narrower than that.
At 50 nm (the surface-wind default) that is up to about 100 nm between
clusters; at 15 nm (the LLWS default) about 30 nm. This is
different from a buffer: an isolated cluster comes back to roughly its own
size, but a *group* of small clusters is joined into one footprint that
includes the empty ground between them. It is the only parameter that
joins clusters, and for a sparse field like LLWS it is by far the largest
influence on polygon area.

Measured on the 2026-10-04 03Z cycle at the settings of the time (LLWS,
40 kt, sigma 1.5, minimum area 1,000 sq mi), from the cached grids. This
is the measurement the original 25 nm default was chosen from; the cycle
is no longer cached, so it has not been re-run at the current defaults:

| Radius | F00 polygons / sq mi | F06 polygons / sq mi |
| --- | --- | --- |
| 15 nm | none | none |
| 25 nm | 1 / 1,716 | 1 / 2,116 |
| 35 nm | 1 / 2,329 | 1 / 3,340 |
| 50 nm | 1 / 2,636 | 1 / 5,499 |

At F06 the smoothed mask inside the AOR is **938 sq mi**; the 50 nm closing
turns it into **5,481 sq mi** (final polygon 5,499), about 5.8 times, while
the raw cells at or above 40 kt inside the AOR total 1,480 sq mi. The
polygon is a hull joining three clusters in southern Arizona through a
thin corridor, and much of its interior holds no flagged cell. At F00 the
same step takes 535 sq mi to 2,605 (raw in-AOR: 822 sq mi). Filling
enclosed gaps changed nothing in either case.

**Why the default changed from 25 to 15 nm: at 30 kt the 25 nm closing
hulls.** When the threshold went from 40 to 30 kt (4A.2), the radius was
re-measured with it. Recomputed from five cached cycles (packages
2026-11-11 09Z and 15Z, 2026-11-12 09Z, 2026-11-13 09Z and 15Z; F00–F12,
25 package-hours; sigma 1.0, MIN AREA 300), with "fill" the share of a
polygon's area made of NBM-flagged cells:

| | Polygons | Area (summed) | Vertices | Area-weighted fill | Area in polygons under 50% fill |
| --- | --- | --- | --- | --- | --- |
| 40 kt, 25 nm (old default) | 107 | 1.21 M sq mi | 2,321 | 65% | 19% |
| 30 kt, 25 nm | 172 | 2.20 M sq mi | 3,804 | 49% | 41% |
| **30 kt, 15 nm (current default)** | 205 | 1.71 M sq mi | 4,447 | 63% | 21% |
| 30 kt, 10 nm | 234 | 1.45 M sq mi | 5,108 | 72% | 7% |

The extra flagged cells at 30 kt are often a scattered field, which the
25 nm closing joined into hulls with much empty interior; but some are
coherent areas the 40 kt default missed almost entirely (the Southeast,
2026-11-12 09Z F03: a 3,304 sq mi sliver in California was the largest
polygon at 40 kt; at 30 kt / 15 nm the largest is the Carolinas event,
35,609 sq mi at 75% fill). The worst 25 nm cases, side by side:

| Package | Hr | 25 nm: polygons | largest (sq mi, fill) | 15 nm: polygons | largest (sq mi, fill) |
| --- | --- | --- | --- | --- | --- |
| 2026-11-13 15Z (Great Basin) | F12 | 13 | 180,956, 44% | 16 | 118,701, 54% |
| 2026-11-13 15Z | F09 | 12 | 38,504, 27% | 13 | 18,281, 50% |
| 2026-11-12 09Z (S Oregon) | F06 | 5 | 15,734, 32% | 7 | 10,621, 40% |
| 2026-11-12 09Z (S Oregon) | F09 | 3 | 17,228, 29% | 3 | 14,181, 35% |
| 2026-11-12 09Z (S Oregon) | F12 | 3 | 8,260, 23% | 4 | 4,445, 33% |

15 nm brings the fill back to the old level without losing the new
events. It does not fix every case: the southern Oregon frames stay
under half filled at 15 nm (their flagged cells are a loose scatter at
the 0.025° cache scale), and 10 nm would tighten them further at the cost
of more, smaller polygons and more vertices. One package not used to
choose the value (2026-11-10 15Z, F00–F12) shows the same pattern: fill
63% at 40 kt / 25 nm, 44% at 30 / 25, 60% at 30 / 15.

**The cost of the smaller radius.** More polygons (172 → 205) and more
vertices (3,804 → 4,447) than 30 kt at 25 nm, because fewer clusters are
joined; total area is lower (2.20 M → 1.71 M sq mi), because less empty
ground is enclosed.

**The LLWS default is 15 nm, and it is a placeholder, not a calibration.**
It comes from five cycles in two regimes (Pacific Northwest / Great Basin
and the Southeast, all November 2026), judged by one measure (fill
against NBM's own flagged cells), and checked on one more package. The
25 nm it replaced was chosen by eye from the F00 and F06 frames above,
two frames from one regime (SW Arizona / New Mexico, 2026-10-04, at
40 kt). Neither value has been tested against a forecaster's idea of the
right footprint, against convective-season events, or against PIREPs; the
radius stays adjustable in the viewer and remains a forecaster decision.
The threshold and the radius are one default pair: changing either should
re-run the A/B above. Surface wind keeps 50 nm, which has
not been examined for that layer.

**Radius 0 (or 15 nm on that cycle, at the settings of the time) produced
no polygon, and that was the minimum area at work.** The flagged cells
there were many small clusters, none of which reached 1,000 sq mi on its
own, so without the closing to join them every one was dropped. The
current minimum area is 300 sq mi, which is part of why 15 nm now draws
polygons. For this field the radius and the minimum area are in effect a
single decision.

**Known behavior: smoothing can trim a cluster's peak cell.** Smoothing the
mask re-cuts the edge at 0.5, so a one- or two-cell protrusion is removed
even when it holds the strongest wind. `peak_speed_kt` is read from the raw
grid *inside the final polygon*, so it can be lower than the true maximum
nearby. At F06 the in-AOR maximum is 60.5 kt at 32.47N 110.85W, on the
polygon's southern edge, and the polygon's own peak is 57.5 kt at 50 nm
(60.5 kt at 35 nm, where the outline happens to enclose it).

**Known behavior: small isolated clusters are dropped.** Smoothing removes
clusters of a few cells, and the minimum-area filter removes what is left
below 1,000 sq mi. At F00 the in-AOR maximum, 47.5 kt at 45.60N 85.03W in
northern Michigan, is a cluster of five cells and produces no polygon;
the F00 polygon is the Arizona and New Mexico cluster. A strong but small
LLWS signal is therefore not guaranteed to be drawn. The size to which
that matters is the minimum area, which is also uncalibrated.

### 4A.10 Web app routes

`webapp/artifacts.py` lists the two layers as hazards `sfc_wind` and `llws`.
Both come from the one `data-tango` branch (`ARTIFACT_BRANCH_SFC_WIND` and
`ARTIFACT_BRANCH_LLWS` override it), each with its own manifest. Sharing a
branch is safe because every hazard fetches its own manifest URL and files
and is swapped in under its own cache directory; one layer failing to
publish leaves the other serving.

`webapp/tango_routes.py` registers three GET routes per layer
(`register_tango_routes(app)`, called from `webapp/main.py` before the
static mount):

| Route | Returns |
| --- | --- |
| `/api/hazards/{sfc_wind,llws}/manifest` | the loaded manifest (503 until loaded) |
| `/api/hazards/{key}/{fxx}` | the stored GeoJSON snapshot (404 unknown hour, 503 not loaded) |
| `/api/hazards/{key}/{fxx}/recompute` | Phase B re-run from the cached grid |

There is no PGEN or XML export for these layers; the export format is
undecided, so the routes take no `format` parameter.

**Why the paths are literal.** The routes are generated in a loop, but each
is registered as its own literal string (`/api/hazards/llws/...`), not as
`/api/hazards/{key}/...`. A `{key}` parameter would also match `ifr` and
`mtn_obsc` and compete with their routes, whose behavior must not depend on
registration order. Within a layer, `/manifest` is registered before
`/{fxx}` for the usual reason: a generic string parameter would otherwise
take the word "manifest" for an hour.

**Recompute parameters and bounds.** The names match `polygonize_tango_grid`
and the manifests; the defaults come from the layer's config; out of range
is a 422 before any computation:

| Parameter | Bound | Why |
| --- | --- | --- |
| `speed_threshold_kt` | the layer's own range: sfc_wind 20-50, llws 30-60 | the range the slider is meant to offer; below it the field is mostly noise, above it nothing is left |
| `smooth_sigma_cells` | 0-3 | past 3 the Gaussian is wider than the features, and cost grows with the kernel |
| `neighborhood_radius_nm` | 0-150 | the closing runs two distance transforms over a 2.7M-cell grid, and past ~150 nm it joins whole regions (§4A.9) |
| `min_area_sq_mi` | 0-10,000 | above that nothing survives |

A cache that lacks the `speed_kt` grid, or was written with a different
scale, is a 409 with a message naming the workflow to re-run, the same way
the MTN OBSC route reports an outdated cache.

**What recompute costs, measured on the real `data-tango` cycle
(2026-10-04 15Z).** The first recompute after a process start took about
8.4 s, of which about 7.1 s was rasterizing the ARTCC boundary onto the grid
for the first time. That mask is memoized per process by grid shape (a second
lookup is effectively free), and is shared by both layers and all hours, so
only the first request per process pays it. Warm calls took roughly
0.7-1.2 s; most of it is the closing's two distance transforms. An hour with
nothing flagged returns in about 0.09 s. The cache is per process, so each
worker pays the first-call cost once.

**Stored snapshot versus default recompute.** They are equal. The pipeline
polygonizes the grid it reads back from the knots x 2 cache, the same grid
the recompute route loads, so geometry and properties match exactly at the
layer defaults (§4A.7 has the rounding this implies).

## 5. The pixel/lon-lat convention

Two conventions differ by exactly half a cell:

- **corner-based** — `GridSpec.to_affine()`, GDAL/rasterio: integer = cell
  edge, cell *i* spans [*i*, *i*+1], centre at *i*+0.5.
- **centre-based** — numpy, `skimage.measure.find_contours`,
  `skimage.draw.polygon`: integer *i* **is** cell *i*.

`pipeline/polygons.py` mixed them in both directions: contours came out
half a cell northwest, rasterized masks sat half a cell southeast. They
cancelled wherever one fed the other, which is how it survived — ~1.8 km at
0.025° / 38.5N.

`to_affine()` keeps the corner convention, because a geotransform handed to
any standard tool has to mean what that tool thinks it means. The half-cell
now lives in `GridSpec.pixel_to_lonlat()` / `lonlat_to_pixel()`, which are
exact inverses by construction because both derive from the same affine.

**Verify against an external anchor, not an internal round trip.** This is
the part worth carrying forward. A round trip proves the two directions are
inverses; it cannot see a uniform offset, and the broken code round-tripped
perfectly while sitting half a cell off the ground. So did a
contour-then-rasterize check — the two errors cancelled exactly. What has
teeth is an anchor (index (0,0) is the centre of the top-left cell) plus
ground-truth checks (a contour landing on real cell edges, a lon/lat
rectangle rasterizing to exactly its cells). All three fail on the old
behaviour; the round trips do not. See `tests/test_polygons.py`.

Both conversions use `@` rather than `*` for the affine multiplication.
Same transform — `affine` raises a `PendingDeprecationWarning` on `*`, and
these two run per contour vertex, so `*` was emitting ~83,000 warnings per
test run and burying everything else in the log.

---

## 6. Export

`pipeline/pgen_xml.py` writes NMAP2 PGEN product XML, byte-matched against
real NMAP2 exports.

**No vertex budget on the label-grid path.** There is no PGEN or NMAP2
vertex limit — the old 25-point budget was an invented constraint — and
Douglas-Peucker applied per ring is the mechanism by which two areas that
traced the same boundary can come apart into a gap or an overlap in the XML
a vendor receives. Vertex count on that path is governed upstream by
`CONTOUR_RESOLUTION_DEG` instead. v1 and MT_OBSC keep the budget: their
rings are already simplified and have no shared-boundary guarantee left to
protect.

**Disjointness is checked at the boundary.** `assert_rings_disjoint()` runs
over the rings about to be serialized, per hazard and forecast hour, and
raises. Rings sharing an *edge* pass — that is the normal adjacent case,
and two polygons meeting along a line intersect in zero area — while shared
interior area or containment fails. It is not enforced on v1 or MT_OBSC,
which overlap by construction; enforcing there would turn the revert into
an export that always raises.

The check exists because three separate times a vector operation
downstream of a sound polygonization has quietly undone it. An upstream
invariant that is not re-checked at the boundary is folklore.

### Tags

The `tag` attribute is the thread linking F00/F03/F06/F09/F12 into one
time-evolving hazard. NMAP2 draws polygons sharing a tag as one feature
through time, and the BUFR smear — the swept area between consecutive
snapshots — is built by walking a tag from hour to hour. A tag scheme
that cannot say "this is the same area, three hours later" cannot produce
a smear at all.

`pipeline/tag_tracking.py` implements the five rules from the AWC
G-AIRMET snapshot/tagging training document:

1. **Continuation** — a polygon at hour N that intersects a polygon at
   hour N−1 inherits that polygon's tag.
2. **Ending** — a hazard ends by *absence*: no polygon carries its tag at
   the next hour. There is nothing to write for this; it falls out of
   rule 1.
3. **Split** — one parent, several children: all children take the
   parent's tag. Several polygons sharing a tag within one hour is legal.
4. **Merge** — several parents, one child: the child takes the **lowest**
   parent tag; the others end by absence.
5. **New** — no intersection with any previous-hour polygon: the next
   unused integer. Numbers belonging to ended tags are never reused.

`min()` over the intersecting tags implements rules 3 and 4 at once,
without either case being detected — a split is several children each
finding one parent, a merge is one child finding several. That matters
more than it sounds: the messy real cases are simultaneous splits and
merges, and a classifier would have to pick one label for them.

Settled decisions, deliberately not configurable:

- **"Intersects" is any contact, boundary touching included** —
  shapely's `.intersects`, not an area threshold. Two areas meeting along
  a shared edge intersect in zero area but are plainly one hazard
  continuing, and the label-grid polygonizer produces that contact
  routinely.
- **Each hazard layer is independent and starts at 1.** The IFR file and
  the MT_OBSC file do not share a counter.
- **Only the previous hour is consulted.** A feature absent for one
  snapshot returns with a new tag — per the doc, a three-hour gap is a
  new hazard, not a continuation.
- **Standard hours only** (0/3/6/9/12). No specials.
- **`tag` stays numeric.** The desk letter is already a separate `Gfa`
  attribute.

This replaced unique-sequential numbering, which gave every polygon its
own tag and so asserted that nothing was ever the same hazard twice. That
scheme was adopted after an August run produced heavy overlapping smears,
on the reasoning that a shared tag makes NMAP2 draw the polygons as one
evolving feature — **which is the intended behaviour, not the defect**.
What actually broke was the assigner: centroid-proximity matching, which
paired polygons nowhere near each other, on top of within-hour overlaps
that were a polygonization bug. Both are fixed — overlaps are now
rejected at the export boundary by `assert_rings_disjoint()` — so the
reason for avoiding reuse is gone, and avoiding it costs the snapshot
relationship the format exists to carry.

---

## 7. Legacy MTN OBSC overlay

`data/boundaries/legacy_mtnobsc.json`, drawn as the `LEGACY MTN OBSC` layer
(off by default). **Display only** — it feeds no gate, mask, or filter, and
a test asserts nothing under `pipeline/` references it.

Terrain-derived areas outside the legacy boundaries are **not** assumed
wrong. The legacy areas are broad-brush because the resolution to do better
never existed; surfacing genuine relief they miss is a goal of this tool.

`data/boundaries/LEGACY_MTNOBSC.md` carries the caveats that decide how far
to trust the geometry: offset bearings computed as TRUE (≈20 nm of
displacement at `70NW_PQI` if NMAP treats them as magnetic), `YSC`
substituted with Sherbrooke airport, and eight identifiers that collide
with foreign navaids resolved US-first.

---

### 7.1 Regenerating it, and the identifier

`scripts/build_legacy.py` rebuilds the file from the VOR strings it
carries. It writes to `data/boundaries/legacy_mtnobsc.json` by default
(repo-relative) and takes the navaid table with `--navaids`; the table is
OurAirports' open dump, not vendored, with the download URL in the script
header. `tests/fixtures/navaids_subset.csv` is a verbatim subset of the
rows these three strings resolve, and
`tests/test_legacy_mtnobsc_overlay.py` asserts that regenerating from it
reproduces the committed file **byte for byte** — the script and the data
are two artifacts of one source, and nothing else keeps them in step.

The feature identifier is the `name` property. It was `area` in the
script's output while the viewer and the tests read `name`, which is worth
recording because of *how* it failed: in Python it was a loud `KeyError`,
but in the viewer it was silent. All three areas still drew; every tooltip
fell back to a plausible "legacy area"; and `CentralValleyCutout` lost the
dotted styling and the label that mark it as a hole in the Rockies area,
so it read as a third hazard area. Nothing on screen said otherwise.

The viewer now checks the loaded features and, if any lack `name`, shows a
warning in the layers panel naming the key it found instead, and logs the
same to the console. It deliberately does **not** disable the layer: the
geometry is still worth looking at, and a forecaster mid-calibration
should not lose the overlay over a property name. A missing *file* still
disables the toggle; that is a different condition.


## 8. Viewer panel structure

The right rail is `webapp/static/index.html` plus the accordion and export
wiring in `map.js`. It is written for **seven hazards, not two** — icing,
turbulence, LLWS, surface winds and freezing levels are planned — so the
shape matters more than it would for a two-panel rail.

```
LAYERS
  [x] IFR CIG/VIS        ▸     hazard row: expandable
        ADJUST                 ← steppers, APPLY / REVERT / APPLY ALL HOURS, resets
  [x] MTN OBSC           ▸
  TANGO                        category heading (a label, not a control)
  [ ] STG SFC WND        ▸     hazard rows, off by default, not in EXPORT
  [ ] LLWS               ▸
  [x] STATE BOUNDARIES         non-hazard row: no adjustors, no disclosure
  [ ] ARTCC BOUNDARIES
  [ ] LEGACY MTN OBSC
EXPORT
  hazards: [x] IFR  [x] MTN OBSC
  fcst hrs: F00..F12           (disabled — per-hour split not built)
  GENERATE GEOJSON + XML (THIS HOUR)
  DOWNLOAD PGEN (ALL HOURS)
```

**Adding a hazard** is a row in `index.html` and an entry in
`HAZARD_PANELS` (accordion) and `EXPORT_HAZARDS` (export panel) in
`map.js`. Nothing else in the rail is per-hazard.

**The TANGO rows** (strong surface wind, LLWS) use the same accordion,
steppers, APPLY and resets, through the same `HAZARD_PANELS`, `ADJUSTORS`
and `makeHourStore` machinery. Where they differ:

- **Defaults and bounds come from the server.** The markup holds disabled
  placeholders; `configureTango()` sets each stepper's min/max from
  `/api/hazards/{key}/parameters` -- the exact bounds `/recompute`
  validates, so a stepper cannot reach a 422 -- and its default from the
  layer's manifest (the parameters the scheduled run used). A change to a
  layer's defaults reaches the viewer with no edit to the front end.
  Steps (1 kt, 0.5 σ, 5 nm, 100 sq mi) are chosen so every current
  default sits on its lattice; a test checks it.
- **An empty hour is normal** for these sparse fields: a valid empty
  FeatureCollection, shown as "no polygons this hour" under the row
  header, with its settings seeded from the manifest.
- **Failures stay in the row.** 409 reads "data is being refreshed", 503
  and 404 "layer unavailable"; every TANGO loader catches its own errors,
  and parses every response through `readJsonOrDiscard`, which returns
  JSON for a success and null for a failure. That is for a uniform
  failure path only. An earlier version of this note said an unread body
  holds one of the browser's six connections per host; measured in
  Chromium, it does not (48 unread responses, up to ~1 MB each, and the
  next request still took 4–6 ms).
- **The cycle is shown in the row**, because TANGO runs as its own
  workflow and can lag the cycle in the header.
- **No export.** Neither layer is in `EXPORT_HAZARDS`; the TANGO export
  format is undecided.

Four rules the structure depends on:

- **The checkbox and the expander are siblings**, never nested. The
  checkbox is visibility only and the expander is expansion only, so a
  hazard can be visible and collapsed or hidden and expanded. Nesting an
  `<input>` inside the expander button would make one click do both, and
  is invalid HTML besides.
- **One row open at a time.** With seven hazards, several open adjustors
  would put the rail back to occupying a third of the screen, which is
  what this replaced. All collapsed on load.
- **Only hazard rows get a disclosure triangle**, so "this row has
  adjustors" is visible without clicking.
- **Exports are panel scope, resets are adjustor scope.** RESET THIS HOUR
  and RESET ALL HOURS undo what the controls above them did, so they stay
  in the row; GENERATE and PGEN act on the cycle, so they live once in
  EXPORT rather than repeated per hazard.

### Steppers and APPLY (replacing live sliders)

Each parameter is a **stepper** — a bounded number field with a `−` and
`+` button either side — rather than a slider. The parameters are
discrete (5 % probability, 250 ft relief, 500 ft clearance, 5 nm radius,
250 mi² area) and the rail is about 230 px wide, so a slider thumb moved
several steps per pixel and could not be set reproducibly. The field can
also be typed into; a typed value is snapped onto the field's
min/max/step lattice when editing finishes, so "47" becomes 45 and the
panel never shows a value the buttons could not have reached.

**Nothing recomputes on input.** Each parameter has two values: the
*applied* value, held in the per-hour store and matching the polygons on
the map, and the *pending* value in the field. While they differ the row
is marked (amber outline, `was N` under the label) and APPLY / REVERT
light up. APPLY copies pending into the store for the hour on screen and
fires **one** recompute for the whole parameter set; Enter in any field
does the same; REVERT copies applied back into the fields with no network
call. APPLY ALL HOURS writes the pending set against every hour in the
cycle and recomputes the one on screen — the others pick it up when
shown. The mountainous-area figure under RELIEF comes back with the
recompute, so it too updates on APPLY.

Two consequences worth knowing. GENERATE exports the **applied** set, not
the fields — a pending edit is not on the map, so it is not in a file
that claims to be the map. And each hazard's recompute carries a sequence
number, so if an APPLY is still in flight when the forecaster switches
hours, the slow response is discarded rather than painted over the new
hour (`recomputeCurrentSnapshot` / `recomputeCurrentMtnSnapshot`).

Wiring is one `ADJUSTORS` entry per hazard in `map.js` (store, buttons,
recompute function); the `−`/`+` buttons, Enter, dirty marking and all
three action buttons are driven off that list, so a new hazard's
adjustor is its markup plus one entry.

The hour checkboxes are present but **disabled**: per-hour file splitting
isn't built, GENERATE exports the hour on screen and PGEN covers all five,
exactly as they did before. A control that silently ignored its own state
would be worse than one that says it isn't ready.

The whole rail minimizes upward (▲/▼ in the LAYERS title bar) until only that
title bar remains, so the way back is always on screen. That state is **session-only
and lives in the DOM** — this environment has no `localStorage`, so a
reload comes back expanded, deliberately.

`tests/test_viewer_layout.py` pins all of this without a browser: chiefly
that every id `map.js` reaches for exists in the markup, which is the
contract a restructure breaks quietest.

---

## 8.5 Workflow dependency sets

Each workflow installs a different set, and a module-level import added
anywhere in `pipeline/` can silently widen what all of them need. This has
bitten twice, both times only at runtime in the one environment missing
the package:

- `fetch_terrain.py` imported `requests` at module level while
  `webapp/main.py` imports `load_terrain_grid()` from it — that endpoint
  500'd in production.
- The land-only baseline made `compute_output_grids` import
  `pipeline.boundaries` → `pipeline.polygons`, which imported `geojson` at
  module scope. Fetch Terrain Grid installs neither `geojson` nor
  `pyproj`, and the run died **after downloading all 1,708 tiles**.

`pipeline/polygons.py` therefore imports `geojson` and `pyproj` lazily,
inside the functions that wrap or measure finished polygons. Neither is
used by the boundary-mask path, which is the only part terrain reaches, so
keeping them lazy keeps the terrain job to `requirements-terrain.txt` —
`requests numpy scipy affine shapely scikit-image`. `shapely` and
`scikit-image` genuinely are needed there (unioning the coastline and
rasterizing it), and were the actual missing dependency once `geojson`
stopped being the first name to fail.

`tests/test_workflow_dependencies.py` walks each entry point's first-party
import graph — following imports inside function bodies, since that is how
`fetch_terrain` reaches `boundaries` — and asserts everything reached is in
the requirements file that workflow installs. It is static, so it cannot
see a dynamically constructed import; nothing here does that today.

**One lock for every set.** The four sets are still separate, as above, but
all four start with `-c requirements.lock`: one resolution of their union
for Python 3.12 (`.python-version`), generated by
`scripts/lock_requirements.py`. So numpy, scipy, shapely and the rest are
the same version in CI, every workflow and Railway, and they only change
in a deliberate upgrade PR. Each install is followed by
`lock_requirements.py --check-installed` (the Railway build too, via
`railpack.json`), which fails on any version that is not the locked one.
`tests/test_dependency_lock.py` keeps every workflow install on that path.

**The test suite is an entry point too.** `tests.yml` runs the whole suite
under the light set (`requirements.txt` + `requirements-dev.txt`), deliberately, so CI
fails if a module-level heavy import creeps into a path the webapp touches
— which makes the suite subject to the same failure. That was not covered
until a test importing `NBM_LEAD_TIME_OFFSET_HOURS` from
`pipeline.gairmet_cycle` (→ `fetch_nbm` → `requests`) passed locally and
failed only in CI. Entry points are the files pytest actually collects;
`demo_visualize.py` is excluded with a reason, and a test fails if anything
in `tests/` is neither checked nor recorded as a non-test.

**Deferred vs. required.** The walker tracks whether a module is reachable
by module-scope imports the whole way down, or only through a function-level
hop that may never run. Two rules make this accurate:

- An *entry point's own* function-level imports are **not** deferred — a
  script's `main()` runs its calls, and a test body executes. This is why
  `fetch_terrain` → `boundaries` → `shapely` is required outright, which is
  exactly the chain the terrain job died on.
- A function-level hop *deeper in* is deferred, and only those can be
  excused by `DEFERRED_AND_UNUSED` — with a reason, and only while the
  import still exists. An allowance never covers a module the entry point
  imports directly.

Without that distinction a blanket "tests may reach `requests`" allowance
would have excused the very CI-only break this section exists for; it was
verified by reintroducing that import and confirming the guard fails.

## 8.6 The terrain mosaic is checkpointed

Assembling the intermediate mosaic means downloading 1,708 Skadi tiles and
is nearly all of the job's wall time; everything after is a few minutes of
array work. The workflow now runs `--stage mosaic`, saves the checkpoint,
then runs `--stage grids`, so a failure downstream of assembly costs
minutes rather than the whole fetch.

The save uses `actions/cache/save` with `if: always()` rather than
`actions/cache`, which only saves at the end of a *successful* job —
exactly the case that does not apply. The cache key is deliberately coarse:
correctness rests on the checkpoint storing the bounds and downsample
factor it was built from, which `load_mosaic_cache` checks, because a key
can be forgotten to bump and that comparison cannot. A mismatched,
unreadable, or absent checkpoint is a refetch, never a wrong answer.

## 8.7 Caching, and saying when the data is stale

Nothing the app served carried `Cache-Control`, so browsers applied their
own heuristic freshness (RFC 9111 §5.2) and cached it. Observed:
`raw.githubusercontent` had `model_cycle` 09Z while a normal window showed
03Z and a private window showed 09Z. The server was correct throughout,
which is what made it hard to see — a six-hour-old polygon set is
pixel-for-pixel as plausible as a current one.

One middleware in `webapp/main.py`, not a per-route decorator: there are a
dozen data routes now and seven hazards' worth later, and a decorator that
must be remembered is one that will eventually be forgotten — invisibly.

- **`/api/*` → `no-store, no-cache, must-revalidate, max-age=0`** (plus
  `Pragma`/`Expires` for HTTP/1.0 intermediaries). The data changes every
  six hours and a recompute is keyed entirely on its query string.
- **The front end (`/`, `.html`, `.js`, `.css`) → `no-cache,
  must-revalidate, max-age=0`.** Not `no-store`: `StaticFiles` already
  sends an `ETag`, so revalidation is a 304 with no body — verified, 46 KB
  of `map.js` becomes an empty 304. What it prevents is worse than stale
  data: last week's `map.js` against this morning's data, silently
  disagreeing about what a property is called.

Error responses carry it too, so a cached 503 cannot outlive the outage.
Leaflet and the fonts come from versioned CDN URLs and are left cacheable.

### The staleness indicator

Headers stop the browser causing this; they cannot fix a publish that
failed. `artifacts.refresh_hazard()` deliberately keeps the last good
cycle serving rather than blanking the site
(`test_failed_refresh_keeps_the_last_good_cycle`) — right behaviour, but
silent. So the panel now computes the cycle that *should* be published
from the clock and warns when the loaded one is older.

Cycles are 03/09/15/21Z. The expectation is derived from the publish
window rather than from a fixed grace period — see §8.8 for how that
window is now defined. The warning triggers only
at a **full cycle** behind: the comparison uses the browser's clock, and a
modest clock error should not be able to raise a false alarm. It names the
loaded cycle, the expected one, how far behind, and both remedies — a hard
reload for a cache, `/api/data/status` for a failed publish. A timer
re-checks, so a page left open across a boundary notices.

## 8.8 Publish schedule, polling, and NBM arrival

The crons originally fired at **+0:20** past each synoptic hour. At that
point the matching NBM run is not posted, so `find_latest_gairmet_cycle()`
fell back to the previous NBM cycle and, with the +6h lead offset, rebuilt
the G-AIRMET cycle that was **already current**. The 15Z first guess did
not appear until 15:20Z — thirty-five minutes *after* the 1445Z issuance
it exists to seed.

The fix for that was a ladder of four retry crons per hazard, +1:15 to
+3:00. That is gone too, for reasons §8.9 covers: the attempts were not
arriving when they were scheduled, and each one did a full fetch and
generation before discovering it had nothing to publish.

### Check before doing the work

The single highest-value change, and what makes everything else
affordable. Each generate workflow now, **before `pip install`, before
waiting for NBM, and before fetching any data**:

1. resolves which NBM cycle it is for and which package that would
   produce — pure arithmetic, no network
   (`.github/scripts/resolve_target_cycle.py`);
2. reads the cycle currently on its data branch;
3. asks `should_publish_cycle.py` whether that package is newer.

If it would not publish, the job exits successfully in seconds. That
ordering — publish check *before* the poll — is deliberate: the +3:37
backstop's normal outcome is "already published", and it must not spend
an hour waiting for a cycle nobody is going to use.

Everything those steps import is **stdlib-only**, which is what lets them
run above the install, and `tests/test_workflow_dependencies.py` fails if
a third-party import ever creeps into their reach or the steps get
reordered.

### Polling for the target cycle

Once the run knows it *would* publish, it waits for its NBM cycle:

- probe whether the cycle is posted — an HTTP `HEAD` on the `.idx`, so
  nothing is downloaded, not even the index;
- if not, sleep `POLL_INTERVAL_MINUTES` (5) and re-check;
- continue until found, or until `POLL_WINDOW_MINUTES` (60) from **job
  start**;
- on finding it, run the pipeline once and publish;
- on running out of window, log the `nbm-not-yet` WARNING and exit
  successfully, having built nothing.

The window is measured from job start rather than from the synoptic hour
because job start *is* dispatch time now (§8.9) — it is a statement about
how long we are willing to wait after asking, and the backstop gets the
same 60 minutes from its own later start.

**It does not fall back to an older cycle.** The old behaviour, when the
target had not posted, was to rebuild the package from the previous NBM
run — which is the package already live, so the publish guard skipped it
after a full fetch and generation had been paid for. A run now builds the
cycle it came for or builds nothing.

`timeout-minutes` is derived from the schedule
(`job_timeout_minutes(hazard)` = poll window + work allowance = 90 for
IFR, 105 for MTN OBSC), so a wedged poll cannot sit on GitHub's
360-minute default and retuning the window moves the timeout with it.

**The two hazards are no longer staggered**, and that is a finding rather
than a simplification. The 15-minute gap existed to keep their pushes and
NBM fetches from overlapping. Checked directly: they force-push separate
orphan branches with disjoint file globs, their `concurrency:` groups are
separate, each job runs on its own runner with its own IP (so there is no
shared rate-limit bucket at NOAA), and only MTN OBSC reads the terrain
grid. The decisive point is that the stagger never prevented overlap
anyway — MTN OBSC runs 30+ minutes against IFR's 15–20, so under the old
+1:15/+1:30 crons the two were fetching from NOAA simultaneously on most
cycles. `scripts/dispatch_workflows.py` keeps a `--stagger-seconds` knob
at 0 in case that stops being true.

`NBM_LEAD_TIME_OFFSET_HOURS` stays at **6** — the forecaster has accepted
~4.5 hours of lead for fresher guidance.

The schedule lives in `pipeline/publish_schedule.py` (stdlib-only, so the
poller, the publish guard and the Railway dispatcher can all share it
without the fetch stack). The backstop cron, the Railway cron in
`railway.dispatch.json`, the job timeouts and the browser's staleness
constants are all generated or derived from it;
`tests/test_publish_schedule.py` fails if any of them drift.

The generate step is told which cycle to build via `NBM_SOURCE_CYCLE`
rather than re-deriving one: up to an hour passes between the pre-flight
and the fetch, and a newer cycle posting in between would produce a
package no guard had approved.

### Two skips that used to look the same

"Branch holds X; not publishing" distinguishes:

- **`already-published`** — the run's target cycle is one whose package is
  already on the branch. This is now the *routine* outcome for the
  backstop, and the message says so, because a log where the common case
  looks alarming is a log where the alarming case gets missed.
- **`nbm-not-yet`** — the run would build from an **older** NBM cycle than
  the one it is chasing. The workflows cannot produce this any more, so it
  means a hand-run pipeline fell back through
  `find_latest_gairmet_cycle()`. Warned about: nothing publishes either
  way, but a rebuild of the live package is never what anyone wanted.

The separate case of "the cycle never posted" is now the poller's, not the
guard's — it is the `nbm-not-yet` WARNING on stderr from
`await_nbm_cycle.py`, and it names the backstop that will try again.

### NBM arrival instrumentation

Every run emits one greppable line. The old `attempt=N/4` label described
a retry ladder that no longer exists; what replaced it answers the two
questions that actually matter, separately:

```
NBM-ARRIVAL hazard=ifr trigger=railway-cron target=...03:00:00Z \
            package=...09:00:00Z posted=yes job_start=...04:21:00Z \
            start_delay_min=1 detected=...04:53:00Z poll_wait_min=32 \
            arrival_min=113 arrival_measured=yes
```

- `trigger` — `railway-cron`, `schedule-backstop` or `manual`. If
  `schedule-backstop` lines start appearing regularly, the Railway service
  is broken and the pipeline is running on its safety net.
- `start_delay_min` — job start minus that trigger's nominal time. **The
  number that says whether §8.9 worked.** It was ~95 minutes on
  2026-09-07 and up to 4.5 hours by 2026-09-10; on a `workflow_dispatch`
  it should be ~0. `-` for a manual run, which has no schedule to be late
  against — a zero there would read as "started on time".
- `poll_wait_min` — how long we then waited for NBM.
- `arrival_min` — when the cycle appeared, measured from its own synoptic
  hour. NBM's latency and nothing else.
- `arrival_measured` — whether `arrival_min` is a real measurement or only
  an upper bound. It is a measurement when the poll actually *watched* the
  cycle appear. Found on the first probe, all we know is "at or before
  then" — and conflating those two is exactly how a platform delay came to
  look like an NBM delay.

### What this does to the staleness indicator

The app **normally holds a cycle ahead of the wall clock**: at 10:15Z it
serves the 15Z package, 4h45m before 15Z. Comparing the loaded cycle to
"now" would call every healthy state stale.

Stale means: the loaded cycle is older than the newest one that should
have *published*, following the normal path end to end —

| | |
|---|---|
| +1:20 | Railway POSTs `workflow_dispatch` to every hazard |
| +2:20 | the 60-minute poll for the NBM cycle closes |
| +3:05 | 45 more minutes to install, generate and push |

so `PUBLISH_WINDOW_CLOSE_MINUTES` is 80 + 60 + 45 = 185.

**Why +1:20.** It is timed to NBM's arrival, not ahead of it: the
forecaster reports NBM 21Z landing 2215–2230Z (+1:15 to +1:30), so the
job usually finds its cycle on the first probe and holds a runner for no
time. Over 2026-10-28 to 2026-11-11 (118 `NBM-ARRIVAL` lines across IFR,
MTN OBSC and TANGO), Railway runs started at +1:20 to +1:25; the cycle was
already posted at the first probe on all but two, and those two (IFR and
MTN OBSC, 2026-10-28 09Z) watched it land at +1:52, 30 minutes into a
60-minute window. No run logged `[nbm-not-yet]`. The cost of starting at
arrival is that `arrival_min` is almost always an upper bound
(`arrival_measured=no`).

**Deliberately not the +3:37 backstop.** That backstop could still publish
the cycle at ~+5:22, and waiting for it before saying anything would mean
hiding a real failure for over two hours to avoid one honest warning.
Past +3:05 the package genuinely *is* late; the backstop is a recovery,
not extra runway.

`expected_gairmet_cycle()` is the Python mirror of the browser's
`expectedGairmetCycle()`, exercised against frozen clocks either side of
the boundary and across midnight. The threshold is still a full cycle
behind, so browser clock skew cannot raise a false alarm.

## 8.9 Why the trigger lives on Railway

### What was measured

GitHub delays `schedule:` runs, and on this repository the delay is
**growing**:

| Date | Observed |
|---|---|
| 2026-09-07 | the 03Z package's four IFR attempts were scheduled at 22:15 / 22:45 / 23:15 / 23:45Z and **started** at 23:54 / 00:22 / 01:01 / 01:18Z — ~95 minutes late, every one |
| 2026-09-10 | up to **4.5 hours** late |

The consistency is the tell. All four attempts were delayed by nearly the
same amount, which is not what a busy runner pool looks like — it is what
a queue with a fixed backlog looks like.

### Why scheduled events cannot be relied on at this granularity

GitHub documents `schedule:` as best-effort and says runs may be delayed
during periods of high load, with scheduled events queued at the lowest
priority. That is fine for a nightly cleanup and useless for a product
with a deadline: the 03Z package exists to seed the **0245Z** issuance,
and a package that was designed to land ~4 hours ahead of it instead
arrived 2h45m ahead (Sep 7) and, at 4.5 hours of delay, would arrive
*after* the issuance it exists to seed.

No cron expression fixes this, because the expression is not what is
late. Moving the time earlier just moves the queue entry earlier; the
backlog is still in front of it.

Worse, we were contributing to it. The four-attempt retry ladder
quadrupled the number of scheduled runs this repository was putting into
that queue — eight per cycle across both hazards, thirty-two a day —
which very plausibly made our own delays worse. The instinct to add
scheduled attempts when scheduled runs are late is exactly backwards.

`workflow_dispatch` is not queued that way and starts promptly. So the
trigger moved off the platform's scheduler entirely.

### What runs instead

A **Railway cron service** in the same project as the web app runs
`scripts/dispatch_workflows.py` at `45 3,9,15,21 * * *`. It POSTs to
`/repos/{owner}/{repo}/actions/workflows/{file}/dispatches` for both
hazards with `ref: main` and an input `trigger: railway-cron`, so the run
can identify itself in the logs. It exits non-zero on any non-204 so
Railway marks the job failed rather than the pipeline silently going
quiet.

Deliberately stdlib-only (`urllib`, not `requests`): it runs in a minimal
container whose whole job is two HTTP POSTs, and making the one thing
that must not fail install the web app's dependency stack would give it a
large surface to fail on.

Setup is four fields in the Railway UI — config file, `GITHUB_TOKEN`,
cron schedule, start command — documented in
[`RAILWAY_DISPATCH.md`](../RAILWAY_DISPATCH.md) and in the script's own
header, which is where somebody debugging it at 3am will actually look.
The token is a fine-grained PAT scoped to this repository with a single
permission, `Actions: Read and write`; nothing here needs contents write.

### What the backstops are for

Moving the trigger off GitHub means a new single point of failure: if
Railway is down, the token expires, or the dispatch is simply never sent,
nothing happens at all. There are two backstops, in order:

| | When | Trigger | Covers |
|---|---|---|---|
| 1 | +2:30 | `railway-backstop`: a second Railway cron service, its own token (`railway.backstop.json`) | a primary dispatch that did not happen: a missed or crashed cron run, an expired primary token |
| 2 | +3:37 | `schedule-backstop`: one GitHub `schedule:` entry per workflow | Railway itself being down — the one trigger independent of Railway |

**Why Railway first and GitHub last.** GitHub's `schedule:` was meant to be
the backstop alone, but measured over 2026-10-28 to 11-11 it fired 2–356
minutes late (median 83) and skipped about 22 of 57 slots; 16 of the runs
that fired landed after the *next* synoptic hour, so `target_nbm_cycle()`
pointed them at the next cycle and they backed up the wrong package. A
Railway cron fires on time. +2:30 is after the primary's poll has closed
(+1:20 + 60 = +2:20) and before the viewer's staleness cutoff (+3:05,
§8.8), so on a bad day the package can still land before the viewer calls
it late (IFR's 15–20 minute run does; MTN OBSC's can run past +3:05).

**Both are cheap** because of check-before-work. On a normal day the
primary published the package around +1:40, so a backstop resolves its
cycle, reads the branch, sees `[already-published]` and exits in seconds
having installed nothing.

**Neither can race the run it backs up.** Each hazard's workflow has one
`concurrency:` group (`generate-ifr-polygons`, `generate-mtn-obsc-polygons`,
`generate-tango-polygons`), the same for every trigger, with
`cancel-in-progress: false`. A backstop that fires while an earlier run is
still publishing queues behind it, then finds the package published.
`tests/test_railway_backstop.py` pins all of this.

Three details matter for the GitHub entry:

- **One entry, not a ladder.** Adding scheduled runs to work around
  scheduled-run delay is what got us here.
- **:37, not :30.** `:00`, `:15`, `:30` and `:45` are the platform's most
  oversubscribed scheduled slots. This is the one trigger still exposed to
  that queue, so it is the one that can least afford to sit behind
  everybody else's cron. It does not fix the delay; it is free.
- **+3:37 after 21Z is 00:37 the next day.** The cron is generated by
  `cron_entries()` rather than hand-written, and the round-trip test fires
  each generated line at its own minute and asserts it reads back as the
  cycle it encodes — which is what catches that rollover.

### How we will know whether it worked

`start_delay_min` on the `NBM-ARRIVAL` lines (§8.8). A week of
`grep NBM-ARRIVAL` over the job logs should show it near zero for
`trigger=railway-cron`. If it does not, `workflow_dispatch` is being
queued too and this design needs revisiting rather than tuning.

The second thing to watch is how often `trigger=schedule-backstop`
appears at all. It should be rare; a run of them means the Railway
service needs attention, and the non-zero exit on a failed dispatch is
what should have said so first.

## 9. Known limits

- `MOUNTAINOUS_RELIEF_THRESHOLD_FT` and `TERRAIN_RADIUS_NM` are placeholders
  pending comparison against the legacy shapefile. Relief is now at least
  visible and adjustable (§4.7); `TERRAIN_RADIUS_NM` is not, being baked
  into the cached grid at fetch time.
- `DEFAULT_MIN_AREA_SQ_MI` is a placeholder awaiting a forecaster's
  choice — see §4.6 and `scripts/mtn_obsc_area_sweep.py`.
- The relief gate at 500 ft is permissive enough that, with uniform
  probability, the western US comes out as a single area of over a
  million square miles. That is `MOUNTAINOUS_RELIEF_THRESHOLD_FT`'s
  placeholder status showing, not the area filter's — see §4.7 for the
  slider and the numbers now available for choosing it.
- Flat valley floors whose terrain search radius reaches into surrounding
  mountains (California's Central Valley) are not addressed by any
  elevation cutoff; that is a `TERRAIN_RADIUS_NM` question.
- `cell_dimensions_km()` evaluates longitude spacing once at the domain's
  middle latitude, so the closing radius is 10–15% off at the north and
  south edges of a CONUS domain. Cell *areas* are computed per row, where
  the same error would accumulate.
- The area of responsibility (built from Natural Earth 1:10m) still holds
  1,150 sq mi of Canadian land, against the 1:10m Canada outline (2,610
  with the earlier 1:110m build), and oceanic FIRs are not covered — see
  §3.5.
- HZ, FU and BLSN are deliberately not automated for either hazard: no NBM
  field exists, and per AWC practice they are rare enough to add by hand.

---

## 10. Backlog

Open items: decided on, deliberately left to a separate change, not yet done. (§9 lists limits we accept; this lists ones we intend to fix.)

- **MTN OBSC FG rule.** IFR v2 tags FG where P(vis < 1 SM) ≥
  `FG_VIS_RATIO` × P(vis < 3 SM) (§2.1), but MTN OBSC's
  `_determine_weather_type()` (pipeline/hazards/mtn_obsc.py) still tags FG
  where P(vis < 1 SM) ≥ threshold. It likely has the same blind spot in
  California valley fog: on the 2026-11-28 21Z package, F12, P(vis < 1 SM)
  peaked at 36% statewide. Fix: the same ratio, as its own change, with
  its own real-data check.
- **Areas drawn below MIN AREA after redrawing at 0.1°.** MIN AREA is
  judged on the fine (0.025°) grid (§2.2 steps 3–4); the emitted polygon is
  traced from the 0.1° coarse grid and then arc-simplified, and can come out
  smaller. On the 2026-11-28 21Z package, F03, at MIN AREA 1,000, a New
  Hampshire `CIG/VIS BR/FG` area measured 1,023 sq mi on the fine grid and
  was drawn at 687 sq mi. **Pre-existing, not caused by the attribute-group
  split:** the code before it does the same (same package, F00, MIN AREA
  1,000: an Oregon `CIG` area of 1,241 sq mi on the fine grid drawn at 882
  sq mi). The split makes it more
  visible, because it produces more areas sitting just above the floor —
  this New Hampshire area is one of them. Possible fixes: judge MIN AREA
  (and the split floor) on the coarse grid, or require a margin above it.
