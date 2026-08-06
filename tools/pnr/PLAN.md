# Analog PnR Tool — Routing Plan

A PDK-agnostic analog place-and-route toolkit living under `tools/pnr/`. Targets
small analog blocks (a few transistors with matched pairs). The worked example is
the `vacask` double-tail dynamic comparator in `tt_ms_project` (10 MOSFETs, 5
matched pairs, common-centroid placement).

## Status

**Phase 1 (IHP, in progress):**
- ✓ PDK adapter framework + IHP SG13G2 adapter (layers, metals M1–M3, vias, model map)
- ✓ Vacask netlist parser + SPICE emitter (uses `parameters`/`subckt`/`ends` vacask syntax)
- ✓ IHP PCell unit-cell export via `klayout -z -r` (pycell4klayout); flatten + pin labels
  on TEXT 63/1 for S/G/D/B
- ✓ CC placement: 2-finger ABBA for all 5 pairs, edge dummies on M9/M10,
  ntap1/ptap1 rings around each CC block; writes placed GDS + `placement.json`
- ⧖ Maze router (`route.py`): in progress. The 2-layer grid A* router runs but
  hits an `IndexError` in `_neighbors` when the bounds expansion logic is applied.
  See "Where we stopped" below.
- ☐ DRC/LVS runner (`verify.py`) — file not yet created
- ☐ Orchestrator `pr.py` + `run.sh` — file not yet created

**Phase 2 (deferred):**
- sky130A adapter (needs `pip install gdsfactory` in `.venv`; PDK lives in
  `~/.ciel/ciel/sky130/versions/<hash>/sky130A`)
- gf180mcuD adapter (PDK not installed locally; only a stub in
  `ttsky_simple_dcache/tt/tech/`)

## Repository layout

```
tools/pnr/
├── pdk/
│   ├── __init__.py         # PDK registry: get_pdk(name) -> adapter instance
│   ├── base.py             # PDK/Layer/Metal/Via/PCellInfo dataclasses
│   ├── ihp_sg13g2.py       # IHP SG13G2 adapter (pycell provider + layer table)
│   └── sky130A.py          # stub: NotImplementedError("Phase 2")
├── parse/
│   ├── __init__.py
│   └── vacask.py           # vacask -> Subckt -> SPICE (no PDK dependency)
├── export_pcells.py        # run via `klayout -z -r`; emits unit_cells.gds + manifest
├── place.py                # CC placer (pip klayout); writes placed GDS + placement.json
├── route.py                # 2-layer grid maze router (pip klayout) — WIP
├── verify.py               # DRC + LVS runner via klayout -z -r — TODO
├── pr.py                   # orchestrator — TODO
└── run.sh                  # wrapper — TODO
```

## Architecture & reuse map

The tool maximises reuse of KLayout/PDK internal flows. Only CC placement,
dummies/mirror, and the maze router are custom; everything else calls KLayout or
PDK internals.

| Stage              | Reuse              | Source                                            |
|--------------------|--------------------|---------------------------------------------------|
| Device PCell export | PDK native         | IHP `sg13g2_pycell_lib` (pycell4klayout plugin)  |
| Netlist parse      | klayout built-in    | `db.NetlistSpiceReader` (pip wheel, confirmed)    |
| Reference netlist  | klayout built-in    | `db.NetlistSpiceWriter` for LVS                   |
| DRC                | PDK native          | IHP `tech/drc/ihp-sg13g2.drc` via `klayout -z -r` |
| LVS                | PDK native          | IHP `tech/lvs/sg13g2.lvs` via `klayout -z -r`     |
| CC placement       | **custom**          | `place.py` (no tool exists)                       |
| Routing            | **custom**          | `route.py` (built-in router absent from pip wheel)|

**Interpreter split** (driven by the pip-wheel constraint):
- `klayout -z -r` — for PCell export (pycell4klayout plugin) and DRC/LVS (PDK decks)
- `.venv/bin/python` — for place/route/pr (pip `klayout` 0.30.10); `db.NetlistSpiceReader/Writer`
  available here

## PDK adapter interface (`pdk/base.py`)

```python
@dataclass
class PDK:
    name: str
    root: Path
    lyt_path, lyp_path, drc_deck, lvs_deck: Path
    layers: Dict[str, Layer]        # name -> (gds_layer, gds_datatype)
    metals: List[Metal]             # ordered routing stack
    vias: Dict[str, Via]            # name -> via definition
    models: Dict[str, Tuple[...]]   # abstract_type -> (model patterns, PCellInfo)
    pin_layers: Dict[str, str]      # D/G/S/B -> layer name
```

The placer/router read only `layers`, `metals`, `vias`, `grid` — no PCell knowledge.

## Routing approach

2-layer grid maze router on `klayout.db` (pip wheel). KLayout's built-in
router/Netter is **not** in the pip wheel (verified: `db.Router`, `db.Netter`,
`db.HierarchicalRouter` all absent), so a custom router is required.

- Grid: 50 nm (`GRID_UM = 0.05`)
- Layers: Metal1 (8/0) and Metal2 (10/0), Via1 (19/0) between
- Track width: 0.20 µm (satisfies IHP M1 min 0.16, M2 min 0.20)
- Net priority: **vdd → vss → clkbar → clk → inn → inp → outn → outp → P → Q**
  (supplies first as wide rails, then matched-length clk/clkbar, then
  differential pairs, then internal nodes)
- Multi-terminal nets: build a minimum spanning tree via repeated A* between
  the nearest unconnected pin and the growing connected component
- Obstacles: existing M1/M2 shapes expanded by half-width + spacing; routed
  paths are marked as obstacles for subsequent nets

## Worked example: the vacask dtcmp comparator

Target netlist: `tt_ms_project/src/analog/vacask/netlist/dtcmp_ihp.sim` (45 lines).
Note: despite the conversation's "opamp" wording, this block is a **double-tail
dynamic comparator**, not an opamp — 10 MOSFETs:

| Pair    | Role                     | Model          | Orig W | Unit cells (2-finger) |
|---------|--------------------------|----------------|--------|------------------------|
| M1/M2   | PMOS reset switches      | sg13_lv_pmos   | 10 µ   | 2 × 5 µ (ABBA)         |
| M3/M4   | PMOS cross-coupled regen | sg13_lv_pmos   | 22 µ   | 2 × 11 µ (ABBA)        |
| M5/M6   | NMOS clk-gated regen     | sg13_lv_nmos   | 8 µ    | 2 × 4 µ (ABBA)         |
| M7/M8   | NMOS bottom cross-coupled| sg13_lv_nmos   | 10 µ   | 2 × 5 µ (ABBA)         |
| M9/M10  | NMOS input pair (offset-critical) | sg13_lv_nmos | 2 µ | 2 × 1 µ (ABBA + edge dummies) |

Nets: `inn, inp, clk, clkbar, outn, outp, vdd, vss` + internal `P, Q`.

> Note: the IHP LV devices are rated 1.5 V nominal; the comparator testbenches
> drive ±1.5 V (3 V total). This is out-of-spec for LV devices but irrelevant to
> *routing* feasibility — flagged for tapeout.

## How to run (once route.py is fixed)

```bash
# Prerequisites: klayout binary (for pycell + DRC/LVS), pip klayout in .venv
export IHP_PDK=~/projects/digital/pdk/IHP-Open-PDK/ihp-sg13g2

# 1. Export unit cells  (under klayout bundled interpreter)
klayout -z -r tools/pnr/export_pcells.py \
  -rd pdk=ihp-sg13g2 \
  -rd specs_json=<unit_cells.json> \
  -rd out_gds=<unit_cells.gds>

# 2. Place
.venv/bin/python tools/pnr/place.py

# 3. Route
.venv/bin/python tools/pnr/route.py <placed.placement.json> <routed.gds>

# 4. Verify (TODO)
klayout -z -r tools/pnr/verify.py ...
```

The orchestrator `pr.py` + `run.sh` will chain these once complete.

## IHP PCell export details (verified working)

IHP PCells live in `sg13g2_pycell_lib` and need the `pycell4klayout-api` shim on
`sys.path`:

```python
pdk_python = "IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python"
pycell_root = f"{pdk_python}/pycell4klayout-api/source/python"
sys.path.insert(0, pycell_root)
sys.path.insert(0, pdk_python)
import sg13g2_pycell_lib   # registers the "SG13_dev" library
lib = pya.Library.library_by_name("SG13_dev")
pcell_decl = lib.layout().pcell_declaration("nmos")  # or "pmos"/"ntap1"/"ptap1"
pcell_var = layout.add_pcell_variant(lib, pcell_decl.id(), {"w": "5u", "l": "0.5u", "ng": 1, "m": 1})
```

Each unit cell is flattened after instantiation, then S/G/D(B) pin labels are
added on TEXT 63/1 by geometry inference (source=leftmost M1 pin, drain=rightmost,
gate=GatPoly centre, bulk=rightmost Substrate shape for PMOS).

Key layer numbers (IHP SG13G2):
- Activ 1/0, GatPoly 5/0, Cont 6/0, Metal1 8/0, Via1 19/0, Metal2 10/0
- NWell 31/0, pSD 14/0, **Substrate 40/0** (NOT 13/0 — easy to miss)
- TEXT 63/0 (device label), TEXT.pin 63/1 (our added pin labels)

Pin-layer consistency gotcha: IHP nmos pins live on `.pin` datatypes (8/2, 5/2),
but pmos pins live on `.drawing` datatypes (8/0, 5/0). The export code checks
both, so don't assume one.

## Where we stopped (route.py)

`route.py` runs end-to-end but currently fails with
`IndexError: list index out of range` inside `GridRouter._neighbors` when the
planner accesses `self.obstacles[other_layer][gx - self.gx0][gy - self.gy0]`.
The cause is bounds-expansion mismatch: when pins sit outside the placed-cells
bbox, `route_layout` expands `router.gx0/gx1/gy0/gy1` but the obstacle grids
were sized for the original bounds. The `_rebuild_obstacles` method was added
to reallocate the grids after the expansion, but the call path has a bug
(possibly an off-by-one or a grid that wasn't rebuilt before A* runs).

**Resume by:**
1. Run `route.py` against `/tmp/opencode/gds_out/dtcmp_placed.placement.json`
   to reproduce.
2. Print `router.gx0/gx1/gy0/gy1`, `router.nx/ny`, and the failing
   `(gx, gy, layer)` triple right before the IndexError.
3. Likely fix: rebuild the obstacle grids **after** bounds expansion (the
   `_rebuild_obstacles` call is currently made *before* the ints are
   normalised — verify the call order in `route_layout`).
4. Once routing completes, inspect the routed GDS for shorted/unconnected
   nets and DRC violations.

Reference inputs (regenerable) live in `/tmp/opencode/gds_out/`:
`unit_cells.gds`, `dtcmp_placed.gds`, `dtcmp_placed.placement.json`. If that
dir is gone, regenerate via steps 1–2 above.

## Prerequisites (IHP)

- klayout binary 0.30.9 (`/usr/bin/klayout`) for PCell export + DRC/LVS
- pip `klayout` 0.30.10 in `.venv` (`/home/niels/projects/tt_ms_project/.venv/bin/python`)
- IHP-Open-PDK at `~/projects/digital/pdk/IHP-Open-PDK/ihp-sg13g2`
- Optional: `IHP_PDK` env var pointing at the PDK root

## Prerequisites (sky130, Phase 2)

- sky130A PDK lives in ciel at
  `~/.ciel/ciel/sky130/versions/<hash>/sky130A/`
- Requires `pip install gdsfactory` (not currently in `.venv`)
- KLayout tech + Python PCells at
  `.../sky130A/libs.tech/klayout/python/cells/`
- `layers_def.py` there is the reference pattern for the layer abstraction