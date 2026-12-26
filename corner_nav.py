#!/usr/bin/env python3
"""
Corner/temperature navigator for gm/ID lookup tables.

Loads a set of lookup tables for one device generated at different process
corners and temperatures (generate_lookup_tables.py --corner/--temp; tables
store CORNER and TEMP_C) and shows how a gm/ID design point moves across
those conditions.

Usage:
    python corner_nav.py 'sky130_nfet_01v8_lvt_*_lookup.pkl' --gmid 8 10 12 15 --L 1
    python corner_nav.py ... --gmid 10 --L 1 --id 50u        # also show required W
    python corner_nav.py ... --fixed-size 10 1 0.62          # W(um) L(um) VGS(V)
    python corner_nav.py ... --gmid 10 --L 1 --json out.json

gmid mode: rows are the conditions (corner/temperature), columns the
designated gm/ID targets; a spread row shows max-min. fixed-size mode shows
what one frozen design point (W, L, VGS) does across the same conditions.
"""

import argparse
import glob
import json
import sys

import numpy as np

from lookup_query import load_lookup, parse_current, query, solve_gmid_rows

_CORNER_RANK = {"tt": 0, "ff": 1, "ss": 2, "sf": 3, "fs": 4}


def _condition_label(data):
    corner = data.corner or "?"
    temp = f"{data.temp_c:+g}" if data.temp_c is not None else "?"
    return f"{corner}/{temp}"


def _condition_key(data):
    return (_CORNER_RANK.get(data.corner, 9), data.temp_c if data.temp_c is not None else 1e9)


def load_conditions(patterns):
    """Expand glob patterns, load the tables, sort into a stable condition order."""
    paths = []
    for pat in patterns:
        expanded = sorted(glob.glob(pat))
        paths.extend(expanded if expanded else [pat])
    conds = []
    for p in paths:
        try:
            data = load_lookup(p)
        except (OSError, ValueError) as e:
            print(f"  skipping {p}: {e}", file=sys.stderr)
            continue
        if data.is_degenerate():
            print(f"  skipping {p}: degenerate table", file=sys.stderr)
            continue
        data.label = _condition_label(data)
        conds.append(data)
    conds.sort(key=_condition_key)
    devices = {d.device for d in conds}
    if len(devices) > 1:
        print(f"  WARNING: mixed devices in table set: {', '.join(sorted(devices))}", file=sys.stderr)
    return conds


def _fmt(v, spec):
    return "-" if v is None else spec % v


def _fmt_rds(r):
    if r is None:
        return "-"
    for div, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(r) >= div:
            return f"{r / div:.3g}{suffix}"
    return f"{r:.3g}"


def _nearest_l(data, l_um):
    """Nearest grid L in um, warning when the request is off-grid."""
    grid = data.L_um
    j = int(np.argmin(np.abs(grid - l_um)))
    hit = float(grid[j])
    if abs(hit - l_um) > 1e-6:
        print(f"  note: L={l_um:g}um off-grid ({data.device}), using grid L={hit:g}um", file=sys.stderr)
    return hit, j


def solve_condition(data, target_gmid, l_um, vsb, branch, id_target):
    """One design point (gm/ID target at L) evaluated in one condition table."""
    l_hit, _ = _nearest_l(data, l_um)
    rows, _ = solve_gmid_rows(data, target_gmid, vsb=vsb, branch=branch,
                              L_min=l_hit * 1e-6, L_max=l_hit * 1e-6, id_target=id_target)
    if not rows:
        return None
    r = rows[0]
    return {
        "VGS": r["VGS"],
        "A0": r["A0"],
        "RDS": r["RDS"],
        "FT_GHz": r["FT_GHz"],
        "ID_W_uA_um": r["ID_W_uA_um"],
        "W_um": r.get("W_um"),
        "gm_uS": r["gm_S"] * 1e6 if r.get("gm_S") is not None else None,
        "CGG_fF": r["CGG_F"] * 1e15 if r.get("CGG_F") is not None else None,
    }


def print_matrix(title, conds, cells, fmt, spread=True, col_labels=None):
    """cells: {label: [value per column]}  -> rows = conditions, spread row last."""
    n = len(next(iter(cells.values()), []))
    print(f"\n{title}")
    labels = col_labels if col_labels is not None else [str(i) for i in range(n)]
    print(f"  {'condition':<11}" + "".join(f"{l:>10}" for l in labels))
    for d in conds:
        row = cells[d.label]
        print(f"  {d.label:<11}" + "".join(f"{fmt(v):>10}" for v in row))
    if spread and n > 1:
        sp = []
        for k in range(n):
            vals = [cells[d.label][k] for d in conds if cells[d.label][k] is not None]
            sp.append(max(vals) - min(vals) if len(vals) > 1 else None)
        print(f"  {'spread':<11}" + "".join(f"{fmt(v):>10}" for v in sp))


def run_gmid_mode(conds, targets, l_um, vsb, branch, id_target, json_path):
    d0 = conds[0]
    l_hit, _ = _nearest_l(d0, l_um)
    vds = float(d0.VDS[0])
    print(f"Device {d0.device}  L={l_hit:g}um  VSB={vsb:g}V  VDS={vds:g}V  "
          f"branch={branch}  {len(conds)} conditions")
    print(f"Conditions: {' '.join(d.label for d in conds)}")
    if id_target is not None:
        print(f"ID target: {id_target * 1e6:g} uA")

    table = {}
    for d in conds:
        row = [solve_condition(d, t, l_um, vsb, branch, id_target) for t in targets]
        table[d.label] = row

    def column_get(d, k, j):
        r = table[d.label][j]
        return None if r is None else r[k]

    # metric name -> (dict-key, formatter)
    metrics = [
        ("VGS (V)", "VGS", lambda v: _fmt(v, "%.3f")),
        ("A0 (V/V)", "A0", lambda v: _fmt(v, "%.4g")),
        ("1/gds", "RDS", _fmt_rds),
        ("fT (GHz)", "FT_GHz", lambda v: _fmt(v, "%.4g")),
        ("ID/W (uA/um)", "ID_W_uA_um", lambda v: _fmt(v, "%.4g")),
    ]
    if id_target is not None:
        metrics += [
            ("W (um)", "W_um", lambda v: _fmt(v, "%.4g")),
            ("gm (uS)", "gm_uS", lambda v: _fmt(v, "%.4g")),
            ("Cgg (fF)", "CGG_fF", lambda v: _fmt(v, "%.3g")),
        ]

    out = {
        "mode": "gmid", "device": d0.device, "L_um": l_hit, "VSB": vsb, "VDS": vds,
        "branch": branch, "targets": targets, "conditions": [d.label for d in conds],
        "metrics": {},
    }
    for name, key, fmt in metrics:
        cells = {d.label: [column_get(d, key, j) for j in range(len(targets))] for d in conds}
        col_labels = [f"gmid={t:g}" for t in targets]
        print_matrix(name, conds, cells, fmt, col_labels=col_labels)
        out["metrics"][name] = cells
    if json_path:
        json.dump(out, open(json_path, "w"), indent=1, default=str)
        print(f"\nJSON written to {json_path}")


def run_fixed_size_mode(conds, w_um, l_um, vgs, vsb, json_path):
    d0 = conds[0]
    l_hit, _ = _nearest_l(d0, l_um)
    vds = float(d0.VDS[0])
    print(f"Device {d0.device}  fixed size: W={w_um:g}um L={l_hit:g}um VGS={vgs:+g}V  "
          f"VSB={vsb:g}V (VDS={vds:g}V)  {len(conds)} conditions")
    print(f"Conditions: {' '.join(d.label for d in conds)}")
    if w_um > 10 * d0.W_um or w_um < d0.W_um / 10:
        print(f"  note: W={w_um:g}um is >10x off the table reference width "
              f"({d0.W_um:g}um) - narrow/wide-device effects not captured", file=sys.stderr)

    rows = []
    w_scale = (w_um * 1e-6) / d0.W  # table data is per reference width; scale linear-W quantities
    seen_notes = set()
    for d in conds:
        l_d, _ = _nearest_l(d, l_um)
        res = query(d, L=l_d * 1e-6, vgs=vgs, vsb=vsb)
        for w in res.get("warnings", []):
            if w not in seen_notes:
                seen_notes.add(w)
                print(f"  note: {w}", file=sys.stderr)
        gds = res.get("GDS")
        rows.append({
            "ID_uA": abs(res["ID"]) * 1e6 * w_scale,
            "gm_uS": abs(res["GM"]) * 1e6 * w_scale,
            "GM_ID": abs(res["GM_ID"]),
            "A0": res.get("A0"),
            "RDS": 1.0 / (gds * w_scale) if gds and gds > 1e-15 else None,
            "FT_GHz": (res["FT"] / 1e9) if res.get("FT") is not None else None,
            "CGG_fF": res["CGG"] * 1e15 * w_scale if res.get("CGG") is not None else None,
        })

    metrics = [
        ("ID (uA)", "ID_uA", lambda v: _fmt(v, "%.4g")),
        ("gm (uS)", "gm_uS", lambda v: _fmt(v, "%.4g")),
        ("gm/ID", "GM_ID", lambda v: _fmt(v, "%.4g")),
        ("A0 (V/V)", "A0", lambda v: _fmt(v, "%.4g")),
        ("1/gds", "RDS", _fmt_rds),
        ("fT (GHz)", "FT_GHz", lambda v: _fmt(v, "%.4g")),
        ("Cgg (fF)", "CGG_fF", lambda v: _fmt(v, "%.3g")),
    ]
    cells = {d.label: [m[2](rows[i][m[1]]) for m in metrics] for i, d in enumerate(conds)}
    print(f"\n  {'condition':<11}" + "".join(f"{m[0]:>10}" for m in metrics))
    for i, d in enumerate(conds):
        print(f"  {d.label:<11}" + "".join(f"{cells[d.label][k]:>10}" for k in range(len(metrics))))
    if len(conds) > 1:
        sp = []
        for k, (name, key, fmt) in enumerate(metrics):
            vals = [r[key] for r in rows if r[key] is not None]
            sp.append(fmt(max(vals) - min(vals)) if len(vals) > 1 else "-")
        print(f"  {'spread':<11}" + "".join(f"{v:>10}" for v in sp))

    if json_path:
        out = {
            "mode": "fixed-size", "device": d0.device, "W_um": w_um, "L_um": l_hit,
            "VGS": vgs, "VSB": vsb, "VDS": vds,
            "conditions": [d.label for d in conds],
            "rows": {d.label: rows[i] for i, d in enumerate(conds)},
        }
        json.dump(out, open(json_path, "w"), indent=1, default=str)
        print(f"\nJSON written to {json_path}")


def main():
    p = argparse.ArgumentParser(description="Corner/temperature navigator for gm/ID lookup tables")
    p.add_argument("tables", nargs="+", help="lookup .pkl files (globs allowed)")
    p.add_argument("--gmid", nargs="+", type=float, default=None,
                   help="designated gm/ID targets in 1/V (e.g. 8 10 12 15)")
    p.add_argument("--L", type=float, default=1.0, help="channel length in um (default 1)")
    p.add_argument("--vsb", type=float, default=0.0, help="source-bulk voltage in V (default 0)")
    p.add_argument("--branch", choices=["strong", "weak"], default="strong",
                   help="which gm/ID(VGS) crossing to use (default strong)")
    p.add_argument("--id", type=parse_current, default=None,
                   help="bias current target (e.g. 50u); adds required W per condition")
    p.add_argument("--fixed-size", nargs=3, type=float, default=None,
                   metavar=("W_UM", "L_UM", "VGS_V"),
                   help="evaluate a frozen design point across conditions instead of gm/ID solving")
    p.add_argument("--json", default=None, help="write results to this JSON file")
    args = p.parse_args()

    conds = load_conditions(args.tables)
    if not conds:
        print("Error: no usable tables loaded", file=sys.stderr)
        sys.exit(1)
    if args.fixed_size:
        w_um, l_um, vgs = args.fixed_size
        run_fixed_size_mode(conds, w_um, l_um, vgs, args.vsb, args.json)
    elif args.gmid:
        run_gmid_mode(conds, args.gmid, args.L, args.vsb, args.branch, args.id, args.json)
    else:
        print("Error: give --gmid targets or --fixed-size W L VGS", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
