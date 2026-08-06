#!/usr/bin/env python3
"""Analog common-centroid placement + tap/dummy insertion.

Consumes the static unit-cell GDS produced by export_pcells.py and the parsed
subckt, and produces a placed (but not routed) top-level GDS.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import math

import klayout.db as db

from pdk import PDK
from parse import Subckt, Device, resolve_param_value


@dataclass
class UnitCell:
    cell_name: str
    model: str
    w: float
    l: float
    bbox_um: Tuple[float, float, float, float]  # x, y, w, h

    @property
    def width(self) -> float:
        return self.bbox_um[2]

    @property
    def height(self) -> float:
        return self.bbox_um[3]


@dataclass
class Pin:
    name: str  # S, G, D, B
    x: float   # µm, relative to unit-cell origin
    y: float


@dataclass
class PlacedInstance:
    name: str          # physical instance name, e.g. "M1a"
    cell_name: str     # unit cell name
    logical_device: str  # e.g. "M1"
    x: float           # µm
    y: float
    orient: db.Trans   # R0 or mirrored variants
    terminals: Dict[str, str] = field(default_factory=dict)  # pin -> net


class UnitCellLibrary:
    """Wraps the GDS produced by export_pcells.py."""

    def __init__(self, gds_path: Path, manifest: Optional[dict] = None):
        self.gds_path = Path(gds_path)
        self.layout = db.Layout()
        self.layout.read(str(self.gds_path))
        if manifest is None:
            manifest_path = self.gds_path.with_suffix(".manifest.json")
            manifest = json.loads(manifest_path.read_text())
        self.manifest = manifest
        self._cells: Dict[str, UnitCell] = {}
        self._pins: Dict[str, Dict[str, Pin]] = {}
        for name, info in manifest.items():
            self._cells[name] = UnitCell(
                cell_name=name,
                model=info["model"],
                w=info["w"],
                l=info["l"],
                bbox_um=tuple(info["bbox_um"]),
            )
            self._pins[name] = self._extract_pins(name)

    def _extract_pins(self, cell_name: str) -> Dict[str, Pin]:
        cell = self.layout.cell(cell_name)
        pins: Dict[str, Pin] = {}
        # TEXT.pin layer = 63/1
        text_layer = self.layout.layer(63, 1)
        if text_layer:
            for shape in cell.shapes(text_layer).each():
                if shape.is_text():
                    t = shape.dtext
                    pins[t.string] = Pin(t.string, t.x, t.y)
        return pins

    def cell(self, name: str) -> UnitCell:
        return self._cells[name]

    def pins(self, name: str) -> Dict[str, Pin]:
        return self._pins[name]

    def unit_cell_for(self, model: str, w: float, l: float) -> str:
        """Find manifest cell matching (model, w, l)."""
        for name, uc in self._cells.items():
            if uc.model == model and abs(uc.w - w) < 1e-9 and abs(uc.l - l) < 1e-9:
                return name
        raise KeyError(f"no unit cell for {model} w={w} l={l}")


@dataclass
class MatchedPair:
    name: str          # pair name, e.g. "M9_M10"
    dev_a: str         # logical device A, e.g. "M9"
    dev_b: str         # logical device B, e.g. "M10"
    unit_w: float      # width of one unit cell (half of original W)
    model: str
    l: float
    is_pmos: bool
    with_dummies: bool = False


def resolve_devices(subckt: Subckt) -> Dict[str, Dict[str, float]]:
    """Resolve W/L for every device against subckt parameters.

    Parser returns SI metres; layout works in µm, so convert W/L here.
    """
    resolved: Dict[str, Dict[str, float]] = {}
    for d in subckt.devices:
        w = resolve_param_value(d.params.get("w"), subckt.parameters) * 1e6
        l = resolve_param_value(d.params.get("l"), subckt.parameters) * 1e6
        resolved[d.name] = {"model": d.model, "w": w, "l": l, "terminals": d.terminals}
    return resolved


def build_matched_pairs(subckt: Subckt, resolved: Dict[str, Dict[str, float]],
                        pair_defs: List[Tuple[str, str]],
                        dummy_pairs: Optional[List[str]] = None) -> List[MatchedPair]:
    """Build MatchedPair objects from user-supplied pairs."""
    dummy_pairs = dummy_pairs or []
    pairs: List[MatchedPair] = []
    for a, b in pair_defs:
        ra = resolved[a]
        rb = resolved[b]
        assert ra["model"] == rb["model"], f"{a}/{b} have different models"
        assert abs(ra["l"] - rb["l"]) < 1e-12
        assert abs(ra["w"] - rb["w"]) < 1e-12
        pairs.append(MatchedPair(
            name=f"{a}_{b}", dev_a=a, dev_b=b,
            unit_w=ra["w"] / 2.0,
            model=ra["model"], l=ra["l"],
            is_pmos="pmos" in ra["model"].lower(),
            with_dummies=(f"{a}_{b}" in dummy_pairs or a in dummy_pairs or b in dummy_pairs),
        ))
    return pairs


def build_placement(
    subckt: Subckt,
    pdk: PDK,
    lib: UnitCellLibrary,
    pair_defs: List[Tuple[str, str]],
    dummy_pairs: Optional[List[str]] = None,
    pmos_row_y: float = 0.0,
    nmos_row_y: float = None,
    x_start: float = 0.0,
    pitch_x: float = None,
    pitch_y: float = None,
    tap_spacing: float = 0.5,
) -> Tuple[List[PlacedInstance], Dict[str, str]]:
    """Return placed instances and a map physical-instance-name -> logical device."""
    resolved = resolve_devices(subckt)
    pairs = build_matched_pairs(subckt, resolved, pair_defs, dummy_pairs)

    # Determine cell names for unit cells and taps
    pmos_pairs = [p for p in pairs if p.is_pmos]
    nmos_pairs = [p for p in pairs if not p.is_pmos]

    def unit_cell_name(pair: MatchedPair) -> str:
        return lib.unit_cell_for(pair.model, pair.unit_w, pair.l)

    def dummy_cell_name(pair: MatchedPair) -> str:
        # Use a unit cell of same width as the pair's unit cell.
        return lib.unit_cell_for(pair.model, pair.unit_w, pair.l)

    pmos_tap = lib.unit_cell_for("ntap1", 0.0, 0.0) if "ntap1" in [c.model for c in lib._cells.values()] else None
    nmos_tap = lib.unit_cell_for("ptap1", 0.0, 0.0) if "ptap1" in [c.model for c in lib._cells.values()] else None

    if pitch_x is None:
        # Compute a uniform horizontal pitch from the widest unit cell.
        all_cells = [unit_cell_name(p) for p in pairs]
        if pmos_tap:
            all_cells.append(pmos_tap)
        if nmos_tap:
            all_cells.append(nmos_tap)
        max_w = max(lib.cell(c).width for c in all_cells)
        pitch_x = max_w + 0.36  # leave space for well/contact rules

    if pitch_y is None:
        max_h = max(lib.cell(c).height for c in all_cells)
        pitch_y = max_h + 0.5

    if nmos_row_y is None:
        # Place NMOS row below PMOS row with enough separation.
        max_pmos_h = max((lib.cell(unit_cell_name(p)).height for p in pmos_pairs), default=0)
        nmos_row_y = -(max_pmos_h + 1.5)

    instances: List[PlacedInstance] = []
    logical_map: Dict[str, str] = {}

    def add_cc_pair(pair: MatchedPair, row_y: float, x0: float, include_dummies: bool) -> float:
        """Place ABBA pattern starting at x0. Returns next x position."""
        uc_name = unit_cell_name(pair)
        dummy_name = dummy_cell_name(pair)
        pattern: List[Tuple[str, str]] = []
        if include_dummies:
            # dummy_left, A, B, B, A, dummy_right
            pattern = [
                (f"{pair.dev_a}_dummyL", dummy_name, "__dummy__"),
                (f"{pair.dev_a}A", uc_name, pair.dev_a),
                (f"{pair.dev_b}A", uc_name, pair.dev_b),
                (f"{pair.dev_b}B", uc_name, pair.dev_b),
                (f"{pair.dev_a}B", uc_name, pair.dev_a),
                (f"{pair.dev_b}_dummyR", dummy_name, "__dummy__"),
            ]
        else:
            pattern = [
                (f"{pair.dev_a}A", uc_name, pair.dev_a),
                (f"{pair.dev_b}A", uc_name, pair.dev_b),
                (f"{pair.dev_b}B", uc_name, pair.dev_b),
                (f"{pair.dev_a}B", uc_name, pair.dev_a),
            ]
        x = x0
        for phys_name, cell_name, logical in pattern:
            pi = PlacedInstance(
                name=phys_name,
                cell_name=cell_name,
                logical_device=logical,
                x=x,
                y=row_y,
                orient=db.Trans.R0,
                terminals={},
            )
            instances.append(pi)
            logical_map[phys_name] = logical
            x += pitch_x
        return x

    def add_tap(tap_name: str, x: float, y: float) -> None:
        cell_name = pmos_tap if y > nmos_row_y + 0.5 else nmos_tap
        if not cell_name:
            return
        instances.append(PlacedInstance(
            name=tap_name,
            cell_name=cell_name,
            logical_device="__tap__",
            x=x,
            y=y,
            orient=db.Trans.R0,
            terminals={},
        ))
        logical_map[tap_name] = "__tap__"

    # Place PMOS row
    x = x_start
    add_tap("ntap_left", x, pmos_row_y)
    x += pitch_x
    for pair in pmos_pairs:
        x = add_cc_pair(pair, pmos_row_y, x, include_dummies=pair.with_dummies)
        add_tap(f"ntap_after_{pair.name}", x, pmos_row_y)
        x += pitch_x

    pmos_row_end = x

    # Place NMOS row, aligned left edge
    x = x_start
    add_tap("ptap_left", x, nmos_row_y)
    x += pitch_x
    for pair in nmos_pairs:
        x = add_cc_pair(pair, nmos_row_y, x, include_dummies=pair.with_dummies)
        add_tap(f"ptap_after_{pair.name}", x, nmos_row_y)
        x += pitch_x

    nmos_row_end = x
    layout_width = max(pmos_row_end, nmos_row_end)

    # Assign terminal nets to each physical instance by copying the logical
    # device's SPICE terminal map.
    term_names = ["D", "G", "S", "B"]
    dev_by_name = {d.name: d for d in subckt.devices}
    for pi in instances:
        if pi.logical_device.startswith("M"):
            dev = dev_by_name[pi.logical_device]
            for tname, net in zip(term_names, dev.terminals):
                pi.terminals[tname] = net
        elif pi.logical_device == "__dummy__":
            # Dummy: S/D/B to body rail, G to body rail (off).
            body = "vdd" if pi.cell_name in [unit_cell_name(p) for p in pmos_pairs] else "vss"
            pi.terminals = {"S": body, "G": body, "D": body, "B": body}
        elif pi.logical_device == "__tap__":
            # Taps connect to supply.
            body = "vdd" if pi.y > nmos_row_y + 0.5 else "vss"
            pi.terminals = {"S": body, "D": body, "B": body, "G": body}

    return instances, logical_map, layout_width


def create_placed_layout(
    pdk: PDK,
    lib: UnitCellLibrary,
    instances: List[PlacedInstance],
    top_cell_name: str = "dtcmp_placed",
) -> db.Layout:
    """Build a new layout containing the placed unit-cell instances."""
    layout = db.Layout()
    layout.dbu = int(round(pdk.dbu))

    # Copy cells from library into new layout.
    lib_layout = lib.layout
    new_cells: Dict[int, int] = {}
    for uc_name in set(pi.cell_name for pi in instances):
        src_cell = lib_layout.cell(uc_name)
        dst_index = layout.add_cell(uc_name)
        new_cells[uc_name] = dst_index
        # Copy shapes from source cell into destination.
        dst_cell = layout.cell(dst_index)
        for li in lib_layout.layer_infos():
            src_layer = lib_layout.layer(li)
            dst_layer = layout.layer(li)
            dst_cell.shapes(dst_layer).insert(src_cell.shapes(src_layer))

    top = layout.create_cell(top_cell_name)
    dbu = layout.dbu

    for pi in instances:
        dst_index = new_cells[pi.cell_name]
        trans = db.Trans(pi.orient)
        trans.disp = db.DVector(pi.x, pi.y) * dbu
        top.insert(db.CellInstArray(dst_index, trans))

    return layout


def build_netlist_for_router(
    subckt: Subckt,
    instances: List[PlacedInstance],
    lib: UnitCellLibrary,
) -> Dict[str, Dict[str, List[Tuple[float, float, str]]]]:
    """Build a per-net map: net -> [(x, y, pin_name), ...].

    Coordinates are in µm, absolute, in the top-level placement.
    """
    net_pins: Dict[str, List[Tuple[float, float, str]]] = {}
    for pi in instances:
        pins = lib.pins(pi.cell_name)
        for term, net in pi.terminals.items():
            if term not in pins:
                continue
            pin = pins[term]
            x = pi.x + pin.x
            y = pi.y + pin.y
            net_pins.setdefault(net, []).append((x, y, term))
    return net_pins


def build_placement_json(
    subckt: Subckt,
    pdk: PDK,
    instances: List[PlacedInstance],
    unit_cells_gds: Path,
    out_gds: Path,
) -> dict:
    """Build a placement descriptor JSON for the router."""
    return {
        "pdk": pdk.name,
        "unit_cells_gds": str(unit_cells_gds),
        "subckt": subckt.name,
        "ports": subckt.ports,
        "placed_gds": str(out_gds),
        "instances": [
            {
                "name": pi.name,
                "cell_name": pi.cell_name,
                "logical_device": pi.logical_device,
                "x_um": pi.x,
                "y_um": pi.y,
                "orient": str(pi.orient),
                "terminals": pi.terminals,
            }
            for pi in instances
        ],
    }


if __name__ == "__main__":
    # Quick test
    from parse import parse_vacask
    pdk = __import__("pdk", fromlist=["get_pdk"]).get_pdk("ihp-sg13g2")
    subckt = parse_vacask("/home/niels/projects/tt_ms_project/src/analog/vacask/netlist/dtcmp_ihp.sim")
    lib = UnitCellLibrary(Path("/tmp/opencode/gds_out/unit_cells.gds"))
    pairs = [("M1", "M2"), ("M3", "M4"), ("M5", "M6"), ("M7", "M8"), ("M9", "M10")]
    instances, logical_map, width = build_placement(
        subckt, pdk, lib, pairs, dummy_pairs=["M9_M10"]
    )
    for pi in instances:
        print(f"{pi.name:12s} {pi.cell_name:12s} {pi.logical_device:10s} ({pi.x:.2f}, {pi.y:.2f}) {pi.terminals}")
    layout = create_placed_layout(pdk, lib, instances)
    out_gds = Path("/tmp/opencode/gds_out/dtcmp_placed.gds")
    out_gds.parent.mkdir(parents=True, exist_ok=True)
    layout.write(str(out_gds))
    print(f"wrote {out_gds}")
    placement_json = build_placement_json(subckt, pdk, instances, lib.gds_path, out_gds)
    json_path = out_gds.with_suffix(".placement.json")
    json_path.write_text(json.dumps(placement_json, indent=2))
    print(f"wrote {json_path}")
