#!/usr/bin/env python3
"""Export PDK PCell unit cells to a static GDS.

Run inside the klayout bundled interpreter so that PDK-specific PCell plugins
(pycell4klayout for IHP, gdsfactory for sky130) are available:

    klayout -z -r export_pcells.py -rd pdk=ihp-sg13g2 \
        -rd specs_json=/path/to/unit_cells.json \
        -rd out_gds=/path/to/unit_cells.gds

The specs JSON is a list of objects:
    [{"model": "sg13_lv_nmos", "w": 5.0, "l": 0.5, "cell_name": "nmos_w5_l0p5"}, ...]
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

# Make this module importable from project tree when run under klayout -r.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


def _setup_ihp_env():
    """Put IHP pycell4klayout and PDK python on sys.path."""
    root = Path(os.environ.get("IHP_PDK", Path.home() / "projects" / "digital" / "pdk" / "IHP-Open-PDK" / "ihp-sg13g2"))
    klayout_root = root / "libs.tech" / "klayout" / "python"
    pycell_root = klayout_root / "pycell4klayout-api" / "source" / "python"
    for p in (str(pycell_root), str(klayout_root)):
        if p not in sys.path:
            sys.path.insert(0, p)


def main():
    # KLayout passes -rd name=value pairs as global python variables.
    pdk_name = globals().get("pdk", os.environ.get("PNR_PDK", "ihp-sg13g2"))
    specs_json = globals().get("specs_json")
    out_gds = globals().get("out_gds")

    if not specs_json or not out_gds:
        print("Usage: klayout -z -r export_pcells.py ", file=sys.stderr)
        print("  -rd pdk=<pdk-name> -rd specs_json=<json> -rd out_gds=<gds>", file=sys.stderr)
        sys.exit(1)

    specs = json.loads(Path(specs_json).read_text())

    if pdk_name.lower() == "ihp-sg13g2":
        _setup_ihp_env()
        import sg13g2_pycell_lib  # noqa: F401  registers SG13_dev library
        lib_name = "SG13_dev"
    else:
        raise NotImplementedError(f"PCell export not implemented for PDK {pdk_name}")

    import pya

    lib = pya.Library.library_by_name(lib_name)
    if not lib:
        raise RuntimeError(f"PCell library '{lib_name}' not found. Available: {list(pya.Library.library_names())}")

    layout = pya.Layout()
    layout.dbu = 0.001

    # Optional: load the technology to get correct layer properties.
    from pdk import get_pdk
    pdk = get_pdk(pdk_name)
    if pdk.lyt_path.exists():
        layout.technology_name = pya.Technology.technology_names_from_path(str(pdk.lyt_path))[0] \
            if hasattr(pya.Technology, 'technology_names_from_path') else ""
        if not layout.technology_name:
            # Fallback: just load layers via lyp if present.
            pass

    # Mapping of cell_name -> pcell variant index, returned to caller.
    written: dict = {}

    for spec in specs:
        cell_name = spec["cell_name"]
        model = spec["model"]
        w = float(spec["w"])
        l = float(spec["l"])
        abstract_type = spec.get("abstract_type", "")

        cell = layout.create_cell(cell_name)

        pcell_cell_name, params = _pcell_params(pdk_name, model, w, l, abstract_type)
        pcell_decl = lib.layout().pcell_declaration(pcell_cell_name)
        if not pcell_decl:
            raise RuntimeError(f"PCell '{pcell_cell_name}' not found in library '{lib_name}'")

        pcell_var = layout.add_pcell_variant(lib, pcell_decl.id(), params)
        bbox = layout.cell(pcell_var).bbox()
        # Normalise origin to lower-left.
        trans = pya.Trans(pya.Trans.R0, -bbox.left, -bbox.bottom)
        cell.insert(pya.CellInstArray(pcell_var, trans))
        # Flatten so each unit cell is a stand-alone leaf cell (no hierarchy to traverse in place/route).
        cell.flatten(-1, True)
        # Add explicit pin labels on TEXT 63/1 so the placer/router can find S/G/D/B without PCell internals.
        _add_pin_labels(layout, cell, cell_name.startswith("pmos"))
        final_bbox = cell.bbox()
        written[cell_name] = {
            "model": model,
            "w": w,
            "l": l,
            "bbox_um": [final_bbox.left * 0.001, final_bbox.bottom * 0.001,
                        final_bbox.width() * 0.001, final_bbox.height() * 0.001],
        }
        print(f"Exported {cell_name}: {pcell_cell_name} {params} bbox {bbox.to_s()}")

    Path(out_gds).parent.mkdir(parents=True, exist_ok=True)
    layout.write(out_gds)
    print(f"Wrote {out_gds}")

    # Write a manifest next to the GDS for the place script.
    manifest = Path(out_gds).with_suffix(".manifest.json")
    manifest.write_text(json.dumps(written, indent=2))
    print(f"Wrote manifest {manifest}")


def _add_pin_labels(layout, cell, is_pmos: bool):
    """Add text labels S/G/D/B on TEXT 63/1 based on the IHP PCell geometry.

    Assumes single-finger unit cell with source on the left, drain on the right,
    gate in the middle, and (for PMOS) bulk on the Substrate layer near the drain.
    """
    import pya
    # Use a dedicated TEXT datatype for pin labels.
    pin_label_layer = layout.layer(63, 1, "TEXT.pin")

    def pin_centers(*layer_specs):
        centers = []
        for layer_num, datatype in layer_specs:
            for s in cell.shapes(layout.layer(layer_num, datatype)).each():
                if not s.is_text():
                    centers.append(s.bbox().center())
        return centers

    # IHP nmos uses .pin layers; pmos uses .drawing layers for pins.
    metal1_pin_centers = pin_centers((8, 0), (8, 2))
    gate_pin_centers = pin_centers((5, 0), (5, 2))
    if not metal1_pin_centers or not gate_pin_centers:
        print(f"  Warning: could not find pin shapes for {cell.name}")
        return

    # Source = leftmost, drain = rightmost Metal1 pin centre.
    metal1_pin_centers.sort(key=lambda p: p.x)
    s_pt = metal1_pin_centers[0]
    d_pt = metal1_pin_centers[-1]
    # Gate = centre of GatPoly pin.
    gate_pin_centers.sort(key=lambda p: p.x)
    g_pt = gate_pin_centers[0]
    for label, pt in (("S", s_pt), ("D", d_pt), ("G", g_pt)):
        text = pya.Text(label, pya.Trans(pya.Trans.R0, int(pt.x), int(pt.y)))
        cell.shapes(pin_label_layer).insert(text)

    if is_pmos:
        # IHP maps Substrate.drawing to GDS layer 40/0 (not 13/0).
        substrate_centers = pin_centers((40, 0))
        if substrate_centers:
            # Bulk pin is usually the rightmost substrate rectangle.
            substrate_centers.sort(key=lambda p: p.x)
            b_pt = substrate_centers[-1]
            text = pya.Text("B", pya.Trans(pya.Trans.R0, int(b_pt.x), int(b_pt.y)))
            cell.shapes(pin_label_layer).insert(text)


def _pcell_params(pdk_name: str, model: str, w: float, l: float, abstract_type: str) -> tuple:
    """Return (pcell_cell_name, params) for a given SPICE model and W/L."""
    if pdk_name.lower() == "ihp-sg13g2":
        if "pmos" in model.lower():
            cell_name = "pmos"
        elif "nmos" in model.lower():
            cell_name = "nmos"
        elif model.lower().startswith("ntap"):
            return "ntap1", {}
        elif model.lower().startswith("ptap"):
            return "ptap1", {}
        else:
            raise ValueError(f"unknown IHP model {model}")
        params = {
            "w": f"{w:.6g}u",
            "l": f"{l:.6g}u",
            "ng": 1,
            "m": 1,
        }
        return cell_name, params
    raise NotImplementedError(pdk_name)


if __name__ == "__main__":
    main()
