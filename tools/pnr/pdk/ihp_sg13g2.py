#!/usr/bin/env python3
"""IHP SG13G2 PDK adapter.

Rules extracted from IHP-Open-PDK:
  - sg13g2_tech.json (techParams)
  - sg13g2_pycell_lib/sg13_tech_info.py (layers/vias)
"""
from pathlib import Path
from typing import Optional
from .base import PDK, Layer, Metal, Via, PCellInfo


def _root() -> Path:
    # Prefer the project-wide PDK install; override via IHP_PDK env var.
    env = __import__("os").environ.get("IHP_PDK")
    if env:
        return Path(env)
    return Path.home() / "projects" / "digital" / "pdk" / "IHP-Open-PDK" / "ihp-sg13g2"


def ihp_sg13g2() -> PDK:
    root = _root()
    klayout_root = root / "libs.tech" / "klayout"

    # Layers -------------------------------------------------------------
    layers = {
        "Activ":       Layer("Activ", 1, 0),
        "GatPoly":     Layer("GatPoly", 5, 0),
        "GatPoly_pin": Layer("GatPoly.pin", 5, 2),
        "Cont":        Layer("Cont", 6, 0),
        "Metal1":      Layer("Metal1", 8, 0),
        "Metal1_pin":  Layer("Metal1.pin", 8, 2),
        "Via1":        Layer("Via1", 19, 0),
        "Metal2":      Layer("Metal2", 10, 0),
        "Metal2_pin":  Layer("Metal2.pin", 10, 2),
        "Via2":        Layer("Via2", 29, 0),
        "Metal3":      Layer("Metal3", 30, 0),
        "Metal3_pin":  Layer("Metal3.pin", 30, 2),
        "NWell":       Layer("NWell", 31, 0),
        "pSD":         Layer("pSD", 14, 0),
        "Substrate":   Layer("Substrate", 40, 0),
        "TEXT":        Layer("TEXT", 63, 0),
        "TEXT_pin":    Layer("TEXT.pin", 63, 1),
        "HeatTrans":   Layer("HeatTrans", 51, 0),
    }

    # Metals (min width / min space in µm) ------------------------------
    metals = [
        Metal("Metal1", layers["Metal1"], 0.16, 0.18, "pref_h"),
        Metal("Metal2", layers["Metal2"], 0.20, 0.21, "pref_v"),
        Metal("Metal3", layers["Metal3"], 0.20, 0.21, "pref_h"),
        # Top metals omitted for small-cell routing
    ]

    # Vias ---------------------------------------------------------------
    # contact from Activ to Metal1
    cont_activ = Via(
        "Cont_Activ_M1",
        layers["Activ"], layers["Cont"], layers["Metal1"],
        size=0.16, spacing=0.18,
        enc_bottom=0.07, enc_top=0.0,
        wbmin=0.16, wtmin=0.16,
    )
    # contact from GatPoly to Metal1
    cont_poly = Via(
        "Cont_GatPoly_M1",
        layers["GatPoly"], layers["Cont"], layers["Metal1"],
        size=0.16, spacing=0.18,
        enc_bottom=0.07, enc_top=0.0,
        wbmin=0.16, wtmin=0.16,
    )
    via1 = Via(
        "Via1_M1_M2",
        layers["Metal1"], layers["Via1"], layers["Metal2"],
        size=0.19, spacing=0.22,
        enc_bottom=0.05, enc_top=0.05,
        wbmin=0.16, wtmin=0.20,
    )
    via2 = Via(
        "Via2_M2_M3",
        layers["Metal2"], layers["Via2"], layers["Metal3"],
        size=0.19, spacing=0.22,
        enc_bottom=0.05, enc_top=0.05,
        wbmin=0.20, wtmin=0.20,
    )

    vias = {
        "cont_activ": cont_activ,
        "cont_poly": cont_poly,
        "via1": via1,
        "via2": via2,
    }

    # Models --------------------------------------------------------------
    models = {
        "nmos_lv": (["sg13_lv_nmos"], PCellInfo("SG13_dev", "nmos", {}, {"ng": 1, "m": 1})),
        "pmos_lv": (["sg13_lv_pmos"], PCellInfo("SG13_dev", "pmos", {}, {"ng": 1, "m": 1})),
        "nmos_hv": (["sg13_hv_nmos"], PCellInfo("SG13_dev", "nmosHV", {}, {"ng": 1, "m": 1})),
        "pmos_hv": (["sg13_hv_pmos"], PCellInfo("SG13_dev", "pmosHV", {}, {"ng": 1, "m": 1})),
        "ntap":    (["ntap1"],        PCellInfo("SG13_dev", "ntap1", {}, {})),
        "ptap":    (["ptap1"],        PCellInfo("SG13_dev", "ptap1", {}, {})),
    }

    # Pin label layers inside the PCells ---------------------------------
    pin_layers = {
        "D": "Metal1_pin",
        "S": "Metal1_pin",
        "G": "GatPoly_pin",
        "B": "Substrate",
    }

    return PDK(
        name="ihp-sg13g2",
        root=root,
        dbu=1000.0,
        grid=0.005,
        lyt_path=klayout_root / "tech" / "sg13g2.lyt",
        lyp_path=klayout_root / "tech" / "sg13g2.lyp",
        drc_deck=klayout_root / "tech" / "drc" / "ihp-sg13g2.drc",
        lvs_deck=klayout_root / "tech" / "lvs" / "sg13g2.lvs",
        layers=layers,
        metals=metals,
        vias=vias,
        models=models,
        pin_layers=pin_layers,
    )


def locate_lydrc(root: Path) -> Optional[Path]:
    """Find the DRC deck file; the PDK may name it differently."""
    drc_dir = root / "libs.tech" / "klayout" / "drc"
    for pat in ("*drc*.lydrc", "*DRC*.lydrc", "*.drc"):
        hits = list(drc_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def locate_lylvs(root: Path) -> Optional[Path]:
    lvs_dir = root / "libs.tech" / "klayout" / "lvs"
    for pat in ("*lvs*.lylvs", "*LVS*.lylvs", "*.lvs"):
        hits = list(lvs_dir.glob(pat))
        if hits:
            return hits[0]
    return None
