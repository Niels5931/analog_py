#!/usr/bin/env python3
"""Generic PDK adapter interface for analog PnR.

All PDK-specific data (layer numbers, design rules, model mapping, PCell hook)
is supplied by a concrete subclass.  The place+route core only consumes the generic
Layer / Metal / Via / PCellInfo abstractions defined here.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Any, Callable, Optional


@dataclass(frozen=True)
class Layer:
    """GDS layer + datatype pair."""
    name: str
    layer: int
    datatype: int = 0

    def __iter__(self):
        return iter((self.layer, self.datatype))

    def layer_info(self) -> "klayout.db.LayerInfo":  # noqa: F821
        import klayout.db as db
        return db.LayerInfo(self.layer, self.datatype, self.name)


@dataclass
class Metal:
    """One metal routing layer."""
    name: str
    layer: Layer
    min_width: float          # µm
    min_space: float          # µm
    direction: str = "pref_h"  # or "pref_v" / "none"


@dataclass
class Via:
    """A via between two metal layers."""
    name: str
    layer_bottom: Layer
    layer_cut: Layer
    layer_top: Layer
    size: float               # µm  (single via cut)
    spacing: float            # µm
    enc_bottom: float         # µm  metal over cut on bottom
    enc_top: float            # µm  metal over cut on top
    wbmin: float = 0.0        # min metal width below
    wtmin: float = 0.0        # min metal width above


@dataclass
class PCellInfo:
    """How to identify a PCell for a given abstract device type."""
    lib_name: str
    cell_name: str
    param_map: Dict[str, str] = field(default_factory=dict)
    # Any extra fixed params for the unit cell (e.g. ng=1)
    fixed_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PDK:
    """PDK rule container."""
    name: str
    root: Path
    dbu: float                # database units per µm
    grid: float               # µm, manufacturing grid
    lyt_path: Path
    lyp_path: Optional[Path]
    drc_deck: Path
    lvs_deck: Path
    layers: Dict[str, Layer]
    metals: List[Metal]
    vias: Dict[str, Via]
    # Map abstract device type -> (model regex or list, pcell_info)
    # abstract types: 'nmos_lv', 'pmos_lv', 'nmos_hv', 'pmos_hv', 'ntap', 'ptap'
    models: Dict[str, Tuple[List[str], PCellInfo]]
    # Pin layer names: D/G/S/B labels live on these layers in the exported PCells.
    pin_layers: Dict[str, str] = field(default_factory=lambda: {
        "D": "metal1_pin",
        "G": "gatpoly_pin",
        "S": "metal1_pin",
        "B": "metal1_pin",
    })

    def layer(self, name: str) -> Layer:
        return self.layers[name]

    def metal(self, name: str) -> Metal:
        return next(m for m in self.metals if m.name == name)

    def via(self, name: str) -> Via:
        return self.vias[name]

    def via_between(self, bottom: Layer, top: Layer) -> Via:
        """Return the via connecting two metal layers, bottom->top."""
        for v in self.vias.values():
            if v.layer_bottom == bottom and v.layer_top == top:
                return v
        raise KeyError(f"no via between {bottom.name} and {top.name}")

    def device_info(self, model_name: str) -> Tuple[str, PCellInfo]:
        """Map a SPICE model name to abstract device type and PCellInfo."""
        for abs_type, (model_patterns, info) in self.models.items():
            for pat in model_patterns:
                if pat in model_name or model_name in pat:
                    return abs_type, info
        raise KeyError(f"unknown model {model_name}")

    def pcell_provider(self, model_name: str, w: float, l: float) -> Tuple[str, Dict[str, Any]]:
        """Return (cell_name, params) to instantiate a single unit cell."""
        _, info = self.device_info(model_name)
        params = dict(info.fixed_params)
        # IHP pycells expect w/l as strings ("1.0u"), ng/m as int.
        # Normalise here: caller gives µm floats.
        params["w"] = f"{w:.6g}u"
        params["l"] = f"{l:.6g}u"
        params.setdefault("ng", 1)
        params.setdefault("m", 1)
        return info.cell_name, params

    def __str__(self) -> str:
        return f"PDK({self.name})"
