#!/usr/bin/env python3
"""PDK registry for analog PnR."""
from .base import PDK
from .ihp_sg13g2 import ihp_sg13g2
from .sky130A import sky130A


_PD_REGISTRY = {
    "ihp-sg13g2": ihp_sg13g2,
    "sky130a": sky130A,
    "sky130": sky130A,
}


def get_pdk(name: str) -> PDK:
    name = name.lower()
    if name not in _PD_REGISTRY:
        raise KeyError(f"Unknown PDK '{name}'. Available: {list(_PD_REGISTRY)}")
    return _PD_REGISTRY[name]()


def list_pdks():
    return list(_PD_REGISTRY.keys())
