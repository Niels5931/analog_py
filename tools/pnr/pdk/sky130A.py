#!/usr/bin/env python3
"""sky130A PDK adapter — stub for Phase 2.

When Phase 2 starts, fill this with sky130A rules and gdsfactory PCell hook.
"""
from .base import PDK


def sky130A() -> PDK:
    raise NotImplementedError(
        "sky130A PDK adapter is not implemented in Phase 1. "
        "Install gdsfactory and complete the adapter in Phase 2."
    )
