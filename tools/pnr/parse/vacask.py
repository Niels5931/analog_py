#!/usr/bin/env python3
"""Vacask SPICE-like netlist parser and SPICE emitter.

Vacask syntax is close to SPICE except:
  - `subckt` instead of `.subckt`
  - `parameters` instead of `.param`
  - `ends` instead of `.ends`
  - instance pins are wrapped in parentheses: `M1 (D G S B) model w=...`

The parser converts this to an internal Device list and can emit standard SPICE
for klayout's db.NetlistSpiceReader / LVS reference.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any
import re


@dataclass
class Device:
    name: str
    model: str
    terminals: List[str]  # D, G, S, B order for MOS
    params: Dict[str, Any]


@dataclass
class Subckt:
    name: str
    ports: List[str]
    parameters: Dict[str, Any]
    devices: List[Device] = field(default_factory=list)


def _split(line: str) -> List[str]:
    """Tokenise a line by whitespace, stripping commas."""
    return [t.strip().rstrip(",") for t in line.split() if t.strip()]


def parse_vacask(path: Path | str) -> Subckt:
    path = Path(path)
    text = path.read_text()
    # Strip comments and continuation lines are not used in vacask files
    lines = []
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        lines.append(line)

    subckt: Subckt | None = None
    in_subckt = False

    for line in lines:
        if line.lower().startswith("subckt"):
            # subckt name (port1 port2 ...)
            m = re.match(r"subckt\s+(\w+)\s*\((.*?)\)", line, re.I)
            if not m:
                raise ValueError(f"Cannot parse subckt header: {line}")
            name = m.group(1)
            ports = [p.strip() for p in m.group(2).split() if p.strip()]
            subckt = Subckt(name=name, ports=ports, parameters={})
            in_subckt = True
            continue

        if line.lower().startswith("ends"):
            in_subckt = False
            continue

        if line.lower().startswith("parameters"):
            # parameters name=value ...
            rest = line[len("parameters"):].strip()
            for tok in _split(rest):
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    subckt.parameters[k.strip()] = _parse_value(v.strip())
            continue

        if line.startswith("M") or line.startswith("m"):
            # M1 (D G S B) model w=... l=...
            m = re.match(r"(M\w*)\s*\((.*?)\)\s+(\S+)\s+(.*)", line, re.I)
            if not m:
                raise ValueError(f"Cannot parse MOS line: {line}")
            inst_name = m.group(1)
            terminals = [t.strip() for t in m.group(2).split() if t.strip()]
            model = m.group(3)
            param_tokens = _split(m.group(4))
            params: Dict[str, Any] = {}
            for tok in param_tokens:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    params[k.strip()] = _parse_value(v.strip())
            subckt.devices.append(Device(
                name=inst_name, model=model, terminals=terminals, params=params
            ))
            continue

        # Ignore other lines (e.g. comments already stripped)

    if subckt is None:
        raise ValueError("No subckt found in netlist")
    return subckt


def _parse_value(v: str) -> Any:
    """Parse a SPICE numeric value (e.g. '10u', '0.5u') or leave as string."""
    v = v.strip()
    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([a-zA-Zµ]+)?", v)
    if not m:
        return v
    num = float(m.group(1))
    suffix = m.group(2)
    if not suffix:
        return num
    mult = {
        "t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3,
        "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9,
        "p": 1e-12, "f": 1e-15,
    }.get(suffix.lower())
    return num * mult if mult else v


def to_spice(subckt: Subckt, inline_params: bool = True) -> str:
    """Emit standard SPICE (.subckt, .param, .ends) suitable for klayout / LVS."""
    lines: List[str] = []
    # Parameters
    for k, v in subckt.parameters.items():
        lines.append(f".param {k}={_fmt_spice_value(v)}")
    # Subckt header
    ports = " ".join(subckt.ports)
    lines.append(f".subckt {subckt.name} {ports}")
    # Devices
    for d in subckt.devices:
        terms = " ".join(d.terminals)
        params = " ".join(f"{k}={_fmt_spice_value(v)}" for k, v in d.params.items())
        lines.append(f"M{d.name[1:]} {terms} {d.model} {params}")
    lines.append(f".ends {subckt.name}")
    lines.append("")
    return "\n".join(lines)


def _fmt_spice_value(v: Any) -> str:
    if isinstance(v, float):
        # Use engineering suffix-friendly notation; keep simple decimals.
        s = f"{v:.6g}"
        if "e" in s.lower():
            return s
        return s
    return str(v)


def resolve_param_value(value: Any, parameters: Dict[str, Any]) -> float:
    """If value is a parameter name, resolve it against the subckt parameters."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value in parameters:
        return float(parameters[value])
    # Try direct numeric parse
    try:
        return float(value)
    except (ValueError, TypeError):
        raise ValueError(f"Cannot resolve parameter value {value!r}")
