#!/usr/bin/env python3
"""
Generate gm/ID lookup tables for sky130A/gf180mcuA devices.

Uses raw ngspice batch mode (ngspice -b) with DC VGS sweeps at fixed VDS.
Extracts ID, computes gm and gm/id in Python via np.gradient.

Output: pickle dicts (schema v2) {VERSION, L, VGS, VDS, VSB, ID, GM, GM_ID,
W, TEMP} plus small-signal columns GDS, CGS, CGD, CGB ([L, VGS, VSB] arrays)
when the PDK exposes device parameters - from which gm/gds (intrinsic gain)
and fT = gm/(2*pi*Cgg) are derived. Written as {pdk}_{device}_lookup.pkl next
to this script. Read them with lookup_query.py (load_lookup/query API + CLI)
or explore_lookup.ipynb.

Usage:
    python generate_lookup.py [--device nfet3|pfet3|nfet3_lvt|pfet3_lvt|all] [--corner tt|all] [--temp 27|all] [--pdk sky130|gf180]
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np


# Supported MOS device variants per PDK: the suffix after nfet_/pfet_ in the
# native model name. The first entry of each list is the PDK's default device
# for that type (what bare nfet/nfet3/pfet/pfet3 resolve to). Note the default
# sweep voltages are tuned for the 01v8/03v3 core devices; high-voltage
# variants (g5v0d..., 20v0) should be swept with custom --vgs/--vds ranges.
DEVICE_VARIANTS = {
    "sky130": {
        "nfet": ["01v8", "01v8_lvt", "03v3_nvt", "05v0_nvt",
                 "g5v0d10v5", "g5v0d16v0", "20v0"],
        "pfet": ["01v8", "01v8_lvt", "01v8_hvt", "01v8_mvt",
                 "g5v0d10v5", "g5v0d16v0", "20v0"],
    },
    "gf180": {
        "nfet": ["03v3", "03v3_nvt"],
        "pfet": ["03v3", "03v3_nvt"],
    },
}

# Prefix prepended to bare device names to get the native model name
MODEL_PREFIX = {
    "sky130": "sky130_fd_pr__",
    "gf180": "",
}

# Standard temperature set used by --temp all (in C)
DEFAULT_TEMPS = (-40.0, 25.0, 60.0, 80.0)


def temp_label(temp_c):
    """Filename label for a simulation temperature: -40 -> 'm40', 25 -> '25'."""
    t = int(round(float(temp_c)))
    return f"m{abs(t)}" if t < 0 else str(t)

# Shorthand flavor suffixes: 'nfet_lvt' -> the PDK's low-Vt flavour of its
# default nfet voltage class (sky130: nfet_01v8_lvt).
_FLAVOR_SUFFIXES = ("lvt", "hvt", "nvt", "mvt", "zvt")


def _canonical_device_name(name):
    """Normalize a device name to its bare PDK form: strip the PDK model
    prefix (sky130_fd_pr__...) and the xschem 3-terminal symbol marker
    (nfet3_01v8_lvt -> nfet_01v8_lvt, nfet3 -> nfet)."""
    n = name.strip().lower()
    for prefix in sorted((p for p in MODEL_PREFIX.values() if p), key=len, reverse=True):
        if n.startswith(prefix):
            n = n[len(prefix):]
            break
    return re.sub(r"^(nfet|pfet)3(?=_|$)", r"\1", n)


def resolve_device(name, pdk_name):
    """Map a device name (shorthand, xschem symbol name, or PDK model name)
    to the native PDK device model.

    Accepted forms (sky130 examples, pfet equivalents also work):
        nfet, nfet3                   -> sky130_fd_pr__nfet_01v8
        nfet_lvt, nfet3_lvt           -> sky130_fd_pr__nfet_01v8_lvt
        nfet_01v8, nfet3_01v8_lvt     -> sky130_fd_pr__nfet_01v8(lvt)
        sky130_fd_pr__nfet_01v8_lvt   -> as-is

    Returns (device_model, device_type) with device_type in {"nfet", "pfet"}.
    Raises ValueError listing the supported devices for unknown names.
    """
    get_pdk_config(pdk_name)  # validate the PDK first
    n = _canonical_device_name(name)
    m = re.fullmatch(r"(nfet|pfet)(?:_(.+))?", n)
    if m is None:
        raise ValueError(
            f"Unknown device '{name}': expected an nfet/pfet device name "
            f"(e.g. nfet3, pfet_lvt, sky130_fd_pr__nfet_01v8_lvt)"
        )
    dtype, spec = m.groups()
    variants = DEVICE_VARIANTS[pdk_name][dtype]
    if spec is None:
        spec = variants[0]
    elif spec not in variants and spec in _FLAVOR_SUFFIXES:
        # Flavor shorthand: pick the default voltage class in that flavor,
        # falling back to any variant of that flavor.
        matches = [v for v in variants if v.endswith("_" + spec)]
        if matches:
            base = variants[0].split("_")[0]
            spec = next((v for v in matches if v.startswith(base + "_")), matches[0])
    if spec not in variants:
        raise ValueError(
            f"Unknown {pdk_name} {dtype} variant '{name}' (resolved '{dtype}_{spec}'). "
            f"Supported {dtype} variants: {', '.join(variants)}"
        )
    return f"{MODEL_PREFIX[pdk_name]}{dtype}_{spec}", dtype


# PDK Configuration
PDK_CONFIG = {
    "sky130": {
        "dir_name": "sky130A",
        "lib_file": "libs.tech/ngspice/sky130.lib.spice",
        "corner_map": {"tt": "tt", "ff": "ff", "ss": "ss", "sf": "sf", "fs": "fs"},
        "devices": {
            # Default devices (first entry of DEVICE_VARIANTS per type)
            "nfet3": "sky130_fd_pr__nfet_01v8",
            "pfet3": "sky130_fd_pr__pfet_01v8",
        },
        "voltage_ranges": {
            "nfet": {"vgs_start": 0.0, "vgs_stop": 1.8, "vgs_step": 0.05, "vds_nominal": 0.9},
            "pfet": {"vgs_start": 0.0, "vgs_stop": -1.8, "vgs_step": -0.05, "vds_nominal": -0.9},
        },
        "lib_corner_prefix": "",  # sky130 uses simple corner names like 'tt'
        "lib_corner_suffix": "",
        "lib_format": "corner_only",  # .lib 'path' tt
    },
    "gf180": {
        "dir_name": "gf180mcuA",
        "lib_file": "libs.tech/ngspice/sm141064.ngspice",
        "design_file": "libs.tech/ngspice/design.ngspice",
        "corner_map": {"tt": "typical", "ff": "fast", "ss": "slow"},
        "devices": {
            # Default devices (first entry of DEVICE_VARIANTS per type)
            "nfet3": "nfet_03v3",
            "pfet3": "pfet_03v3",
        },
        "voltage_ranges": {
            "nfet": {"vgs_start": 0.0, "vgs_stop": 3.3, "vgs_step": 0.05, "vds_nominal": 1.65},
            "pfet": {"vgs_start": 0.0, "vgs_stop": -3.3, "vgs_step": -0.05, "vds_nominal": -1.65},
        },
        "lib_format": "corner_only",  # .lib 'path' typical
        "include_design": True,  # Include design.ngspice before .lib
    },
}


def get_pdk_config(pdk_name):
    """Get PDK configuration, exit if not supported."""
    if pdk_name not in PDK_CONFIG:
        print(f"Error: Unsupported PDK '{pdk_name}'. Supported: {list(PDK_CONFIG.keys())}")
        sys.exit(1)
    return PDK_CONFIG[pdk_name]


class LookupGenerator:
    """
    Generate gm/ID lookup tables for PDK devices.
    
    Creates .mat files compatible with PyGMID Lookup class.
    """

    def __init__(
        self,
        pdk_name,
        pdk_path,
        ngspice_lib,
        ngspice_bin,
        device_map,
        l_values,
        w_fixed,
        vds_nominal_nfet,
        vds_nominal_pfet,
        vgs_start_nfet,
        vgs_stop_nfet,
        vgs_step_nfet,
        vgs_start_pfet,
        vgs_stop_pfet,
        vgs_step_pfet,
        vsb_values,
        temp_c,
        corner,
        output_dir,
        name_conditions=False,
        max_workers=None,
    ):
        self.pdk_name = pdk_name
        self.pdk_config = get_pdk_config(pdk_name)
        self.pdk_path = pdk_path
        self.ngspice_lib = ngspice_lib
        self.ngspice_bin = ngspice_bin
        self.device_map = device_map
        self.l_values = l_values
        self.w_fixed = w_fixed
        self.vds_nominal_nfet = vds_nominal_nfet
        self.vds_nominal_pfet = vds_nominal_pfet
        self.vgs_start_nfet = vgs_start_nfet
        self.vgs_stop_nfet = vgs_stop_nfet
        self.vgs_step_nfet = vgs_step_nfet
        self.vgs_start_pfet = vgs_start_pfet
        self.vgs_stop_pfet = vgs_stop_pfet
        self.vgs_step_pfet = vgs_step_pfet
        self.vsb_values = vsb_values
        self.temp_c = temp_c
        self.corner = corner
        self.output_dir = output_dir
        # When the run covers several corners/temperatures, table filenames
        # carry a _{corner}_{temp} suffix so the tables can coexist
        self.name_conditions = name_conditions
        # Parallel ngspice sweeps inside one table's L x VSB grid (the ngspice
        # processes do the real work; threads only wait on them)
        self.max_workers = max_workers if max_workers else (os.cpu_count() or 1)
        self.ss_params_failed = False  # set when a device falls back to numeric gm

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def eta_str(eta):
        """Format elapsed time as human-readable string."""
        if eta < 60:
            return f"{eta:.0f}s"
        if eta < 3600:
            return f"{eta/60:.1f}min"
        return f"{eta/3600:.1f}h"

    def _get_include_design(self):
        """Generate .include statement for design.ngspice if needed."""
        if self.pdk_config.get("include_design", False):
            design_file = os.path.join(self.pdk_path, self.pdk_config["design_file"])
            return f".include '{design_file}'\n"
        return ""

    def _get_lib_statement(self, device_type, corner):
        """Generate the .lib statement based on PDK format."""
        pdk_corner = self.pdk_config["corner_map"].get(corner, corner)
        return f".lib '{self.ngspice_lib}' {pdk_corner}"

    # ------------------------------------------------------------------
    # Netlist generation
    # ------------------------------------------------------------------

    def build_nfet_netlist(
        self,
        *,
        length_um,
        vsb,
        vds,
        vgs_start,
        vgs_stop,
        vgs_step,
    ):
        """Build ngspice netlist for nfet VGS sweep."""
        device = self.device_map.get("nfet3") or self.device_map.get("nfet") or "nfet"
        include_design = self._get_include_design()
        lib_stmt = self._get_lib_statement("nfet3", self.corner)

        # Small-signal device params of the MOS inside the PDK subckt. Works for
        # sky130 (inner device 'm' + model name); if ngspice rejects the path
        # run_vgs_sweep falls back to a plain print and numeric derivatives.
        mos = f"@m.xm1.m{device}"
        return f"""\
* {self.pdk_name} nfet VGS sweep  L={length_um}um  VSB={vsb}V  VDS={vds}V  T={self.temp_c}C
{include_design}{lib_stmt}
.options temp={self.temp_c}

Vds drain source {vds}
Vgs gate source {vgs_start}
Vsb source 0 {vsb}

XM1 drain gate source 0 {device} L={length_um} W={self.w_fixed}

.dc Vgs {vgs_start} {vgs_stop} {vgs_step}
.print dc i(Vds) {mos}[gm] {mos}[gds]
.print dc {mos}[cgs] {mos}[cgd] {mos}[cgb]
.end
"""

    def build_pfet_netlist(
        self,
        *,
        length_um,
        vsb,
        vsd,
        vgs_start,
        vgs_stop,
        vgs_step,
    ):
        """Build ngspice netlist for pfet VGS sweep."""
        device = self.device_map.get("pfet3") or self.device_map.get("pfet") or "pfet"
        include_design = self._get_include_design()
        lib_stmt = self._get_lib_statement("pfet3", self.corner)

        mos = f"@m.xm1.m{device}"
        # Vsg is wired source->gate, so its value is V(source) - V(gate). The
        # pfet turns on when the source-gate voltage is positive, so sweep the
        # magnitude 0..+|VGS|; the parsed axis is negated back to the stored
        # gate-source convention (0..-|VGS|) in _run_sweep_from_netlist.
        return f"""\
* {self.pdk_name} pfet VGS sweep  L={length_um}um  VSB={vsb}V  VSD={vsd}V  T={self.temp_c}C
{include_design}{lib_stmt}
.options temp={self.temp_c}

Vsd source drain {vsd}
Vsg source gate {abs(vgs_start)}
Vsb source 0 {vsb}

XM1 drain gate source 0 {device} L={length_um} W={self.w_fixed}

.dc Vsg {abs(vgs_start)} {abs(vgs_stop)} {abs(vgs_step)}
.print dc i(Vsd) {mos}[gm] {mos}[gds]
.print dc {mos}[cgs] {mos}[cgd] {mos}[cgb]
.end
"""

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def run_ngspice(self, netlist, timeout=60):
        """Run ngspice batch mode and return stdout."""
        with tempfile.NamedTemporaryFile(suffix=".cir", mode="w", delete=False) as f:
            f.write(netlist)
            f.flush()
            tmpfile = f.name

        try:
            result = subprocess.run(
                [self.ngspice_bin, "-b", tmpfile],
                capture_output=True,
                text=True,
                timeout=timeout,
                env={**os.environ, "HOME": self.output_dir},
            )
            return result.stdout + result.stderr
        finally:
            os.unlink(tmpfile)

    @staticmethod
    def parse_dc_tables(output):
        """Parse every ngspice DC output table.

        Returns a list of (sweep_values, columns) with columns shaped
        [n_quantities, n_points] in the order they were .print'ed. ngspice
        splits a .print statement into one table per 3 value-columns, and one
        .print line per table - callers pass exactly 3 quantities per print so
        each print maps to one table.
        """
        tables = []
        lines = output.splitlines()
        i = 0
        while i < len(lines):
            if "v-sweep" not in lines[i]:
                i += 1
                continue
            i += 1
            rows = []
            while i < len(lines):
                parts = lines[i].split()
                stripped = lines[i].strip()
                if not stripped:
                    break
                if set(stripped) <= {"-"}:  # separator line
                    i += 1
                    continue
                if len(parts) < 2:
                    break
                try:
                    int(parts[0])
                    rows.append([float(p) for p in parts[1:]])
                except ValueError:
                    break
                i += 1
            if rows:
                arr = np.array(rows)
                tables.append((arr[:, 0], arr[:, 1:].T))
        return tables

    @staticmethod
    def parse_dc_output(output):
        """Parse ngspice DC sweep output table (first table only)."""
        tables = LookupGenerator.parse_dc_tables(output)
        if not tables:
            return np.array([]), np.array([])
        sweep, cols = tables[0]
        ids = cols[0] if len(cols) else np.array([])
        return sweep, ids

    def run_vgs_sweep(self, *, device_type, length_um, vsb, vds_nominal):
        """Run a single VGS sweep.

        Returns (vgs, ss) where ss has keys 'id','gm','gds','cgs','cgd','cgb';
        the small-signal keys are None when ngspice rejected the device
        parameter path for this PDK/device.
        """
        is_nfet = "nfet" in device_type

        if is_nfet:
            netlist = self.build_nfet_netlist(
                length_um=length_um,
                vsb=vsb,
                vds=vds_nominal,
                vgs_start=self.vgs_start_nfet,
                vgs_stop=self.vgs_stop_nfet,
                vgs_step=self.vgs_step_nfet,
            )
        else:
            netlist = self.build_pfet_netlist(
                length_um=length_um,
                vsb=vsb,
                vsd=abs(vds_nominal),
                vgs_start=self.vgs_start_pfet,
                vgs_stop=self.vgs_stop_pfet,
                vgs_step=self.vgs_step_pfet,
            )

        vgs, ss = self._run_sweep_from_netlist(netlist, is_nfet)
        if vgs is not None and ss.get("gm") is None:
            # Device-parameter path not understood by ngspice: strip the
            # parameter prints and retry (numeric derivatives only).
            fallback = "\n".join(
                ln for ln in netlist.splitlines()
                if not (ln.strip().startswith(".print") and "@m." in ln)
            )
            vgs2, ss2 = self._run_sweep_from_netlist(fallback, is_nfet)
            if vgs2 is not None:
                self.ss_params_failed = True
                return vgs2, ss2
        return vgs, ss

    def _run_sweep_from_netlist(self, netlist, is_nfet):
        """Execute one netlist and parse the tables.

        Returns (vgs, ss_dict) or (None, None) when no usable data came out.
        ss_dict contains 'id' plus 'gm','gds','cgs','cgd','cgb' (None where the
        print table was missing).
        """
        output = self.run_ngspice(netlist)
        tables = self.parse_dc_tables(output)

        if not tables:
            print(f"    ERROR: No data extracted! (is_nfet={is_nfet})")
            print("    ngspice output (last lines):")
            for line in output.splitlines()[-12:]:
                print(f"      {line}")
            return None, None

        vgs, cols = tables[0]
        # The pfet netlist sweeps the Vsg magnitude (0..+|VGS|); flip the axis
        # back to the stored gate-source convention (0..-|VGS|).
        if not is_nfet:
            vgs = -vgs
        names = ("gm", "gds", "cgs", "cgd", "cgb")
        value_cols = list(cols)
        for t_sweep, t_cols in tables[1:]:
            if len(t_sweep) == len(vgs):
                value_cols.extend(t_cols)

        ss = {}
        for k, name in enumerate(["id", *names]):
            ss[name] = value_cols[k] if len(value_cols) > k else None

        n_expected = int(round(
            (self.vgs_stop_nfet - self.vgs_start_nfet) / self.vgs_step_nfet if is_nfet
            else (self.vgs_stop_pfet - self.vgs_start_pfet) / self.vgs_step_pfet
        )) + 1
        if len(vgs) != n_expected or ss["id"] is None or len(ss["id"]) != n_expected:
            print(f"    ERROR: sweep grid mismatch: got {len(vgs)} pts, expected {n_expected}")
            print("    ngspice output (last lines):")
            for line in output.splitlines()[-12:]:
                print(f"      {line}")
            return None, None

        # Drop non-finite columns (sign of a bad/missing parameter table)
        for name in ("id", *names):
            if ss[name] is not None and not np.all(np.isfinite(ss[name])):
                ss[name] = None
        # All five params are treated as one unit: any missing -> none used
        if not all(ss[name] is not None for name in names):
            for name in names:
                ss[name] = None
        return vgs, ss

    def run_full_sweep(self, *, device_type, device_model):
        """Run complete sweep for a device type."""
        is_nfet = "nfet" in device_type

        if is_nfet:
            vgs_ref = np.linspace(
                start=self.vgs_start_nfet,
                stop=self.vgs_stop_nfet,
                num=int(round((self.vgs_stop_nfet - self.vgs_start_nfet) / self.vgs_step_nfet)) + 1,
            )
            vds_nominal = self.vds_nominal_nfet
        else:
            vgs_ref = np.linspace(
                start=self.vgs_start_pfet,
                stop=self.vgs_stop_pfet,
                num=int(round((self.vgs_stop_pfet - self.vgs_start_pfet) / self.vgs_step_pfet)) + 1,
            )
            vds_nominal = self.vds_nominal_pfet

        n_l = len(self.l_values)
        n_vgs = len(vgs_ref)
        n_vsb = len(self.vsb_values)

        id_data = np.zeros((n_l, n_vgs, n_vsb))
        gm_model = np.full((n_l, n_vgs, n_vsb), np.nan)
        gds_data = np.full_like(gm_model, np.nan)
        cgs_data = np.full_like(gm_model, np.nan)
        cgd_data = np.full_like(gm_model, np.nan)
        cgb_data = np.full_like(gm_model, np.nan)

        total = n_l * n_vsb
        start_time = time.time()
        n_failed = 0
        n_done = 0

        def sweep_one(i_l, i_vsb):
            """Worker: one (L, VSB) sweep. Returns (i_l, i_vsb, vgs, ss, err)."""
            try:
                vgs, ss = self.run_vgs_sweep(
                    device_type=device_type,
                    length_um=float(self.l_values[i_l]),
                    vsb=float(self.vsb_values[i_vsb]),
                    vds_nominal=vds_nominal,
                )
                return i_l, i_vsb, vgs, ss, None
            except Exception as e:  # e.g. ngspice timeout / OS error: failed sweep
                return i_l, i_vsb, None, None, str(e)

        jobs = [(i_l, i_vsb) for i_l in range(n_l) for i_vsb in range(n_vsb)]
        print(f"  {total} sweeps on {self.max_workers} parallel workers")
        with ThreadPoolExecutor(max_workers=min(self.max_workers, total)) as pool:
            futures = [pool.submit(sweep_one, i_l, i_vsb) for i_l, i_vsb in jobs]
            for fut in as_completed(futures):
                i_l, i_vsb, vgs, ss, err = fut.result()
                length_um = float(self.l_values[i_l])
                vsb = float(self.vsb_values[i_vsb])
                n_done += 1
                avg = (time.time() - start_time) / n_done
                eta = avg * (total - n_done) / self.max_workers
                if vgs is None:
                    n_failed += 1
                    detail = f" ({err})" if err else ""
                    print(f"  [{device_type}] L={length_um:.2f}um VSB={vsb:.1f}V FAILED "
                          f"({n_done}/{total}) ETA: {self.eta_str(eta)}{detail}")
                    continue
                id_data[i_l, :, i_vsb] = ss["id"]
                if ss.get("gm") is not None:
                    # Model gm/gds/caps (exact, not numerically differentiated)
                    gm_model[i_l, :, i_vsb] = ss["gm"]
                    gds_data[i_l, :, i_vsb] = np.abs(ss["gds"])
                    cgs_data[i_l, :, i_vsb] = np.abs(ss["cgs"])
                    cgd_data[i_l, :, i_vsb] = np.abs(ss["cgd"])
                    cgb_data[i_l, :, i_vsb] = np.abs(ss["cgb"])
                print(f"  [{device_type}] L={length_um:.2f}um VSB={vsb:.1f}V {len(vgs)} points "
                      f"({n_done}/{total}) ETA: {self.eta_str(eta)}")

        if n_failed == total:
            raise RuntimeError(
                f"All {total} VGS sweeps failed for '{device_model}' - it is likely "
                f"not a valid device model in {self.pdk_name} corner '{self.corner}' "
                f"(check the name with resolve_device, e.g. 'nfet3_lvt' or "
                f"'sky130_fd_pr__nfet_01v8_lvt')"
            )
        if n_failed:
            print(f"  WARNING: {n_failed}/{total} sweeps failed - "
                  f"the table has zero rows at those points")
        if not np.any(id_data):
            raise RuntimeError(
                f"Simulation produced no drain current for '{device_model}' - "
                f"refusing to save a useless table"
            )

        if np.all(np.isnan(gm_model)):
            print("  NOTE: device parameters unavailable for this device - "
                  "falling back to numeric gm (no gain/fT data in the table)")
            gm_data = np.gradient(id_data, vgs_ref, axis=1, edge_order=2)
            ss_ok = False
        else:
            gm_data = np.where(np.isnan(gm_model), 0.0, gm_model)
            ss_ok = True

        # Compute GM/ID
        gm_id_data = np.zeros_like(id_data)
        mask = np.abs(id_data) > 1e-15  # Avoid division by zero
        gm_id_data[mask] = np.abs(gm_data[mask] / id_data[mask])

        data = {
            "VERSION": np.array(2),
            "L": self.l_values * 1e-6,
            "VGS": vgs_ref,
            "VDS": np.array([vds_nominal]),
            "VSB": self.vsb_values,
            "ID": id_data,
            "GM": gm_data,
            "GM_ID": gm_id_data,
            "W": np.array(self.w_fixed * 1e-6),
            "TEMP": np.array(self.temp_c + 273.15),
            # Simulation conditions (corner is filename-only otherwise, and
            # TEMP above is Kelvin; these make multi-condition table sets
            # self-describing for the navigator)
            "CORNER": self.corner,
            "TEMP_C": np.array(self.temp_c),
        }
        if ss_ok:
            data["GDS"] = gds_data
            data["CGS"] = cgs_data
            data["CGD"] = cgd_data
            data["CGB"] = cgb_data
            data["GM_SOURCE"] = "model"
        else:
            data["GM_SOURCE"] = "gradient"
        return data

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save_pkl(self, *, data, device_model):
        """Save lookup data as a pickle dict (keys: L, VGS, VDS, VSB, ID, GM,
        GM_ID, W, TEMP; arrays indexed [L, VGS, VSB]). Read it back with
        lookup_query.load_lookup. The filename carries the device model's
        short name (sky130_nfet_01v8_lvt_lookup.pkl)."""
        import pickle
        label = re.sub(rf"^{re.escape(self.pdk_name)}_fd_(?:pr__)?", "", device_model.lower())
        if self.name_conditions:
            label = f"{label}_{self.corner}_{temp_label(self.temp_c)}"
        fname = os.path.join(self.output_dir, f"{self.pdk_name}_{label}_lookup.pkl")
        with open(fname, "wb") as f:
            pickle.dump(data, f)
        print(f"  Saved {fname}")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, *, specs, corner):
        """Run the full generation process.

        specs: list of (device_type, device_model) pairs, e.g.
        [("nfet", "sky130_fd_pr__nfet_01v8"), ("pfet", "sky130_fd_pr__pfet_01v8")].
        """
        print("=" * 60)
        print(f"{self.pdk_name.upper()} gm/ID Lookup Table Generator")
        print(f"Devices: {', '.join(m for _, m in specs)}")
        print(f"Corner:  {corner}")
        print(f"L range: {self.l_values[0]:.2f} - {self.l_values[-1]:.2f} um ({len(self.l_values)} points)")
        print(f"W:       {self.w_fixed} um")
        print(f"Temp:    {self.temp_c} C")
        print("=" * 60)

        overall_start = time.time()

        for device_type, device_model in specs:
            dev_start = time.time()
            print(f"\nSimulating {device_model}...")
            data = self.run_full_sweep(
                device_type=device_type,
                device_model=device_model,
            )
            self.save_pkl(data=data, device_model=device_model)

            dev_elapsed = time.time() - dev_start
            print(f"  {device_model} complete in {self.eta_str(dev_elapsed)}")

        overall_elapsed = time.time() - overall_start
        print(f"\nAll done in {self.eta_str(overall_elapsed)}")


def main():
    parser = argparse.ArgumentParser(description="Generate gm/ID lookup tables")
    parser.add_argument("--device", default="nfet3",
                        help="Device name: shorthand (nfet/nfet3/pfet/pfet3), flavor/variant shorthand "
                             "(nfet_lvt, pfet3_hvt, nfet3_01v8_lvt, ...), or full PDK model name; "
                             "'all' generates the PDK's default nfet + pfet")
    parser.add_argument("--corner", default="tt",
                        help="Process corner (e.g. tt/ff/ss/sf/fs for sky130) or 'all' for every "
                             "corner the PDK defines")
    parser.add_argument("--temp", default="27",
                        help="Simulation temperature in C (default 27) or 'all' for the standard "
                             "set -40/25/60/80")
    parser.add_argument("--jobs", "-j", type=int, default=None,
                        help="Parallel ngspice sweeps per table (default: all CPU cores; 1 = sequential)")
    parser.add_argument("--pdk", choices=["sky130", "gf180"], default="sky130",
                        help="PDK to use (default: sky130)")
    args = parser.parse_args()

    if "PDK_ROOT" not in os.environ:
        print("Error: PDK_ROOT environment variable is not set")
        sys.exit(1)

    # Get PDK configuration
    pdk_config = get_pdk_config(args.pdk)

    pdk_path = os.path.join(os.environ["PDK_ROOT"], pdk_config["dir_name"])
    ngspice_lib = os.path.join(pdk_path, pdk_config["lib_file"])
    ngspice_bin = "ngspice"
    output_dir = os.path.dirname(os.path.abspath(__file__))

    # Devices to generate: ('all' -> the PDK's default nfet + pfet)
    try:
        if args.device == "all":
            specs = [("nfet", pdk_config["devices"]["nfet3"]),
                     ("pfet", pdk_config["devices"]["pfet3"])]
        else:
            device_model, device_type = resolve_device(args.device, args.pdk)
            specs = [(device_type, device_model)]
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    device_map = dict(specs)

    l_values = np.arange(0.5, 5.0 + 0.001, 0.25)
    w_fixed = 10.0

    v_ranges = pdk_config["voltage_ranges"]
    vds_nominal_nfet = v_ranges["nfet"]["vds_nominal"]
    vds_nominal_pfet = v_ranges["pfet"]["vds_nominal"]

    vgs_start_nfet = v_ranges["nfet"]["vgs_start"]
    vgs_stop_nfet = v_ranges["nfet"]["vgs_stop"]
    vgs_step_nfet = v_ranges["nfet"]["vgs_step"]

    vgs_start_pfet = v_ranges["pfet"]["vgs_start"]
    vgs_stop_pfet = v_ranges["pfet"]["vgs_stop"]
    vgs_step_pfet = v_ranges["pfet"]["vgs_step"]

    vsb_values = np.array([0.0, 0.3, 0.6, 0.9, 1.2])

    # Corners/temperatures to cover ('all' -> every corner / the standard temp set)
    if args.corner == "all":
        corners = list(pdk_config["corner_map"])
    else:
        corners = [args.corner]
    temps = list(DEFAULT_TEMPS) if args.temp == "all" else [float(args.temp)]
    if len(corners) * len(temps) > 1:
        print(f"Generating {len(specs)} device(s) x {len(corners)} corner(s) x "
              f"{len(temps)} temperature(s) = {len(corners) * len(temps) * len(specs)} table(s)")

    for corner in corners:
        for temp_c in temps:
            with_cond = (len(corners) > 1 or len(temps) > 1
                         or corner != "tt" or temp_c != 27.0)
            gen = LookupGenerator(
                pdk_name=args.pdk,
                pdk_path=pdk_path,
                ngspice_lib=ngspice_lib,
                ngspice_bin=ngspice_bin,
                device_map=device_map,
                l_values=l_values,
                w_fixed=w_fixed,
                vds_nominal_nfet=vds_nominal_nfet,
                vds_nominal_pfet=vds_nominal_pfet,
                vgs_start_nfet=vgs_start_nfet,
                vgs_stop_nfet=vgs_stop_nfet,
                vgs_step_nfet=vgs_step_nfet,
                vgs_start_pfet=vgs_start_pfet,
                vgs_stop_pfet=vgs_stop_pfet,
                vgs_step_pfet=vgs_step_pfet,
                vsb_values=vsb_values,
                temp_c=temp_c,
                corner=corner,
                output_dir=output_dir,
                name_conditions=with_cond,
                max_workers=args.jobs,
            )

            try:
                gen.run(specs=specs, corner=corner)
            except RuntimeError as e:
                print(f"Error: {e}")
                sys.exit(1)


if __name__ == "__main__":
    main()
