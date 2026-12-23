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
    python generate_lookup.py [--device nfet3|pfet3|all] [--corner tt] [--pdk sky130|gf180]
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np


# Shorthand device names -> canonical key into PDK_CONFIG[pdk]["devices"]
DEVICE_ALIASES = {
    "nfet": "nfet3",
    "nfet3": "nfet3",
    "pfet": "pfet3",
    "pfet3": "pfet3",
}


def resolve_device(name, pdk_name):
    """Map shorthand device names (nfet, nfet3, pfet, ...) to the native PDK
    device model. Unknown names are passed through unchanged.

    Returns (device_model, device_type) with device_type in {"nfet", "pfet"}.
    """
    key = DEVICE_ALIASES.get(name.lower())
    if key is not None:
        devices = get_pdk_config(pdk_name)["devices"]
        return devices[key], key.rstrip("3")
    device_type = "nfet" if "nfet" in name.lower() else "pfet" if "pfet" in name.lower() else None
    if device_type is None:
        raise ValueError(f"Cannot infer device type from model name: {name}")
    return name, device_type


# PDK Configuration
PDK_CONFIG = {
    "sky130": {
        "dir_name": "sky130A",
        "lib_file": "libs.tech/ngspice/sky130.lib.spice",
        "corner_map": {"tt": "tt", "ff": "ff", "ss": "ss", "sf": "sf", "fs": "fs"},
        "devices": {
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
* {self.pdk_name} nfet VGS sweep  L={length_um}um  VSB={vsb}V  VDS={vds}V
{include_design}{lib_stmt}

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
* {self.pdk_name} pfet VGS sweep  L={length_um}um  VSB={vsb}V  VSD={vsd}V
{include_design}{lib_stmt}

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

        for idx_l, length_um in enumerate(self.l_values):
            for idx_vsb, vsb in enumerate(self.vsb_values):
                done = idx_l * n_vsb + idx_vsb
                elapsed = time.time() - start_time
                eta = (elapsed / (done + 1)) * (total - done - 1) if done > 0 else 0
                print(
                    f"  [{device_type}] L={length_um:.2f}um VSB={vsb:.1f}V ({done+1}/{total}) ETA: {self.eta_str(eta)}",
                    end=" ... ",
                )
                sys.stdout.flush()

                vgs, ss = self.run_vgs_sweep(
                    device_type=device_type,
                    length_um=length_um,
                    vsb=vsb,
                    vds_nominal=vds_nominal,
                )
                if vgs is None:
                    print("FAILED")
                    continue
                id_data[idx_l, :, idx_vsb] = ss["id"]
                if ss.get("gm") is not None:
                    # Model gm/gds/caps (exact, not numerically differentiated)
                    gm_model[idx_l, :, idx_vsb] = ss["gm"]
                    gds_data[idx_l, :, idx_vsb] = np.abs(ss["gds"])
                    cgs_data[idx_l, :, idx_vsb] = np.abs(ss["cgs"])
                    cgd_data[idx_l, :, idx_vsb] = np.abs(ss["cgd"])
                    cgb_data[idx_l, :, idx_vsb] = np.abs(ss["cgb"])
                print(f"{len(vgs)} points")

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

    def save_pkl(self, *, data, device_type):
        """Save lookup data as a pickle dict (keys: L, VGS, VDS, VSB, ID, GM,
        GM_ID, W, TEMP; arrays indexed [L, VGS, VSB]). Read it back with
        lookup_query.load_lookup."""
        import pickle
        fname = os.path.join(self.output_dir, f"{self.pdk_name}_{device_type}_lookup.pkl")
        with open(fname, "wb") as f:
            pickle.dump(data, f)
        print(f"  Saved {fname}")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, *, devices, corner):
        """Run the full generation process."""
        print("=" * 60)
        print(f"{self.pdk_name.upper()} gm/ID Lookup Table Generator")
        print(f"Devices: {', '.join(devices)}")
        print(f"Corner:  {corner}")
        print(f"L range: {self.l_values[0]:.2f} - {self.l_values[-1]:.2f} um ({len(self.l_values)} points)")
        print(f"W:       {self.w_fixed} um")
        print(f"Temp:    {self.temp_c} C")
        print("=" * 60)

        overall_start = time.time()

        for dev in devices:
            dev_start = time.time()
            print(f"\nSimulating {dev} ({self.device_map[dev]})...")
            data = self.run_full_sweep(
                device_type=dev,
                device_model=self.device_map[dev],
            )
            self.save_pkl(data=data, device_type=dev)

            dev_elapsed = time.time() - dev_start
            print(f"  {dev} complete in {self.eta_str(dev_elapsed)}")

        overall_elapsed = time.time() - overall_start
        print(f"\nAll done in {self.eta_str(overall_elapsed)}")


def main():
    parser = argparse.ArgumentParser(description="Generate gm/ID lookup tables")
    parser.add_argument("--device", choices=["nfet3", "pfet3", "nfet", "pfet", "all"], default="nfet3",
                        help="Device shorthand (nfet/nfet3/pfet/pfet3, resolved to the native PDK model)")
    parser.add_argument("--corner", default="tt")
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

    device_map = pdk_config["devices"]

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
    temp_c = 27
    corner = args.corner

    devices = ["nfet3", "pfet3"] if args.device == "all" else [DEVICE_ALIASES.get(args.device.lower(), args.device)]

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
    )

    gen.run(devices=devices, corner=corner)


if __name__ == "__main__":
    main()
