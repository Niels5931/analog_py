#!/usr/bin/env python3
"""
Generate gm/ID lookup tables for sky130A/gf180mcuA devices.

Uses raw ngspice batch mode (ngspice -b) with DC VGS sweeps at fixed VDS.
Extracts ID, computes gm and gm/id in Python via np.gradient.

Output: .mat files compatible with PyGMID Lookup class.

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
        device = self.device_map.get("nfet3", "nfet")
        include_design = self._get_include_design()
        lib_stmt = self._get_lib_statement("nfet3", self.corner)
        
        return f"""\
* {self.pdk_name} nfet VGS sweep  L={length_um}um  VSB={vsb}V  VDS={vds}V
{include_design}{lib_stmt}

Vds drain source {vds}
Vgs gate source {vgs_start}
Vsb source 0 {vsb}

XM1 drain gate source 0 {device} L={length_um} W={self.w_fixed}

.dc Vgs {vgs_start} {vgs_stop} {vgs_step}
.print dc i(Vds)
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
        device = self.device_map.get("pfet3", "pfet")
        include_design = self._get_include_design()
        lib_stmt = self._get_lib_statement("pfet3", self.corner)
        
        return f"""\
* {self.pdk_name} pfet VGS sweep  L={length_um}um  VSB={vsb}V  VSD={vsd}V
{include_design}{lib_stmt}

Vsd source drain {vsd}
Vsg source gate {vgs_start}
Vsb source 0 {vsb}

XM1 drain gate source 0 {device} L={length_um} W={self.w_fixed}

.dc Vsg {vgs_start} {vgs_stop} {vgs_step}
.print dc i(Vsd)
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
    def parse_dc_output(output):
        """Parse ngspice DC sweep output table."""
        vgs = []
        ids = []
        in_data = False
        for line in output.splitlines():
            if "v-sweep" in line and ("#" in line or "branch" in line):
                in_data = True
                continue
            if in_data:
                stripped = line.strip()
                if not stripped or stripped.startswith("-"):
                    continue
                parts = stripped.split()
                if len(parts) >= 3:
                    try:
                        int(parts[0])
                        v = float(parts[1])
                        i = float(parts[2])
                        vgs.append(v)
                        ids.append(i)
                    except ValueError:
                        in_data = False
        return np.array(vgs), np.array(ids)

    def run_vgs_sweep(self, *, device_type, length_um, vsb, vds_nominal):
        """Run a single VGS sweep and return (vgs, id) arrays."""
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

        output = self.run_ngspice(netlist)
        vgs, ids = self.parse_dc_output(output)

        if len(vgs) == 0:
            print(f"    WARNING: No data extracted! L={length_um} VSB={vsb}")
            if is_nfet:
                n = int(round((self.vgs_stop_nfet - self.vgs_start_nfet) / self.vgs_step_nfet)) + 1
                return np.linspace(self.vgs_start_nfet, self.vgs_stop_nfet, n), np.zeros(n)
            else:
                n = int(round((self.vgs_stop_pfet - self.vgs_start_pfet) / self.vgs_step_pfet)) + 1
                return np.linspace(self.vgs_start_pfet, self.vgs_stop_pfet, n), np.zeros(n)

        return vgs, ids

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

                vgs, ids = self.run_vgs_sweep(
                    device_type=device_type,
                    length_um=length_um,
                    vsb=vsb,
                    vds_nominal=vds_nominal,
                )
                id_data[idx_l, :, idx_vsb] = ids
                print(f"{len(vgs)} points")

        gm_data = np.gradient(id_data, vgs_ref, axis=1, edge_order=2)

        # Compute GM/ID
        gm_id_data = np.zeros_like(id_data)
        mask = np.abs(id_data) > 1e-15  # Avoid division by zero
        gm_id_data[mask] = np.abs(gm_data[mask] / id_data[mask])

        return {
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

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save_pkl(self, *, data, device_type):
        """Save lookup data to .pkl file in PyGMID-compatible format."""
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
    parser.add_argument("--device", choices=["nfet3", "pfet3", "all"], default="nfet3")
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

    devices = ["nfet3", "pfet3"] if args.device == "all" else [args.device]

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
