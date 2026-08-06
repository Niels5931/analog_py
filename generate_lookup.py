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
import shutil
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
    # 180nm ASU PTM BSIM3v3 card, simulated through VACASK (not ngspice).
    # Lives in the repo at <repo>/src/analog/vacask/models/cmos180n_ptm.lib.
    # lib_file path here is resolved by _vacask_lib_path() relative to the
    # analog_py directory; do not rely on PDK_ROOT.
    "ptm180": {
        "simulator": "vacask",
        "dir_name": ".",
        "lib_file": "src/analog/vacask/models/cmos180n_ptm.lib",
        "osdi_module": "bsim3v3",                 # the name used by `load`
        "corner_map": {"tt": "tm"},                # PTM card exposes `section=tm`
        "devices": {
            "nfet3": "nmosmod",
            "pfet3": "pmosmod",
        },
        "voltage_ranges": {
            "nfet": {"vgs_start": 0.0, "vgs_stop": 1.8, "vgs_step": 0.05, "vds_nominal": 0.9},
            "pfet": {"vgs_start": 0.0, "vgs_stop": -1.8, "vgs_step": -0.05, "vds_nominal": -0.9},
        },
        "lib_format": "vacask",                    # bypasses .lib statement
    },
    # IHP SG13G2 PDK, must be converted to vacask format first via
    # vacask's sg13g2tovc.py converter (creates libs.tech/vacask/ tree
    # under $PDK_ROOT/$PDK). Environment variables required at runtime:
    #   PDK_ROOT = <path>/IHP-Open-PDK  (parent of ihp-sg13g2/)
    #   PDK      = ihp-sg13g2
    # A copy of the PDK's libs.tech/vacask/.vacaskrc.toml must also be
    # placed in the netlist directory so vacask picks up the include/
    # module path settings (see _vacask_setup_rc()).
    "ihp": {
        "simulator": "vacask",
        "dir_name": "ihp-sg13g2",
        "lib_file": "libs.tech/vacask/models/cornerMOSlv.lib",
        "common_lib": "libs.tech/vacask/models/sg13g2_vacask_common.lib",  # include first
        "osdi_module": None,                     # OSDI loaded via .vacaskrc.toml module_path_prefix
        "vacaskrc": "libs.tech/vacask/.vacaskrc.toml",  # copied into per-run tempdir
        "corner_map": {"tt": "mos_tt", "ss": "mos_ss", "ff": "mos_ff"},
        "devices": {
            "nfet3": "sg13_lv_nmos",
            "pfet3": "sg13_lv_pmos",
        },
        "voltage_ranges": {
            "nfet": {"vgs_start": 0.0, "vgs_stop": 1.5, "vgs_step": 0.05, "vds_nominal": 0.75},
            "pfet": {"vgs_start": 0.0, "vgs_stop": -1.5, "vgs_step": -0.05, "vds_nominal": -0.75},
        },
        "lib_format": "vacask",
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


class VacaskLookupGenerator(LookupGenerator):
    """
    VACASK-backed variant of LookupGenerator. Same output .pkl shape
    (L, VGS, VDS, VSB, ID, GM, GM_ID, W, TEMP) so downstream PyGMID tooling
    works without modification. Overrides the netlist builder, the run
    step, and the parser; reuses run_full_sweep + save_pkl.

    Differences from the ngspice backend:
    - Emits a vacask `.sim` (terminal order D-G-S-B for BSIM3 instances,
      source declarations `v_vds (d 0) v type="dc" dc=...`, and a `control`
      block with `sweep sw_vgs instance="v_vgs" parameter="dc" ...`
      wrapping `analysis op1 op`).
    - Invokes `vacask -qp <sim>` in a per-run temp directory, then loads
      the emitted `op1.raw` via vacask's own rawfile.rawread and extracts
      the drain current from the `v_vds:flow(br)` column.
    - All currents are taken in absolute value so that PMOS (whose Id is
      negative by VACASK's branch-current sign convention) and NMOS share
      the same downstream gm/gm_id math.
    """

    def __init__(self, *args, vacask_bin="vacask", vacask_pythonpath=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.vacask_bin = vacask_bin
        self.vacask_pythonpath = vacask_pythonpath

    # ------------------------------------------------------------------
    # Path handling
    # ------------------------------------------------------------------

    def _vacask_lib_path(self):
        """Absolute path to the PTM model card.

        The ptm180 PDK_CONFIG entries use repo-relative paths since they
        don't live under PDK_ROOT. Resolve relative to the analog_py
        directory (two levels up from this file): <repo>/<lib_file>.
        For PDKs that do live under PDK_ROOT (e.g. ihp), resolve against
        $(PDK_ROOT)/$(PDK)/<lib_file> instead.
        """
        lp = self.pdk_config["lib_file"]
        if os.path.isabs(lp):
            return lp
        if "PDK_ROOT" in os.environ and self.pdk_config.get("dir_name", ".") != ".":
            pdk_root = os.environ["PDK_ROOT"]
            pdk_subdir = self.pdk_config["dir_name"]
            if "PDK" in os.environ:
                # vacask demo convention: $(PDK_ROOT)/$(PDK)/...
                pdk_subdir = os.environ["PDK"]
            return os.path.join(pdk_root, pdk_subdir, lp)
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(repo_root, lp)

    def _vacask_common_lib_path(self):
        """Absolute path to a 'common' include that must precede the
        corner lib (IHP's sg13g2_vacask_common.lib). None if not used."""
        cl = self.pdk_config.get("common_lib")
        if not cl:
            return None
        if os.path.isabs(cl):
            return cl
        if "PDK_ROOT" in os.environ:
            pdk_subdir = self.pdk_config.get("dir_name", ".")
            if "PDK" in os.environ:
                pdk_subdir = os.environ["PDK"]
            return os.path.join(os.environ["PDK_ROOT"], pdk_subdir, cl)
        return None

    def _vacask_setup_rc(self, tdir):
        """Copy the PDK's .vacaskrc.toml into the per-run tempdir so vacask
        picks up include/module path configuration. No-op for PDKs without
        a vacask config (ptm180 uses an absolute-load block instead)."""
        rc_src = self.pdk_config.get("vacaskrc")
        if not rc_src:
            return
        if "PDK_ROOT" in os.environ:
            pdk_subdir = self.pdk_config.get("dir_name", ".")
            if "PDK" in os.environ:
                pdk_subdir = os.environ["PDK"]
            rc_path = os.path.join(os.environ["PDK_ROOT"], pdk_subdir, rc_src)
        else:
            rc_path = rc_src
        if os.path.exists(rc_path):
            shutil.copy(rc_path, os.path.join(tdir, ".vacaskrc.toml"))

    def _vacask_load_block(self):
        """Top-of-netlist load + include for vacask."""
        pdk_corner = self.pdk_config["corner_map"].get(self.corner, self.corner)
        lines = []
        # OSDI module load: explicit for ptm180, implicit for ihp
        # (the latter relies on .vacaskrc.toml's module_path_prefix).
        if self.pdk_config.get("osdi_module"):
            lines.append(f'load "{self.pdk_config["osdi_module"]}.osdi"')
        # Common include (IHP) must precede the corner lib.
        common = self._vacask_common_lib_path()
        if common:
            lines.append(f'include "{common}"')
        lines.append(f'include "{self._vacask_lib_path()}" section={pdk_corner}')
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------
    # Netlist generation
    # ------------------------------------------------------------------

    def build_nfet_netlist(self, *, length_um, vsb, vds, vgs_start, vgs_stop, vgs_step):
        loadblk = self._vacask_load_block()
        w_um = self.w_fixed
        device = self.device_map.get("nfet3", "nmosmod")
        # Body at ground (0), source held at Vsb above body by v_vsb.
        # Drain-gate voltages are differential against the source so they
        # represent true Vds / Vgs regardless of the VSB offset.
        return f"""\
* ptm180 nfet Vgs sweep  L={length_um}um  W={w_um}um  VSB={vsb}V  VDS={vds}V
ground 0
{loadblk}
model v vsource

m1 (d g s 0) {device} w={w_um}u l={length_um}u

v_vds (d s) v type="dc" dc={vds}
v_vgs (g s) v type="dc" dc={vgs_start}
v_vsb (s 0) v type="dc" dc={vsb}

control
  save (default
    v(d) v(g) v(s)
    i(v_vds) i(v_vgs)
  )
  sweep sw_vgs instance="v_vgs" parameter="dc" from={vgs_start} to={vgs_stop} step={vgs_step}
    analysis op1 op
endc
"""

    def build_pfet_netlist(self, *, length_um, vsb, vsd, vgs_start, vgs_stop, vgs_step):
        loadblk = self._vacask_load_block()
        w_um = self.w_fixed
        device = self.device_map.get("pfet3", "pmosmod")
        # Body at ground (0); source held at Vsb above body. For PMOS the
        # source is the higher-potential terminal, so v_vsd raises source
        # above drain by vsd, and v_vgs is swept from 0 (off) to a negative
        # value (on). All differential against the source terminal.
        return f"""\
* ptm180 pfet Vgs sweep  L={length_um}um  W={w_um}um  VSB={vsb}V  VSD={vsd}V
ground 0
{loadblk}
model v vsource

m1 (d g s 0) {device} w={w_um}u l={length_um}u

v_vsd (s d) v type="dc" dc={vsd}
v_vgs (g s) v type="dc" dc={vgs_start}
v_vsb (s 0) v type="dc" dc={vsb}

control
  save (default
    v(d) v(g) v(s)
    i(v_vsd) i(v_vgs)
  )
  sweep sw_vgs instance="v_vgs" parameter="dc" from={vgs_start} to={vgs_stop} step={vgs_step}
    analysis op1 op
endc
"""

    # ------------------------------------------------------------------
    # Run + parse
    # ------------------------------------------------------------------

    def run_vgs_sweep(self, *, device_type, length_um, vsb, vds_nominal):
        is_nfet = "nfet" in device_type
        if is_nfet:
            netlist = self.build_nfet_netlist(
                length_um=length_um, vsb=vsb, vds=vds_nominal,
                vgs_start=self.vgs_start_nfet,
                vgs_stop=self.vgs_stop_nfet,
                vgs_step=self.vgs_step_nfet,
            )
            vgs_start, vgs_stop, vgs_step = (
                self.vgs_start_nfet, self.vgs_stop_nfet, self.vgs_step_nfet
            )
            cur_col = "v_vds:flow(br)"
        else:
            netlist = self.build_pfet_netlist(
                length_um=length_um, vsb=vsb, vsd=abs(vds_nominal),
                vgs_start=self.vgs_start_pfet,
                vgs_stop=self.vgs_stop_pfet,
                vgs_step=self.vgs_step_pfet,
            )
            vgs_start, vgs_stop, vgs_step = (
                self.vgs_start_pfet, self.vgs_stop_pfet, self.vgs_step_pfet
            )
            cur_col = "v_vsd:flow(br)"

        # Run in a fresh tempdir so op1.raw doesn't collide with previous runs
        with tempfile.TemporaryDirectory() as tdir:
            self._vacask_setup_rc(tdir)
            sim_path = os.path.join(tdir, "sweep.sim")
            with open(sim_path, "w") as f:
                f.write(netlist)
            # vacask needs a trailing newline on endc; ensure it.
            env = {**os.environ}
            if self.vacask_pythonpath:
                env["PYTHONPATH"] = self.vacask_pythonpath
            result = subprocess.run(
                [self.vacask_bin, "-qp", sim_path],
                cwd=tdir, capture_output=True, text=True, timeout=120, env=env,
            )
            raw_path = os.path.join(tdir, "op1.raw")
            if not os.path.exists(raw_path):
                # surface vacask's stderr for debugging
                raise RuntimeError(
                    f"vacask produced no op1.raw.\n"
                    f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}\n"
                    f"netlist:\n{netlist}"
                )
            # Parse rawfile using vacask's own rawfile module
            if self.vacask_pythonpath:
                sys.path.insert(0, self.vacask_pythonpath)
            try:
                from rawfile import rawread
            finally:
                if self.vacask_pythonpath and self.vacask_pythonpath in sys.path:
                    sys.path.remove(self.vacask_pythonpath)

            p = rawread(raw_path).get()
            d = np.asarray(p.data)
            idx = p.nameToIndex
            if cur_col not in p.names:
                raise RuntimeError(
                    f"expected '{cur_col}' in op1.raw names; got {p.names}\n"
                    f"netlist:\n{netlist}"
                )
            vgs = d[:, idx["sw_vgs"]]
            ids = np.abs(d[:, idx[cur_col]])

        # vacask emits rows in sweep order (vgs_start -> vgs_stop), which
        # matches the VGS reference axis built by run_full_sweep
        # (linspace(vgs_start, vgs_stop, n)). Do NOT sort -- sorting the
        # negative-sweep (PMOS) data would reverse it relative to vgs_ref
        # and silently break the lookup-table alignment.

        if len(vgs) == 0:
            print(f"    WARNING: No data extracted! L={length_um} VSB={vsb}")
            n = int(round((vgs_stop - vgs_start) / vgs_step)) + 1
            return np.linspace(vgs_start, vgs_stop, n), np.zeros(n)
        return vgs, ids


def main():
    parser = argparse.ArgumentParser(description="Generate gm/ID lookup tables")
    parser.add_argument("--device", choices=["nfet3", "pfet3", "all"], default="nfet3")
    parser.add_argument("--corner", default="tt")
    parser.add_argument("--pdk", choices=["sky130", "gf180", "ptm180", "ihp"], default="sky130",
                        help="PDK to use (default: sky130)")
    parser.add_argument("--simulator", choices=["ngspice", "vacask"], default=None,
                        help="Override simulator backend (default: per-PDK)")
    parser.add_argument("--vacask-bin", default="vacask",
                        help="Path to vacask binary (default: vacask)")
    parser.add_argument("--vacask-pythonpath", default=None,
                        help="PYTHONPATH addition to find vacask's rawfile.py")
    args = parser.parse_args()

    if "PDK_ROOT" not in os.environ and args.pdk not in ("ptm180",):
        print("Error: PDK_ROOT environment variable is not set")
        sys.exit(1)

    # Get PDK configuration
    pdk_config = get_pdk_config(args.pdk)

    # Pick simulator: explicit --simulator overrides, else from PDK config
    # (default to ngspice for sky130/gf180).
    simulator = args.simulator or pdk_config.get("simulator", "ngspice")

    if args.pdk == "ptm180":
        pdk_path = ""                       # unused (path resolved from repo)
        ngspice_lib = pdk_config["lib_file"]  # informational only
    else:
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

    gen_kwargs = dict(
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
    if simulator == "vacask":
        gen = VacaskLookupGenerator(
            vacask_bin=args.vacask_bin,
            vacask_pythonpath=args.vacask_pythonpath,
            **gen_kwargs,
        )
    else:
        gen = LookupGenerator(**gen_kwargs)

    gen.run(devices=devices, corner=corner)


if __name__ == "__main__":
    main()
