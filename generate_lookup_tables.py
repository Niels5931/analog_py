#!/usr/bin/env python3
"""
Generate gm/ID lookup tables for sky130A/gf180mcuA devices.

Usage:
    python generate_lookup_tables.py --device sky130_fd_pr__nfet_01v8_lvt
    python generate_lookup_tables.py --device sky130_fd_pr__pfet_01v8_lvt --length-min 0.35 --length-max 10 --length-incr 0.25
    python generate_lookup_tables.py --device nfet_03v3 --pdk gf180
"""

import argparse
import os
import pickle
import sys

import numpy as np

from generate_lookup import LookupGenerator, VacaskLookupGenerator, get_pdk_config


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate gm/ID lookup tables for sky130A/gf180mcuA devices"
    )
    parser.add_argument(
        "--pdk",
        type=str,
        choices=["sky130", "gf180", "ptm180", "ihp"],
        default="sky130",
        help="PDK to use (default: sky130)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device model name (default: auto-selected based on PDK)",
    )
    parser.add_argument(
        "--corner",
        type=str,
        default="tt",
        help="Process corner (default: tt)",
    )
    parser.add_argument(
        "--length-min",
        type=float,
        default=None,
        help="Minimum length in um (default: PDK-specific)",
    )
    parser.add_argument(
        "--length-max",
        type=float,
        default=5.0,
        help="Maximum length in um (default: 5.0)",
    )
    parser.add_argument(
        "--length-incr",
        type=float,
        default=0.25,
        help="Length increment in um (default: 0.25)",
    )
    parser.add_argument(
        "--vsb-min",
        type=float,
        default=0.0,
        help="Minimum VSB in V (default: 0.0)",
    )
    parser.add_argument(
        "--vsb-max",
        type=float,
        default=None,
        help="Maximum VSB in V (default: PDK-specific)",
    )
    parser.add_argument(
        "--vsb-num-points",
        type=int,
        default=2,
        help="Number of VSB points (default: 2)",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=10.0,
        help="Device width in um (default: 10.0)",
    )
    parser.add_argument(
        "--vds",
        type=float,
        default=None,
        help="VDS/VSD nominal voltage in V (default: PDK-specific)",
    )
    parser.add_argument(
        "--vgs-start",
        type=float,
        default=None,
        help="VGS start voltage in V (default: 0)",
    )
    parser.add_argument(
        "--vgs-stop",
        type=float,
        default=None,
        help="VGS stop voltage in V (default: PDK-specific)",
    )
    parser.add_argument(
        "--vgs-step",
        type=float,
        default=0.05,
        help="VGS step size in V (default: 0.05)",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=27.0,
        help="Temperature in C (default: 27.0)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output filename (default: auto-generated from device name)",
    )
    parser.add_argument(
        "--ngspice",
        type=str,
        default="ngspice",
        help="Path to ngspice binary (default: ngspice)",
    )
    parser.add_argument(
        "--simulator",
        choices=["ngspice", "vacask"],
        default=None,
        help="Override simulator backend (default: per-PDK)",
    )
    parser.add_argument(
        "--vacask-bin",
        default="vacask",
        help="Path to vacask binary (default: vacask)",
    )
    parser.add_argument(
        "--vacask-pythonpath",
        default=None,
        help="PYTHONPATH addition to find vacask's rawfile.py",
    )

    return parser.parse_args()


def infer_device_type(device_model):
    """Infer nfet/pfet from device model name."""
    name = device_model.lower()
    if "nfet" in name or "nmos" in name:
        return "nfet"
    elif "pfet" in name or "pmos" in name:
        return "pfet"
    else:
        raise ValueError(f"Cannot infer device type from model name: {device_model}")


def main():
    args = parse_arguments()

    # Get PDK configuration
    pdk_config = get_pdk_config(args.pdk)

    # Determine device
    if args.device is None:
        # Use default device from PDK config
        device = pdk_config["devices"]["nfet3"]
    else:
        device = args.device

    # Infer device type
    device_type = infer_device_type(device)
    is_nfet = device_type == "nfet"

    # Get default voltage ranges from PDK config
    v_ranges = pdk_config["voltage_ranges"]
    v_range = v_ranges["nfet"] if is_nfet else v_ranges["pfet"]

    # Build L values array
    length_min = args.length_min if args.length_min is not None else 0.35
    l_values = np.arange(length_min, args.length_max + 0.001, args.length_incr)
    if len(l_values) == 0:
        print(f"Error: No length values in range [{length_min}, {args.length_max}] with incr {args.length_incr}")
        sys.exit(1)

    # Build VSB values array
    vsb_max = args.vsb_max if args.vsb_max is not None else v_range["vds_nominal"]
    vsb_values = np.linspace(args.vsb_min, vsb_max, args.vsb_num_points)

    # Determine VDS nominal
    if args.vds is not None:
        vds_nominal = args.vds
    else:
        vds_nominal = v_range["vds_nominal"]

    # Determine VGS range
    if args.vgs_start is not None:
        vgs_start = args.vgs_start
    else:
        vgs_start = v_range["vgs_start"]

    if args.vgs_stop is not None:
        vgs_stop = args.vgs_stop
    else:
        vgs_stop = v_range["vgs_stop"]

    vgs_step = args.vgs_step if is_nfet else -abs(args.vgs_step)

    # Setup paths
    simulator = args.simulator or pdk_config.get("simulator", "ngspice")
    needs_pdk_root = simulator != "vacask" or pdk_config.get("dir_name", ".") != "."
    if "PDK_ROOT" not in os.environ and needs_pdk_root:
        print("Error: PDK_ROOT environment variable is not set")
        sys.exit(1)
    if simulator == "vacask" and pdk_config.get("dir_name", ".") == ".":
        pdk_path = ""  # ptm180: paths resolved from repo root
    else:
        pdk_path = os.path.join(os.environ["PDK_ROOT"], pdk_config["dir_name"])
    ngspice_lib = os.path.join(pdk_path, pdk_config["lib_file"]) if pdk_path else pdk_config["lib_file"]
    output_dir = os.path.dirname(os.path.abspath(__file__))

    # Device map (single device). Keys must match what build_nfet_netlist /
    # build_pfet_netlist look up ("nfet3" / "pfet3").
    device_map = {device_type + "3": device}

    # Determine output filename
    if args.output:
        output_filename = args.output
    else:
        # Extract short name from device model
        short_name = device
        output_filename = f"{args.pdk}_{short_name}_lookup.pkl"

    print("=" * 60)
    print(f"{args.pdk.upper()} gm/ID Lookup Table Generator")
    print(f"Device:  {device}")
    print(f"Type:    {device_type}")
    print(f"Corner:  {args.corner}")
    print(f"L range: {length_min:.2f} - {args.length_max:.2f} um ({len(l_values)} points)")
    print(f"VSB:     {args.vsb_min:.1f} - {vsb_max:.1f} V ({len(vsb_values)} points)")
    print(f"VDS:     {vds_nominal:.1f} V")
    print(f"VGS:     {vgs_start:.1f} to {vgs_stop:.1f} V (step {abs(vgs_step):.2f} V)")
    print(f"Width:   {args.width:.1f} um")
    print(f"Temp:    {args.temp:.1f} C")
    print(f"Output:  {output_filename}")
    print("=" * 60)

    # Create generator
    gen_kwargs = dict(
        pdk_name=args.pdk,
        pdk_path=pdk_path,
        ngspice_lib=ngspice_lib,
        ngspice_bin=args.ngspice,
        device_map=device_map,
        l_values=l_values,
        w_fixed=args.width,
        vds_nominal_nfet=vds_nominal,
        vgs_start_nfet=vgs_start,
        vgs_stop_nfet=vgs_stop,
        vgs_step_nfet=vgs_step,
        vsb_values=vsb_values,
        temp_c=args.temp,
        corner=args.corner,
        output_dir=output_dir,
        vds_nominal_pfet=-v_ranges["pfet"]["vds_nominal"],
        vgs_start_pfet=v_ranges["pfet"]["vgs_start"],
        vgs_stop_pfet=v_ranges["pfet"]["vgs_stop"],
        vgs_step_pfet=v_ranges["pfet"]["vgs_step"],
    )
    if simulator == "vacask":
        # build_pfet_netlist receives vsd as a positive magnitude via
        # `vsd=abs(vds_nominal)` inside VacaskLookupGenerator.run_vgs_sweep,
        # so no per-device sign twiddling is needed here. The pkl's stored
        # VDS field stays positive for both NFET and PFET (line 266 wraps
        # the PDK's negative PFET vds_nominal through `-`), matching the
        # ngspice backend's convention so downstream tooling doesn't need
        # a vacask-specific branch.
        gen = VacaskLookupGenerator(
            vacask_bin=args.vacask_bin,
            vacask_pythonpath=args.vacask_pythonpath,
            **gen_kwargs,
        )
    else:
        gen = LookupGenerator(**gen_kwargs)

    # Run simulation
    print(f"\nSimulating {device}...")
    data = gen.run_full_sweep(
        device_type=device_type,
        device_model=device,
    )

    # Save with custom filename using pickle
    full_path = os.path.join(output_dir, output_filename)
    with open(full_path, "wb") as f:
        pickle.dump(data, f)
    print(f"  Saved {full_path}")

    # Print summary
    print(f"\nSimulation complete!")
    print(f"  Output: {full_path}")
    print(f"  L values: {len(l_values)} ({l_values[0]:.2f} to {l_values[-1]:.2f} um)")
    print(f"  VSB values: {len(vsb_values)} ({vsb_values[0]:.1f} to {vsb_values[-1]:.1f} V)")
    print(f"  VGS points: {len(data['VGS'])}")


if __name__ == "__main__":
    main()
