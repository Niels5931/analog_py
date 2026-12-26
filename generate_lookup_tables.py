#!/usr/bin/env python3
"""
Generate gm/ID lookup tables for sky130A/gf180mcuA devices.

Usage:
    python generate_lookup_tables.py --device nfet3_lvt
    python generate_lookup_tables.py --device pfet3_lvt --length-min 0.35 --length-max 10 --length-incr 0.25
    python generate_lookup_tables.py --device nfet_03v3 --pdk gf180
    python generate_lookup_tables.py --device nfet3_lvt --corner all --temp all

Device names: shorthand (nfet/nfet3/pfet/pfet3), flavor shorthand (nfet_lvt,
pfet3_hvt, ...), xschem symbol names (nfet3_01v8_lvt), or the full PDK model
name (sky130_fd_pr__nfet_01v8_lvt). See generate_lookup.resolve_device.
"""

import argparse
import os
import pickle
import re
import sys

import numpy as np

from generate_lookup import DEFAULT_TEMPS, LookupGenerator, get_pdk_config, resolve_device, temp_label


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate gm/ID lookup tables for sky130A/gf180mcuA devices"
    )
    parser.add_argument(
        "--pdk",
        type=str,
        choices=["sky130", "gf180"],
        default="sky130",
        help="PDK to use (default: sky130)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device name: shorthand (nfet/nfet3/pfet/pfet3), flavor shorthand (nfet_lvt, "
        "pfet3_hvt, ...), or full model name (default: PDK's default nfet)",
    )
    parser.add_argument(
        "--corner",
        type=str,
        default="tt",
        help="Process corner (default: tt), or 'all' for every corner the PDK defines",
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
        type=str,
        default="27.0",
        help="Temperature in C (default: 27.0), or 'all' for the standard set -40/25/60/80",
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
        "--jobs",
        "-j",
        type=int,
        default=None,
        help="Parallel ngspice sweeps within the table (default: all CPU cores; 1 = sequential)",
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    # Get PDK configuration
    pdk_config = get_pdk_config(args.pdk)

    # Determine device
    try:
        if args.device is None:
            # Use default device from PDK config
            device, device_type = resolve_device("nfet3", args.pdk)
        else:
            device, device_type = resolve_device(args.device, args.pdk)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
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
    # NOTE: abs() - for pfet vds_nominal is negative, but a positive VSB
    # (source above the grounded body) is what reverse-biases the junction.
    if args.vsb_num_points < 1:
        print("Error: --vsb-num-points must be at least 1")
        sys.exit(1)
    vsb_max = args.vsb_max if args.vsb_max is not None else abs(v_range["vds_nominal"])
    if args.vsb_min == vsb_max:
        # Flat range: a single VSB point, not N duplicates of the same bias
        vsb_values = np.array([args.vsb_min])
    else:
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
    if "PDK_ROOT" not in os.environ:
        print("Error: PDK_ROOT environment variable is not set")
        sys.exit(1)
    pdk_path = os.path.join(os.environ["PDK_ROOT"], pdk_config["dir_name"])
    ngspice_lib = os.path.join(pdk_path, pdk_config["lib_file"])
    output_dir = os.path.dirname(os.path.abspath(__file__))

    # Device map (single device)
    device_map = {device_type: device}

    # Short device name for output filenames (strip the PDK's model-name
    # prefix so we don't get sky130_sky130_fd_pr__pfet_01v8)
    short_name = re.sub(rf"^{args.pdk}_fd_(?:pr__)?", "", device)

    # Corners/temperatures to cover ('all' -> every corner / the standard temp set)
    corners = list(pdk_config["corner_map"]) if args.corner == "all" else [args.corner]
    temps = list(DEFAULT_TEMPS) if args.temp == "all" else [float(args.temp)]
    multi = len(corners) * len(temps) > 1
    if args.output and multi:
        print("Error: --output cannot be combined with --corner/--temp 'all' - "
              "filenames are auto-generated per condition "
              "({pdk}_{device}_{corner}_{temp}_lookup.pkl)")
        sys.exit(1)
    if multi:
        print(f"Generating {len(corners)} corner(s) x {len(temps)} temperature(s) = "
              f"{len(corners) * len(temps)} table(s)")

    for corner in corners:
        for temp_c in temps:
            if args.output:
                output_filename = args.output
            elif multi or corner != "tt" or temp_c != 27.0:
                output_filename = (f"{args.pdk}_{short_name}_{corner}_"
                                   f"{temp_label(temp_c)}_lookup.pkl")
            else:
                output_filename = f"{args.pdk}_{short_name}_lookup.pkl"

            print("=" * 60)
            print(f"{args.pdk.upper()} gm/ID Lookup Table Generator")
            print(f"Device:  {device}")
            print(f"Type:    {device_type}")
            print(f"Corner:  {corner}")
            print(f"L range: {length_min:.2f} - {args.length_max:.2f} um ({len(l_values)} points)")
            print(f"VSB:     {args.vsb_min:.1f} - {vsb_max:.1f} V ({len(vsb_values)} points)")
            print(f"VDS:     {vds_nominal:.1f} V")
            print(f"VGS:     {vgs_start:.1f} to {vgs_stop:.1f} V (step {abs(vgs_step):.2f} V)")
            print(f"Width:   {args.width:.1f} um")
            print(f"Temp:    {temp_c:.1f} C")
            print(f"Output:  {output_filename}")
            print("=" * 60)

            # Create generator
            if is_nfet:
                gen = LookupGenerator(
                    pdk_name=args.pdk,
                    pdk_path=pdk_path,
                    ngspice_lib=ngspice_lib,
                    ngspice_bin=args.ngspice,
                    device_map=device_map,
                    l_values=l_values,
                    w_fixed=args.width,
                    vds_nominal_nfet=vds_nominal,
                    vds_nominal_pfet=-v_ranges["pfet"]["vds_nominal"],
                    vgs_start_nfet=vgs_start,
                    vgs_stop_nfet=vgs_stop,
                    vgs_step_nfet=vgs_step,
                    vgs_start_pfet=v_ranges["pfet"]["vgs_start"],
                    vgs_stop_pfet=v_ranges["pfet"]["vgs_stop"],
                    vgs_step_pfet=v_ranges["pfet"]["vgs_step"],
                    vsb_values=vsb_values,
                    temp_c=temp_c,
                    corner=corner,
                    output_dir=output_dir,
                    max_workers=args.jobs,
                )
            else:
                gen = LookupGenerator(
                    pdk_name=args.pdk,
                    pdk_path=pdk_path,
                    ngspice_lib=ngspice_lib,
                    ngspice_bin=args.ngspice,
                    device_map=device_map,
                    l_values=l_values,
                    w_fixed=args.width,
                    vds_nominal_nfet=v_ranges["nfet"]["vds_nominal"],
                    vds_nominal_pfet=vds_nominal,
                    vgs_start_nfet=v_ranges["nfet"]["vgs_start"],
                    vgs_stop_nfet=v_ranges["nfet"]["vgs_stop"],
                    vgs_step_nfet=v_ranges["nfet"]["vgs_step"],
                    vgs_start_pfet=vgs_start,
                    vgs_stop_pfet=vgs_stop,
                    vgs_step_pfet=vgs_step,
                    vsb_values=vsb_values,
                    temp_c=temp_c,
                    corner=corner,
                    output_dir=output_dir,
                    max_workers=args.jobs,
                )

            # Run simulation
            print(f"\nSimulating {device}...")
            try:
                data = gen.run_full_sweep(
                    device_type=device_type,
                    device_model=device,
                )
            except RuntimeError as e:
                print(f"Error: {e}")
                sys.exit(1)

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
