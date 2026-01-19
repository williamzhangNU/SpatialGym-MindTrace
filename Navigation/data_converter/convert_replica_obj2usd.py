#!/usr/bin/env python3
"""
Helper script to convert OBJ to USD using Isaac Sim's asset converter.
This script should be run using Isaac Sim's python.sh
Usage: /home/user/isaacsim/python.sh convert_replica_obj2usd.py --input <obj_file> --output <usd_file>
"""
from isaacsim import SimulationApp

# Initialize SimulationApp first (required for omni modules)
simulation_app = SimulationApp({"headless": True})

import asyncio
import omni.kit.asset_converter as converter
import sys
import os
import argparse


def progress_callback(current_step: int, total: int):
    """Show conversion progress"""
    print(f"Progress: {current_step}/{total}")


async def convert(input_asset_path, output_asset_path):
    """Convert OBJ to USD using Omni asset converter"""
    print(f"Converting: {input_asset_path} -> {output_asset_path}")
    task_manager = converter.get_instance()
    task = task_manager.create_converter_task(input_asset_path, output_asset_path, progress_callback)
    success = await task.wait_until_finished()
    if not success:
        detailed_status_code = task.get_status()
        detailed_status_error_string = task.get_error_message()
        print(f"✗ Conversion failed: {detailed_status_error_string} (Status code: {detailed_status_code})")
        return False
    else:
        print(f"✓ Conversion successful: {output_asset_path}")
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert OBJ to USD using Isaac Sim's asset converter")
    parser.add_argument("--input", type=str, required=True, help="Path to input OBJ file")
    parser.add_argument("--output", type=str, required=True, help="Path to output USD file")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"ERROR: Input file does not exist: {args.input}")
        sys.exit(1)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Run the conversion
    success = asyncio.run(convert(args.input, args.output))
    
    # Cleanup
    simulation_app.close()
    
    sys.exit(0 if success else 1)
