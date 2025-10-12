#!/usr/bin/env python3
"""
Extract operators used by .pte files to create a custom operators YAML for ExecuTorch build.
"""

import argparse
import json
from pathlib import Path
import yaml


def extract_operators_from_pte(pte_path):
    """Extract operators from a .pte file using ExecuTorch runtime."""
    try:
        from executorch.extension.pybindings import portable_lib as exec_lib

        print(f"\nInspecting {pte_path.name}...")
        module = exec_lib._load_for_executorch(str(pte_path))

        # Get program metadata
        if hasattr(module, 'program'):
            program = module.program
            operators = set()

            # Extract operator names from execution plan
            if hasattr(program, 'execution_plan'):
                for plan in program.execution_plan:
                    if hasattr(plan, 'operators'):
                        for op in plan.operators:
                            if hasattr(op, 'name'):
                                operators.add(op.name)

            return operators
        else:
            print(f"  Could not access program metadata for {pte_path.name}")
            return set()

    except Exception as e:
        print(f"  Error inspecting {pte_path.name}: {e}")
        return set()


def extract_operators_from_flatbuffer(pte_path):
    """Extract operators directly from flatbuffer schema."""
    try:
        import flatbuffers
        from executorch.exir._serialize import _program_flatbuffer as program_fb

        print(f"\nInspecting {pte_path.name} (flatbuffer method)...")

        with open(pte_path, "rb") as f:
            buffer = bytearray(f.read())

        program = program_fb.Program.GetRootAsProgram(buffer, 0)
        operators = set()

        # Iterate through execution plans
        for i in range(program.ExecutionPlanLength()):
            plan = program.ExecutionPlan(i)

            # Get operators
            if plan.OperatorsLength() > 0:
                for j in range(plan.OperatorsLength()):
                    op = plan.Operators(j)
                    if op.Name():
                        op_name = op.Name().decode('utf-8')
                        operators.add(op_name)
                        print(f"  Found: {op_name}")

        return operators

    except Exception as e:
        print(f"  Error with flatbuffer method for {pte_path.name}: {e}")
        return set()


def main():
    parser = argparse.ArgumentParser(description="Extract operators from .pte files")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="executorch_models_quantized/executorch",
        help="Directory containing .pte files"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="nanovlm_operators.yaml",
        help="Output YAML file"
    )

    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        print(f"Error: {model_dir} does not exist")
        return

    # Find all .pte files
    pte_files = list(model_dir.glob("*.pte"))
    if not pte_files:
        print(f"No .pte files found in {model_dir}")
        return

    print(f"Found {len(pte_files)} .pte files:")
    for f in pte_files:
        print(f"  - {f.name}")

    # Extract operators from all files
    all_operators = set()

    for pte_file in pte_files:
        ops = extract_operators_from_flatbuffer(pte_file)
        all_operators.update(ops)

    if not all_operators:
        print("\nNo operators found. Trying alternative method...")
        for pte_file in pte_files:
            ops = extract_operators_from_pte(pte_file)
            all_operators.update(ops)

    # Sort operators
    sorted_operators = sorted(all_operators)

    print(f"\n\nTotal unique operators found: {len(sorted_operators)}")
    print("\nOperators:")
    for op in sorted_operators:
        print(f"  {op}")

    # Generate YAML in ExecuTorch format
    yaml_data = {
        "include_all_operators": False,
        "include_all_non_op_selectives": False,
        "build_features": [],
        "custom_classes": [],
        "kernel_metadata": {},
        "et_kernel_metadata": {},
        "operators": {}
    }

    # Add operators
    for op in sorted_operators:
        # Convert operator name to .out variant if not already
        if not op.endswith('.out') and not op.endswith('_') and '::' in op:
            # Most operators in ExecuTorch use .out variant
            # Check if it's a simple operator name
            if '.' not in op.split('::')[1]:
                op_out = f"{op}.out"
            else:
                op_out = op
        else:
            op_out = op

        yaml_data["operators"][op_out] = {
            "is_root_operator": True,
            "is_used_for_training": False,
            "include_all_overloads": False
        }
        yaml_data["et_kernel_metadata"][op_out] = ["default"]

    # Write YAML file
    output_path = Path(args.output)
    with open(output_path, 'w') as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

    print(f"\nOperator list saved to: {output_path}")
    print(f"\nNext steps:")
    print(f"1. Copy this file to ExecuTorch repo: cp {output_path} /home/bowserj/executorch/")
    print(f"2. Build ExecuTorch with selective ops:")
    print(f"   cd /home/bowserj/executorch")
    print(f"   cmake -B cmake-out -DEXECUTORCH_SELECT_OPS_LIST={output_path.name}")
    print(f"   cmake --build cmake-out -j$(nproc)")


if __name__ == "__main__":
    main()
