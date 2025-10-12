#!/usr/bin/env python3
"""
Merge multiple operator YAML files into one combined YAML.
"""

import yaml
from pathlib import Path

# List of YAML files to merge
yaml_files = [
    "vision_encoder_ops.yaml",
    "modality_projector_ops.yaml",
    "token_embedding_ops.yaml",
    "language_decoder_prefill_ops.yaml",
    "language_decoder_decode_ops.yaml",
    "lm_head_ops.yaml",
]

# Collect all operators and metadata
all_operators = {}
all_et_kernel_metadata = {}
build_features = []
custom_classes = []

for yaml_file in yaml_files:
    yaml_path = Path(yaml_file)
    if not yaml_path.exists():
        print(f"Warning: {yaml_file} not found, skipping...")
        continue

    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    # Merge operators
    if 'operators' in data:
        all_operators.update(data['operators'])

    # Merge et_kernel_metadata
    if 'et_kernel_metadata' in data:
        all_et_kernel_metadata.update(data['et_kernel_metadata'])

    print(f"Loaded {len(data.get('operators', {}))} operators from {yaml_file}")

# Create combined output
output = {
    "include_all_operators": False,
    "include_all_non_op_selectives": False,
    "build_features": build_features,
    "custom_classes": custom_classes,
    "kernel_metadata": {},
    "et_kernel_metadata": all_et_kernel_metadata,
    "operators": all_operators,
}

# Write combined YAML
output_path = Path("nanovlm_operators_combined.yaml")
with open(output_path, 'w') as f:
    yaml.safe_dump(output, f, default_flow_style=False, sort_keys=True)

print(f"\nMerged {len(all_operators)} unique operators")
print(f"Output saved to: {output_path}")
print(f"\nOperators included:")
for op in sorted(all_operators.keys()):
    print(f"  {op}")
