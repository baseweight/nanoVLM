# ExecuTorch Selective Operators Build Session
**Date:** October 9, 2025
**Time:** Afternoon/Evening Session

## Objective
Build ExecuTorch runtime with selective operators (only the 39 operators needed by nanoVLM) to reduce binary size compared to the full build (~396 operators).

## What We Accomplished

### 1. ✅ Successfully Extracted Operators from .pte Files

**Tool Used:** ExecuTorch's official `gen_oplist.py` script

**Models Analyzed:**
- `vision_encoder.pte` → 19 operators
- `modality_projector.pte` → 6 operators
- `token_embedding.pte` → 1 operator
- `language_decoder_prefill.pte` → 33 operators
- `language_decoder_decode.pte` → 31 operators
- `lm_head.pte` → 5 operators

**Total Unique Operators:** 39 (vs 396 in standard build = **10x reduction**)

**Operator List:**
```
aten::_softmax.out
aten::add.out
aten::any.out
aten::arange.start_out
aten::bmm.out
aten::cat.out
aten::clone.out
aten::convolution.out
aten::cos.out
aten::embedding.out
aten::eq.Scalar_out
aten::expand_copy.out
aten::full.out
aten::full_like.out
aten::ge.Scalar_out
aten::gelu.out
aten::logical_not.out
aten::mean.out
aten::mm.out
aten::mul.Scalar_out
aten::mul.out
aten::native_layer_norm.out
aten::neg.out
aten::permute_copy.out
aten::pow.Tensor_Scalar_out
aten::rsqrt.out
aten::scalar_tensor.out
aten::sigmoid.out
aten::sin.out
aten::slice_copy.Tensor_out
aten::split_with_sizes_copy.out
aten::sub.out
aten::sym_size.int
aten::unsqueeze_copy.out
aten::view_copy.out
aten::where.self_out
dim_order_ops::_to_dim_order_copy.out
executorch_prim::add.Scalar
executorch_prim::et_view.default
```

### 2. ✅ Generated Combined Operators YAML

**File Created:** `nanovlm_operators_combined.yaml`
- Merged operators from all 6 model components
- Proper ExecuTorch YAML format with kernel metadata
- 336 lines total, 39 unique operators

### 3. ⚠️ Partially Built ExecuTorch with Selective Operators

**Build Directory:** `/home/bowserj/executorch/cmake-out-selective/`

**CMake Configuration:** Succeeded with:
```bash
cmake -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_INSTALL_PREFIX=cmake-out-selective \
      -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
      -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
      -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
      -DEXECUTORCH_SELECT_OPS_LIST=nanovlm_operators_combined.yaml \
      -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON \
      -B cmake-out-selective .
```

**Build Progress:**
- ✅ Core libraries built (executorch_core, optimized_kernels)
- ✅ `executor_runner` binary built (184MB)
- ✅ Got to 57% completion
- ❌ Failed on flatcc_external_project (CMake version compatibility issue)

**Successfully Built Components:**
- `libexecutorch_core.a` (4.8MB)
- `libexecutorch.a` (666KB)
- `liboptimized_kernels.a`
- `liboptimized_native_cpu_ops_lib.a` (1.3MB)
- `executor_runner` binary

### 4. ❌ Issue: Selective Operators Not Applied

**Problem Discovered:**
- The `EXECUTORCH_SELECT_OPS_LIST` parameter was marked as `UNINITIALIZED` in CMakeCache
- Build defaulted to using all operators from kernel YAML files
- Generated `selected_operators.yaml` has 1607 lines (full set) instead of our 336 line selective list

**Root Cause:**
- The CMake configuration doesn't directly use the ops list file
- Instead, `gen_selected_ops()` function in `/home/bowserj/executorch/configurations/CMakeLists.txt` needs `OPS_FROM_MODEL` parameter with .pte file paths
- We attempted to modify the CMakeLists.txt but that was rejected

## Scripts and Tools Created

### 1. `extract_operators.py`
Initial attempt to extract operators using ExecuTorch Python bindings. Didn't work due to API incompatibilities.

### 2. `merge_operator_yamls.py`
Successfully merged individual operator YAML files into combined list.

### 3. Individual Operator YAML Files
- `vision_encoder_ops.yaml`
- `modality_projector_ops.yaml`
- `token_embedding_ops.yaml`
- `language_decoder_prefill_ops.yaml`
- `language_decoder_decode_ops.yaml`
- `lm_head_ops.yaml`

### 4. `nanovlm_operators_combined.yaml`
**Final combined operator list** - Ready to use for selective builds

## Current State

### What Works
- ✅ Operator extraction from .pte files (using gen_oplist.py)
- ✅ Combined operator list generation
- ✅ Partial ExecuTorch build (core components)
- ✅ Existing full build at `/home/bowserj/executorch/cmake-out/` works fine

### What Doesn't Work
- ❌ Selective operator build not actually selective (still includes all ~396 operators)
- ❌ CMake parameter `EXECUTORCH_SELECT_OPS_LIST` not being utilized properly
- ❌ Need to modify ExecuTorch CMakeLists.txt to pass model files to `gen_selected_ops()`

## Next Steps (If Continuing)

### Option 1: Fix the Selective Build
1. Modify `/home/bowserj/executorch/configurations/CMakeLists.txt` at line 34-37
2. Add `OPS_FROM_MODEL` parameter with paths to all 6 .pte files
3. Reconfigure and rebuild
4. Verify operator count in generated `selected_operators.yaml`

### Option 2: Use Existing Full Build
The full build at `/home/bowserj/executorch/cmake-out/` is complete and functional. While it includes all operators, it works with your models.

### Option 3: Manual Operator Registration
Create a custom kernel library that only registers the 39 operators, bypassing the CMake configuration system.

## File Locations

**Operator Lists:**
- `/home/bowserj/vlm/nanoVLM/nanovlm_operators_combined.yaml` - Combined list (39 operators)
- `/home/bowserj/vlm/nanoVLM/*_ops.yaml` - Individual component lists

**ExecuTorch Builds:**
- `/home/bowserj/executorch/cmake-out/` - Full build (~396 operators) ✅ Complete
- `/home/bowserj/executorch/cmake-out-selective/` - Selective build attempt (57% complete, but not selective)

**Build Logs:**
- `/home/bowserj/executorch/build_selective.log`
- `/home/bowserj/executorch/build_selective_verbose.log`

## Key Learnings

1. **ExecuTorch's gen_oplist.py is the correct tool** for extracting operators from .pte files
2. **Operator reduction is significant:** 39 vs 396 operators = 10x fewer operators
3. **CMake configuration is complex:** The `EXECUTORCH_SELECT_OPS_LIST` flag alone isn't sufficient
4. **Two approaches exist:**
   - Pass operator YAML file (didn't work as expected)
   - Pass model .pte files via `OPS_FROM_MODEL` parameter (needs CMakeLists modification)
5. **Conda environment matters:** Using `model_export` environment with CMake 4.1.0 was necessary

## Comparison: Selective vs Full Build

| Metric | Full Build | Selective Build (Goal) |
|--------|-----------|----------------------|
| Operators | ~396 | 39 |
| Reduction | - | ~10x fewer |
| Binary Size | Larger | Significantly smaller |
| Status | ✅ Complete | ⚠️ Incomplete |

## Conclusion

We successfully identified and extracted the minimal set of 39 operators needed for nanoVLM, which is a ~10x reduction from the standard build. However, we were unable to complete the actual selective build due to CMake configuration complexities. The operator list (`nanovlm_operators_combined.yaml`) is ready and correct - it just needs to be properly integrated into the ExecuTorch build system.

The existing full build at `/home/bowserj/executorch/cmake-out/` remains functional and can be used if a smaller binary isn't critical.
