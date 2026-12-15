# PPU block-FP8 mainloop ownership

The AIU block-FP8 GEMM execution loop lives in
`deep_gemm/include/deep_gemm/impls/fp8_gemm_mainloop.cuh`. DeepGEMM selects
the loop-unroll policy in `fp8_gemm.cuh` alongside the kernel's static geometry.
ACTLIZE remains an unmodified submodule and supplies the existing collective's
layouts, shared storage, load descriptors, copy atoms, MMA atoms and scale
promotion helper.

The execution loop is adapted from ACTLIZE commit
`d00fa98b656810ed49bd1db92d17f6ceb1523f87`, with its original license retained.
Its public collective entry point has no loop-unroll policy hook. Owning the
execution loop here permits operator-specific scheduling without overriding
third-party macros, patching dependency files, or modifying the dependency's
public template signature. All supported tiles use the same loop body;
the unroll factor is a compile-time policy, rather than a separate copied
implementation for each workload.

K128 scale promotion, FP32 accumulation order, pipeline phases, producer roles
and warp barriers remain unchanged. The long-K O projection with N4096/K32768
selects unroll factor two for the 128×128×128 five-stage tile and the
128×256×128 four-stage tile. Other configurations retain factor one. N/K
constant specialization is independent of this ownership boundary.

When updating ACTLIZE, check the reused collective's layout, descriptor and
storage contracts. Validate changed-input CUDA Graph replay and exact output
bytes across representative M values before comparing operator and complete
model timings.
