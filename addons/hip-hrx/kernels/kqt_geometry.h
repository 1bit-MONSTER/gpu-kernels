// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

// Production geometry of the kqt token kernels in kernels/kquant_tokens_q8.hip: rows per wave, waves per
// workgroup, blocks per lane per step, for the plain projection (MM) and for the gate/up pair (SW).
//
// The kernel file, the matcher (dispatch-hip-kquant-tokens.cpp) and the bench (tools/kquant-tokens-bench.cpp)
// all take the geometry from here, because the grid a caller launches has to match the geometry the kernel
// was compiled with: a silent disagreement reads and writes rows outside the tensor (one did, and faulted
// the device, 2026-10-21). A sweep variant passes an explicit r/w/u triple instead, which renames its
// symbols _r<RPW>w<WAVES>u<U>, and the bench refuses a code object whose symbol does not name one.
#define KQT_MM_RPW 2
#define KQT_MM_WAVES 8
#define KQT_MM_BLOCKS 1
#define KQT_SW_RPW 1
#define KQT_SW_WAVES 8
#define KQT_SW_BLOCKS 1
