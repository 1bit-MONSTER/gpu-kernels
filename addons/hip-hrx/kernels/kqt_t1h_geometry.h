// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

// Geometry of the one-token ternary kernels with an f16 activation (kqt1h_*, kernels/kqt_tern1_f16.h): rows per
// wave and waves per workgroup, for the plain projection (MM) and the gate/up pair (SW), and the two LDS size
// classes (largest K a symbol takes). The kernel file, the matcher (dispatch-hip-kquant-tokens.cpp) and the bench
// (tools/kquant-tokens-bench.cpp) take it from here: the grid a caller launches has to match the geometry the
// kernel was compiled with.
#ifndef KQT1H_GEOMETRY_H
#define KQT1H_GEOMETRY_H
#ifndef KQT1H_MM_RPW
#define KQT1H_MM_RPW 2
#endif
#ifndef KQT1H_MM_WAVES
#define KQT1H_MM_WAVES 8
#endif
#ifndef KQT1H_SW_RPW
#define KQT1H_SW_RPW 1
#endif
#ifndef KQT1H_SW_WAVES
#define KQT1H_SW_WAVES 8
#endif
// LDS classes: kqt1h_* take K <= 8192 (16 KiB of f16 activation), kqt1h_*_k20 K <= 20480 (40 KiB).
#define KQT1H_KMAX_S 8192
#define KQT1H_KMAX_L 20480
// Grid cap: at most this many workgroups; each loops over ceil(blocks / cap) row blocks with a grid stride, so the
// activation is converted into LDS once per workgroup instead of once per 16 rows. Interleaved bench x3 on the
// Bonsai PQ2_0 shapes (performance mode, us, uncapped -> cap 60): attn_qkv 75.6 -> 73.7, ssm_out 23.8 -> 21.7,
// swiglu 226.1 -> 221.8, ffn_down 115.8 -> 115.8 (caps 120 / 240: swiglu 227.8 / 227.6).
#ifndef KQT1H_GRID_CAP
#define KQT1H_GRID_CAP 60
#endif
// Weight ring depth (steps of 1024 values in flight): K must be a multiple of 1024 and at least DEPTH * 1024.
#ifndef KQT1H_DEPTH
#define KQT1H_DEPTH 5
#endif
#endif  // KQT1H_GEOMETRY_H
