// Copyright 2025 D. Danopoulos, aie4ml
// SPDX-License-Identifier: Apache-2.0

// The main loops the buffer Dense kernels share: two row microtiles by two column tiles a step (dense_tile:
// dense_bias_relu.cpp, dense_residual.cpp) or four by two (block4x2_tile: dense_block4x2.cpp, dense_residual.cpp). A
// chain's last kernel writes each output microtile through its epilogue: its rows (dense_rows), or them added to a
// residual (dense_residual.cpp).
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include "dense_activation.h"

using namespace adf;

// An output microtile's rows, of type R: the accumulators at SHIFT, ReLU'd where the Dense fuses one, stored.
template<typename ConfigT, typename R = typename ConfigT::result_t>
struct dense_rows {
  using rows_t = R;

  template<typename MMUL>
  __attribute__((always_inline)) aie::vector<rows_t, MMUL::size_C> rows(const MMUL& C) const {
    auto y = C.template to_vector<rows_t>(ConfigT::SHIFT);
    if constexpr (ConfigT::USE_RELU) y = aie::max(y, rows_t(0));
    y = dense_activation<ConfigT>(y);
    return y;
  }

  template<typename MMUL>
  __attribute__((always_inline)) void store(typename ConfigT::result_t* p, const MMUL& C) const {
    aie::store_v(p, rows(C));
  }
};

template<int M, typename VT, int N>
struct row_replicator;

template<typename VT, int N>
struct row_replicator<2, VT, N> {
  static inline aie::vector<VT, 2 * N> run(const aie::vector<VT, N>& row) {
    return aie::concat(row, row);
  }
};

template<typename VT, int N>
struct row_replicator<4, VT, N> {
  static inline aie::vector<VT, 4 * N> run(const aie::vector<VT, N>& row) {
    return aie::concat(row, row, row, row);
  }
};

template<typename VT, int N>
struct row_replicator<8, VT, N> {
  static inline aie::vector<VT, 8 * N> run(const aie::vector<VT, N>& row) {
    return aie::concat(row, row, row, row, row, row, row, row);
  }
};

template<int M, typename VT, int N>
static inline aie::vector<VT, M * N>
replicate_rows(const aie::vector<VT, N>& row) {
  static_assert(M == 2 || M == 4 || M == 8, "Unsupported M; add more specializations.");
  return row_replicator<M, VT, N>::run(row);
}


enum class dense_in { bias, cascade };
enum class dense_out { store, cascade };

// Two row microtiles by two column tiles a step, over the tile's K slice.
template<typename ConfigT, dense_in IN, dense_out OUT, typename EP = dense_rows<ConfigT>>
static inline void dense_tile(const typename ConfigT::data_t* pA, const typename ConfigT::weight_t* wts,
                              const typename ConfigT::bias_t* pBias, typename ConfigT::result_t* pC,
                              input_cascade<typename ConfigT::acc_scalar_t>* inCascade,
                              output_cascade<typename ConfigT::acc_scalar_t>* outCascade, const EP& ep = EP())
{
  using data_t   = typename ConfigT::data_t;
  using weight_t = typename ConfigT::weight_t;
  using result_t = typename ConfigT::result_t;
  using bias_t   = typename ConfigT::bias_t;
  static constexpr int rowA  = ConfigT::padded_independent_extent;
  static constexpr int colA  = ConfigT::IN_FEAT_SLICE;
  static constexpr int colB  = ConfigT::OUT_FEAT_SLICE;
  static constexpr int M     = ConfigT::M;
  static constexpr int K     = ConfigT::K;
  static constexpr int N     = ConfigT::N;

  using MMUL = aie::mmul<M, K, N, data_t, weight_t, typename ConfigT::acc_scalar_t>;

  const weight_t __aie_dm_resource_a* pB = (const weight_t __aie_dm_resource_a*)wts;

  for (unsigned z = 0; z < rowA / M; z += 2) {
    result_t* __restrict pC1 = pC + (      z * (colB / N) + 0) * MMUL::size_C;
    result_t* __restrict pC2 = pC + ((z + 1) * (colB / N) + 0) * MMUL::size_C;

    for (unsigned j = 0; j < colB / N; j += 2) {
      const data_t*   __restrict pA1 = pA + (      z * (colA / K) + 0) * MMUL::size_A;
      const data_t*   __restrict pA2 = pA + ((z + 1) * (colA / K) + 0) * MMUL::size_A;
      const weight_t __aie_dm_resource_a* __restrict pB1 = pB + (0 * (colB / N) +       j) * MMUL::size_B;
      const weight_t __aie_dm_resource_a* __restrict pB2 = pB + (0 * (colB / N) + (j + 1)) * MMUL::size_B;

      MMUL C00, C01, C10, C11;
      if constexpr (IN == dense_in::cascade) {
        C00 = MMUL(readincr_v<MMUL::size_C>(inCascade));
        C01 = MMUL(readincr_v<MMUL::size_C>(inCascade));
        C10 = MMUL(readincr_v<MMUL::size_C>(inCascade));
        C11 = MMUL(readincr_v<MMUL::size_C>(inCascade));
      }

      aie::vector<data_t, MMUL::size_A> A0, A1;
      if constexpr (ConfigT::TRANSPOSE_INPUT) {
        A0 = aie::transpose(aie::load_v<MMUL::size_A>(pA1), K, M);
        A1 = aie::transpose(aie::load_v<MMUL::size_A>(pA2), K, M);
      } else {
        A0 = aie::load_v<MMUL::size_A>(pA1);
        A1 = aie::load_v<MMUL::size_A>(pA2);
      }
      pA1 += MMUL::size_A;
      pA2 += MMUL::size_A;
      aie::vector<weight_t, MMUL::size_B> B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * (colB / N);
      aie::vector<weight_t, MMUL::size_B> B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * (colB / N);

      // The first K step starts the accumulators: on the bias, from zero, or on the cascade's partial sums.
      if constexpr (IN == dense_in::bias && ConfigT::USE_BIAS) {
        auto bias_block_0 = replicate_rows<M, bias_t, N>(aie::load_v<N>(pBias + j * N));
        auto bias_block_1 = replicate_rows<M, bias_t, N>(aie::load_v<N>(pBias + (j + 1) * N));
        C00 = bias_block_0; C00.mac(A0, B0);
        C01 = bias_block_1; C01.mac(A0, B1);
        C10 = bias_block_0; C10.mac(A1, B0);
        C11 = bias_block_1; C11.mac(A1, B1);
      } else if constexpr (IN == dense_in::bias) {
        C00.mul(A0, B0);
        C01.mul(A0, B1);
        C10.mul(A1, B0);
        C11.mul(A1, B1);
      } else {
        C00.mac(A0, B0);
        C01.mac(A0, B1);
        C10.mac(A1, B0);
        C11.mac(A1, B1);
      }

      for (unsigned i = 1; i < colA / K; ++i)
        chess_prepare_for_pipelining
      {
        if constexpr (ConfigT::TRANSPOSE_INPUT) {
          A0 = aie::transpose(aie::load_v<MMUL::size_A>(pA1), K, M);
          A1 = aie::transpose(aie::load_v<MMUL::size_A>(pA2), K, M);
        } else {
          A0 = aie::load_v<MMUL::size_A>(pA1);
          A1 = aie::load_v<MMUL::size_A>(pA2);
        }
        pA1 += MMUL::size_A;
        pA2 += MMUL::size_A;
        B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * (colB / N);
        B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * (colB / N);

        C00.mac(A0, B0);
        C01.mac(A0, B1);
        C10.mac(A1, B0);
        C11.mac(A1, B1);
      }

      if constexpr (OUT == dense_out::cascade) {
        writeincr(outCascade, C00.to_accum());
        writeincr(outCascade, C01.to_accum());
        writeincr(outCascade, C10.to_accum());
        writeincr(outCascade, C11.to_accum());
      } else {
        ep.store(pC1, C00); pC1 += MMUL::size_C;
        ep.store(pC1, C01); pC1 += MMUL::size_C;
        ep.store(pC2, C10); pC2 += MMUL::size_C;
        ep.store(pC2, C11); pC2 += MMUL::size_C;
      }
    }
  }
}


// The M rows of a microtile, each the bias row.
template<int M, typename VT, int N>
static inline aie::vector<VT, M * N> block4x2_bias(const aie::vector<VT, N>& row) {
  static_assert(M == 2 || M == 4 || M == 8, "Unsupported M");
  if constexpr (M == 2) return aie::concat(row, row);
  else if constexpr (M == 4) return aie::concat(row, row, row, row);
  else return aie::concat(row, row, row, row, row, row, row, row);
}

enum class block4x2_in { bias, cascade };
enum class block4x2_out { buffer, cascade };

// One K step of the block: the four LHS microtiles of its rows and the two RHS microtiles of its columns.
template<typename ConfigT, typename MMUL>
static inline void block4x2_load(aie::vector<typename ConfigT::data_t, MMUL::size_A> (&A)[4],
                              aie::vector<typename ConfigT::weight_t, MMUL::size_B> (&W)[2],
                              const typename ConfigT::data_t* __restrict (&pa)[4],
                              const typename ConfigT::weight_t __aie_dm_resource_a* __restrict (&pb)[2])
{
  static constexpr int NB = ConfigT::OUT_FEAT_SLICE / ConfigT::N;
  for (int r = 0; r < 4; ++r) chess_unroll_loop(*) {
    if constexpr (ConfigT::TRANSPOSE_INPUT)
      A[r] = aie::transpose(aie::load_v<MMUL::size_A>(pa[r]), ConfigT::K, ConfigT::M);
    else
      A[r] = aie::load_v<MMUL::size_A>(pa[r]);
    pa[r] += MMUL::size_A;
  }
  for (int c = 0; c < 2; ++c) chess_unroll_loop(*) {
    W[c] = aie::load_v<MMUL::size_B>(pb[c]);
    pb[c] += MMUL::size_B * NB;
  }
}

// Every 4x2 block of output microtiles over this tile's K slice, row blocks outer. Its accumulators start from the
// bias or the cascade and leave as stored results or down the cascade, both in block order, row-major within.
template<typename ConfigT, block4x2_in IN, block4x2_out OUT, typename EP = dense_rows<ConfigT>>
static inline void block4x2_tile(const typename ConfigT::data_t* pA, const typename ConfigT::weight_t* pB,
                              const typename ConfigT::bias_t* pBias, typename ConfigT::result_t* pC,
                              input_cascade<typename ConfigT::acc_scalar_t>* inCascade,
                              output_cascade<typename ConfigT::acc_scalar_t>* outCascade, const EP& ep = EP())
{
  using data_t   = typename ConfigT::data_t;
  using weight_t = typename ConfigT::weight_t;
  using bias_t   = typename ConfigT::bias_t;
  using result_t = typename ConfigT::result_t;
  static constexpr int M = ConfigT::M, K = ConfigT::K, N = ConfigT::N;
  static constexpr int MB = ConfigT::padded_independent_extent / M;
  static constexpr int KS = ConfigT::IN_FEAT_SLICE / K, NB = ConfigT::OUT_FEAT_SLICE / N;
  using MMUL = aie::mmul<M, K, N, data_t, weight_t, typename ConfigT::acc_scalar_t>;
  using acc_t = aie::accum<typename ConfigT::acc_scalar_t, MMUL::size_C>;

  for (unsigned z = 0; z < MB; z += 4)
    for (unsigned j = 0; j < NB; j += 2) {
      MMUL C[4][2];
      if constexpr (IN == block4x2_in::cascade) {
        for (int r = 0; r < 4; ++r) chess_unroll_loop(*)
          for (int c = 0; c < 2; ++c) chess_unroll_loop(*)
            C[r][c] = MMUL(readincr_v<MMUL::size_C>(inCascade));
      }

      const data_t* __restrict pa[4];
      const weight_t __aie_dm_resource_a* __restrict pb[2];
      for (int r = 0; r < 4; ++r) chess_unroll_loop(*) pa[r] = pA + (z + r) * KS * MMUL::size_A;
      for (int c = 0; c < 2; ++c) chess_unroll_loop(*) pb[c] = (const weight_t __aie_dm_resource_a*)pB + (j + c) * MMUL::size_B;
      aie::vector<data_t, MMUL::size_A> A[4];
      aie::vector<weight_t, MMUL::size_B> W[2];

      // The first K step starts the accumulators: from the bias (or zero), or on the cascade's partial sums.
      block4x2_load<ConfigT, MMUL>(A, W, pa, pb);
      if constexpr (IN == block4x2_in::bias && ConfigT::USE_BIAS) {
        acc_t b[2];
        for (int c = 0; c < 2; ++c) chess_unroll_loop(*)
          b[c] = acc_t(block4x2_bias<M, bias_t, N>(aie::load_v<N>(pBias + (j + c) * N)));
        for (int r = 0; r < 4; ++r) chess_unroll_loop(*)
          for (int c = 0; c < 2; ++c) chess_unroll_loop(*) {
            C[r][c] = MMUL(b[c]);
            C[r][c].mac(A[r], W[c]);
          }
      } else {
        for (int r = 0; r < 4; ++r) chess_unroll_loop(*)
          for (int c = 0; c < 2; ++c) chess_unroll_loop(*) {
            if constexpr (IN == block4x2_in::bias) C[r][c].mul(A[r], W[c]);
            else C[r][c].mac(A[r], W[c]);
          }
      }

      for (int i = 1; i < KS; ++i)
        chess_prepare_for_pipelining
      {
        block4x2_load<ConfigT, MMUL>(A, W, pa, pb);
        for (int r = 0; r < 4; ++r) chess_unroll_loop(*)
          for (int c = 0; c < 2; ++c) chess_unroll_loop(*)
            C[r][c].mac(A[r], W[c]);
      }

      for (int r = 0; r < 4; ++r) chess_unroll_loop(*) {
        result_t* __restrict pc = pC + ((z + r) * NB + j) * MMUL::size_C;
        for (int c = 0; c < 2; ++c) chess_unroll_loop(*) {
          if constexpr (OUT == block4x2_out::cascade) {
            writeincr(outCascade, C[r][c].to_accum());
          } else {
            ep.store(pc, C[r][c]);
            pc += MMUL::size_C;
          }
        }
      }
    }
}
