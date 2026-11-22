// Copyright 2025 D. Danopoulos, aie4ml
// SPDX-License-Identifier: Apache-2.0

// dense_bias_relu.cpp with four row microtiles per step instead of two, for AIE-MLv2: its eight accumulator registers
// hold the 4x2 block of 8x8 int32 microtiles, so each block's fixed cost (pipeline fill and drain, bias, stores) is
// paid once per eight output microtiles instead of four. AIE-ML spills at four rows.

#include "dense_block4x2.h"
#include "dense_core.h"
using namespace adf;

template<typename ConfigT>
dense_block4x2_base<ConfigT>::dense_block4x2_base() {
  aie::set_rounding(ConfigT::ROUNDING);
  aie::set_saturation(ConfigT::SATURATION);

  static_assert(
        ConfigT::OUT_FEAT_SLICE * ConfigT::IN_FEAT_SLICE * sizeof(weight_t) <= ConfigT::BANK_BYTES,
        "Weight size per tile must not exceed one device memory bank");
  static_assert(
        ConfigT::IN_FEAT_SLICE % (2 * ConfigT::N) == 0,
        "IN_FEAT_SLICE must be divisible by 2*K");
  static_assert(
        ConfigT::OUT_FEAT_SLICE % (2 * ConfigT::N) == 0,
        "OUT_FEAT_SLICE must be divisible by 2*N");
  static_assert(
        ConfigT::padded_independent_extent % (4 * ConfigT::M) == 0,
        "padded_independent_extent must be divisible by 4*M");
  static_assert(
        ConfigT::padded_IN_FEAT == ConfigT::IN_FEAT_SLICE * ConfigT::CAS_LENGTH,
        "padded_IN_FEAT must equal IN_FEAT_SLICE * CAS_LENGTH");
  static_assert(
        ConfigT::PARALLELISM_CONTRACT_OUTER
            ? (ConfigT::padded_OUT_FEAT == ConfigT::OUT_FEAT_SLICE)
            : (ConfigT::padded_OUT_FEAT == ConfigT::OUT_FEAT_SLICE * ConfigT::CAS_NUM),
        "padded_OUT_FEAT must equal OUT_FEAT_SLICE * CAS_NUM ('inner') or OUT_FEAT_SLICE ('outer')");
}

template<typename ConfigT>
void dense_block4x2_single<ConfigT>::run(input_buffer<data_t>& ifm,
                                      const weight_t (&wts)[ConfigT::IN_FEAT_SLICE * ConfigT::OUT_FEAT_SLICE],
                                      const bias_t (&bias)[ConfigT::OUT_FEAT_SLICE],
                                      output_buffer<result_t>& ofm)
{
  block4x2_tile<ConfigT, block4x2_in::bias, block4x2_out::buffer>(ifm.data(), wts, bias, ofm.data(), nullptr, nullptr);
}

template<typename ConfigT>
void dense_block4x2_first<ConfigT>::run(input_buffer<data_t>& ifm,
                                     const weight_t (&wts)[ConfigT::IN_FEAT_SLICE * ConfigT::OUT_FEAT_SLICE],
                                     const bias_t (&bias)[ConfigT::OUT_FEAT_SLICE],
                                     output_cascade<acc_scalar_t>* outCascade)
{
  block4x2_tile<ConfigT, block4x2_in::bias, block4x2_out::cascade>(ifm.data(), wts, bias, nullptr, nullptr, outCascade);
}

template<typename ConfigT>
void dense_block4x2_middle<ConfigT>::run(input_buffer<data_t>& ifm,
                                      const weight_t (&wts)[ConfigT::IN_FEAT_SLICE * ConfigT::OUT_FEAT_SLICE],
                                      input_cascade<acc_scalar_t>* inCascade,
                                      output_cascade<acc_scalar_t>* outCascade)
{
  block4x2_tile<ConfigT, block4x2_in::cascade, block4x2_out::cascade>(ifm.data(), wts, nullptr, nullptr, inCascade, outCascade);
}

template<typename ConfigT>
void dense_block4x2_last<ConfigT>::run(input_buffer<data_t>& ifm,
                                    const weight_t (&wts)[ConfigT::IN_FEAT_SLICE * ConfigT::OUT_FEAT_SLICE],
                                    input_cascade<acc_scalar_t>* inCascade,
                                    output_buffer<result_t>& ofm)
{
  block4x2_tile<ConfigT, block4x2_in::cascade, block4x2_out::buffer>(ifm.data(), wts, nullptr, ofm.data(), inCascade, nullptr);
}
