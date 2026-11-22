// Copyright 2025 D. Danopoulos, aie4ml
// SPDX-License-Identifier: Apache-2.0

// A Dense fused with the Add of a residual: its rows, rounded as the Dense rounds them, added to the residual's as
// elementwise_add.cpp adds them -- the coarser operand shifted onto the finer one's fixed point, the sum rounded at
// SUM_SHIFT -- in the main loop of dense_bias_relu.cpp or dense_block4x2.cpp (dense_core.h).

#include "dense_residual.h"
#include "dense_core.h"
using namespace adf;

template<typename ConfigT>
dense_residual_base<ConfigT>::dense_residual_base() {
  aie::set_rounding(ConfigT::ROUNDING);
  aie::set_saturation(ConfigT::SATURATION);
  static_assert(ConfigT::ROW_BLOCKS == 2 || ConfigT::ROW_BLOCKS == 4, "a residual adds to dense_tile's or block4x2_tile's rows");
}

// An output microtile: its rows plus the residual's, read where the output is written.
template<typename ConfigT>
struct dense_residual_rows {
  const typename ConfigT::residual_t* residual;
  const typename ConfigT::result_t* out;

  template<typename MMUL>
  __attribute__((always_inline)) void store(typename ConfigT::result_t* p, const MMUL& C) const {
    using acc_scalar_t = typename ConfigT::acc_scalar_t;
    const auto y = dense_rows<ConfigT, typename ConfigT::rows_t>().rows(C);
    const auto x = aie::load_v<MMUL::size_C>(residual + (p - out));
    aie::accum<acc_scalar_t, MMUL::size_C> sum;
    if constexpr (ConfigT::RESIDUAL_SHIFT == 0)
      sum = aie::add(aie::from_vector<acc_scalar_t>(y, ConfigT::ROWS_SHIFT), x);
    else
      sum = aie::add(aie::from_vector<acc_scalar_t>(x, ConfigT::RESIDUAL_SHIFT), y);
    aie::store_v(p, sum.template to_vector<typename ConfigT::result_t>(ConfigT::SUM_SHIFT));
  }
};

template<typename ConfigT>
void dense_residual_single<ConfigT>::run(input_buffer<data_t>& ifm,
                                         const weight_t (&wts)[ConfigT::IN_FEAT_SLICE * ConfigT::OUT_FEAT_SLICE],
                                         const bias_t (&bias)[ConfigT::OUT_FEAT_SLICE],
                                         input_buffer<residual_t>& residual,
                                         output_buffer<result_t>& ofm)
{
  const dense_residual_rows<ConfigT> ep{residual.data(), ofm.data()};
  if constexpr (ConfigT::ROW_BLOCKS == 4)
    block4x2_tile<ConfigT, block4x2_in::bias, block4x2_out::buffer>(ifm.data(), wts, bias, ofm.data(), nullptr, nullptr, ep);
  else
    dense_tile<ConfigT, dense_in::bias, dense_out::store>(ifm.data(), wts, bias, ofm.data(), nullptr, nullptr, ep);
}

template<typename ConfigT>
void dense_residual_last<ConfigT>::run(input_buffer<data_t>& ifm,
                                       const weight_t (&wts)[ConfigT::IN_FEAT_SLICE * ConfigT::OUT_FEAT_SLICE],
                                       input_cascade<acc_scalar_t>* inCascade,
                                       input_buffer<residual_t>& residual,
                                       output_buffer<result_t>& ofm)
{
  const dense_residual_rows<ConfigT> ep{residual.data(), ofm.data()};
  if constexpr (ConfigT::ROW_BLOCKS == 4)
    block4x2_tile<ConfigT, block4x2_in::cascade, block4x2_out::buffer>(ifm.data(), wts, nullptr, ofm.data(), inCascade, nullptr, ep);
  else
    dense_tile<ConfigT, dense_in::cascade, dense_out::store>(ifm.data(), wts, nullptr, ofm.data(), inCascade, nullptr, ep);
}
