// Copyright 2025 D. Danopoulos, aie4ml
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <adf.h>
#include "dense_bias_relu_graph.h"
#include "dense_residual.h"
#include "buffer_location.h"
#include "parameters.h"

using namespace adf;

// A Dense fused with the Add of a residual: dense_bias_relu_graph's, each chain's last kernel also reading the
// residual's slice of its output on in2 (dense_residual.cpp).
template<typename ConfigT>
struct dense_residual_kernels : dense_buffer_kernels<ConfigT, ConfigT::ROW_BLOCKS> {
  using single = dense_residual_single<ConfigT>;
  using last = dense_residual_last<ConfigT>;
  static constexpr const char* last_source = "dense_residual.cpp";
};

template<typename ConfigT>
class dense_residual_graph : public dense_bias_relu_graph<ConfigT, dense_residual_kernels<ConfigT>> {
  using base = dense_bias_relu_graph<ConfigT, dense_residual_kernels<ConfigT>>;

public:
  input_port in2[base::CAS_NUM];

  void place_graph(int COL_START, int ROW_START)
  {
    base::place_graph(COL_START, ROW_START);
    for (int chain = 0; chain < base::CAS_NUM; ++chain) {
      const int last = chain * base::CAS_LENGTH + base::CAS_LENGTH - 1;
      pin_buffer(this->kk[last].in[3], ConfigT::IN2_BUFFER_LOCATIONS[chain], COL_START, ROW_START);
    }
  }

  dense_residual_graph()
  {
    for (int chain = 0; chain < base::CAS_NUM; ++chain) {
      const int last = chain * base::CAS_LENGTH + base::CAS_LENGTH - 1;
      connect<>(in2[chain], this->kk[last].in[3]);
      dimensions(this->kk[last].in[3]) = {dense_residual_kernels<ConfigT>::OUT_ROWS * base::OUT_FEAT_SLICE};
    }
  }
};
