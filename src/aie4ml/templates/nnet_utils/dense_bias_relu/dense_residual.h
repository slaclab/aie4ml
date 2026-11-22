// Copyright 2025 D. Danopoulos, aie4ml
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include "parameters.h"

using namespace adf;

// The kernels writing a chain's output when the Dense fuses the Add of a residual (dense_residual.cpp): a chain of
// one, or its last kernel. The residual arrives as the output leaves, in its microtiles.
template<typename ConfigT>
class dense_residual_base {
public:
  using data_t       = typename ConfigT::data_t;
  using weight_t     = typename ConfigT::weight_t;
  using result_t     = typename ConfigT::result_t;
  using residual_t   = typename ConfigT::residual_t;
  using bias_t       = typename ConfigT::bias_t;
  using acc_scalar_t = typename ConfigT::acc_scalar_t;

  dense_residual_base();
};

template<typename ConfigT>
class dense_residual_single : public dense_residual_base<ConfigT> {
public:
  using base = dense_residual_base<ConfigT>;
  using typename base::data_t, typename base::weight_t, typename base::result_t, typename base::residual_t,
      typename base::bias_t;

  void run(input_buffer<data_t>& ifm,
           const weight_t (&wts)[ConfigT::IN_FEAT_SLICE * ConfigT::OUT_FEAT_SLICE],
           const bias_t (&bias)[ConfigT::OUT_FEAT_SLICE],
           input_buffer<residual_t>& residual,
           output_buffer<result_t>& ofm);

  static void registerKernelClass() { REGISTER_FUNCTION(dense_residual_single::run); }
};

template<typename ConfigT>
class dense_residual_last : public dense_residual_base<ConfigT> {
public:
  using base = dense_residual_base<ConfigT>;
  using typename base::data_t, typename base::weight_t, typename base::result_t, typename base::residual_t,
      typename base::acc_scalar_t;

  void run(input_buffer<data_t>& ifm,
           const weight_t (&wts)[ConfigT::IN_FEAT_SLICE * ConfigT::OUT_FEAT_SLICE],
           input_cascade<acc_scalar_t>* inCascade,
           input_buffer<residual_t>& residual,
           output_buffer<result_t>& ofm);

  static void registerKernelClass() { REGISTER_FUNCTION(dense_residual_last::run); }
};
