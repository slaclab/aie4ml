#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include <type_traits>
#include "parameters.h"
#include "activation_functions.hh"
#include "act_select.hh"

using namespace adf;


template<typename ConfigT>
class activation_kernel {
public:
  using data_t = typename ConfigT::data_t;
  using result_t = typename ConfigT::result_t;
  using acc_scalar_t = typename ConfigT::acc_scalar_t;
  // ACT_WIDE: an int8 tensor is computed through the int16 core (see run()), the Act:: type is int16 at frac + 8.
  static constexpr bool wide = ConfigT::ACT_WIDE != 0;
  using act_t = std::conditional_t<wide, int16, data_t>;
  // ACT_FLOAT: float32 (AIE, native fp32 Horner) or bfloat16 (AIE-ML, Act:: routes it through
  // Cast<Q<int16, f>, bfloat16>); the value goes in and comes out as the float type, with no shift.
  static constexpr bool is_float = ConfigT::ACT_FLOAT != 0;
  using ActT = typename act_select<
      ConfigT::ACT_FN,
      typename act_format<act_t, ConfigT::ACT_FRAC_IN, is_float>::type,
      ConfigT::ACT_METHOD,
      ConfigT::ACT_DEGREE
  >::type;
  static_assert(!ActT::needs_table, "activation_kernel is the horner (table-free) path only");
  static_assert(!is_float || std::is_same_v<data_t, result_t>, "a float activation writes its input's float type");
  // a native float Poly_Eval still computes an integer out_q, which means nothing for a float output
  static_assert(is_float || out_q_matches<ActT, ConfigT>(), "activation family: Python out_q disagrees with Act:: out_q "
      "(vendored precision_model.py drifted from act_poly_coeffs.hh)");

  activation_kernel() = default;

  void run(input_buffer<data_t>& in_buf, output_buffer<result_t>& out_buf);

  static void registerKernelClass() {
    REGISTER_FUNCTION(activation_kernel::run);
  }
};
