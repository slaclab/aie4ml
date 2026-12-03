#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include <type_traits>
#include "parameters.h"
#include "activation_functions.hh"

using namespace adf;

// ConfigT::ACT_FN selects the Act::<FnName> alias at compile time. A plain int, not an enum
// class, per Act::'s own comment in activation_functions.hh: an enum class template parameter
// breaks aiecompiler's tracing of REGISTER_PARAMETER -- the same reason Act:: itself picks its
// method (lut/horner) with the `pick<METHOD,...>` idiom this mirrors.
template<typename T, typename = void>
struct has_out_q : std::false_type {};
template<typename T>
struct has_out_q<T, std::void_t<decltype(T::out_q)>> : std::true_type {};

template<typename ActT, typename ConfigT>
constexpr bool out_q_matches() {
    if constexpr (has_out_q<ActT>::value) return ActT::out_q == ConfigT::ACT_OUT_Q;
    else return true;  // Act::Simple (relu/linear): no out_q member
}

template<int FN, typename Q, int METHOD, int DEGREE> struct act_select;
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::relu,    Q, METHOD, DEGREE> { using type = Act::Relu<Q, METHOD, DEGREE>; };
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::tanh,    Q, METHOD, DEGREE> { using type = Act::Tanh<Q, METHOD, DEGREE>; };
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::sigmoid, Q, METHOD, DEGREE> { using type = Act::Sigmoid<Q, METHOD, DEGREE>; };
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::gelu,    Q, METHOD, DEGREE> { using type = Act::Gelu<Q, METHOD, DEGREE>; };
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::elu,     Q, METHOD, DEGREE> { using type = Act::Elu<Q, METHOD, DEGREE>; };

template<typename ConfigT>
class activation_kernel {
public:
  using data_t = typename ConfigT::data_t;
  using result_t = typename ConfigT::result_t;
  using acc_scalar_t = typename ConfigT::acc_scalar_t;
  using ActT = typename act_select<
      ConfigT::ACT_FN,
      Act::Q<data_t, ConfigT::ACT_FRAC_IN>,
      ConfigT::ACT_METHOD,
      ConfigT::ACT_DEGREE
  >::type;
  static_assert(!ActT::needs_table, "activation_kernel is the horner (table-free) path only");
  static_assert(out_q_matches<ActT, ConfigT>(), "activation family: Python out_q disagrees with Act:: out_q "
      "(vendored precision_model.py drifted from act_poly_coeffs.hh)");

  activation_kernel() = default;

  void run(input_buffer<data_t>& in_buf, output_buffer<result_t>& out_buf);

  static void registerKernelClass() {
    REGISTER_FUNCTION(activation_kernel::run);
  }
};
