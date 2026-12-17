#pragma once
#include <type_traits>
#include "activation_functions.hh"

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

// The Act:: format of the kernel's input: Q<T, FRAC> for an integer tensor, the bare type for a float one
// (float on AIE, bfloat16 on AIE-ML -- a float value carries its own scale, there is no frac).
template<typename T, int FRAC, bool FLOAT> struct act_format { using type = Act::Q<T, FRAC>; };
template<typename T, int FRAC> struct act_format<T, FRAC, true> { using type = T; };

template<int FN, typename Q, int METHOD, int DEGREE> struct act_select;
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::relu,    Q, METHOD, DEGREE> { using type = Act::Relu<Q, METHOD, DEGREE>; };
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::tanh,    Q, METHOD, DEGREE> { using type = Act::Tanh<Q, METHOD, DEGREE>; };
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::sigmoid, Q, METHOD, DEGREE> { using type = Act::Sigmoid<Q, METHOD, DEGREE>; };
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::gelu,    Q, METHOD, DEGREE> { using type = Act::Gelu<Q, METHOD, DEGREE>; };
template<typename Q, int METHOD, int DEGREE> struct act_select<Act::elu,     Q, METHOD, DEGREE> { using type = Act::Elu<Q, METHOD, DEGREE>; };
