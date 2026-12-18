#pragma once
#include <aie_api/aie.hpp>
#if !defined(__AIE_ARCH__) || __AIE_ARCH__ == 10 || __AIE_ARCH__ == 20
#define DENSE_HAS_ACTIVATION 1
#include "../activation/act_select.hh"
#include "../activation/activation_impl.hh"
#else
#define DENSE_HAS_ACTIVATION 0  // the Act:: headers define AIE (10) and AIE-ML (20) only
#endif

// A Horner activation fused into a Dense epilogue. y holds the rows at ACT_FRAC_IN, narrowed in the Dense's own
// rounding mode; the activation runs in its own modes (symmetric_inf, saturate) and narrows by ACT_SHIFT, then the
// Dense's modes come back for its next accumulator -- the same arithmetic as a Dense kernel then an activation kernel.
template<typename ConfigT, typename T, unsigned N>
__attribute__((always_inline)) inline aie::vector<T, N> dense_activation(const aie::vector<T, N>& y) {
  if constexpr (ConfigT::USE_ACT) {
#if DENSE_HAS_ACTIVATION
    // ACT_WIDE: int8 rows run through the int16 core at frac + 8 (widen below), as the standalone kernel does.
    using act_t = std::conditional_t<ConfigT::ACT_WIDE, int16, T>;
    using ActT = typename act_select<ConfigT::ACT_FN, Act::Q<act_t, ConfigT::ACT_FRAC_IN>, ConfigT::ACT_METHOD,
                                     ConfigT::ACT_DEGREE>::type;
    static_assert(!ActT::needs_table, "a fused activation is the horner (table-free) path only");
    static_assert(out_q_matches<ActT, ConfigT>(), "fused activation: Python out_q disagrees with Act:: out_q");
    Act::set_modes<ActT>();
    aie::vector<act_t, N> x;
    if constexpr (ConfigT::ACT_WIDE)
      x = aie::to_vector<int16>(aie::from_vector<typename ConfigT::act_acc_t>(y.unpack(), 8), 0);
    else
      x = y;
    const auto a = Act::apply<ActT>(x);
    const auto out = aie::to_vector<T>(aie::from_vector<typename ConfigT::act_acc_t>(a), ConfigT::ACT_SHIFT);
    aie::set_rounding(ConfigT::ROUNDING);
    aie::set_saturation(ConfigT::SATURATION);
    return out;
#else
    static_assert(!ConfigT::USE_ACT, "a fused activation is built for AIE and AIE-ML only");
    return y;
#endif
  } else {
    return y;
  }
}
