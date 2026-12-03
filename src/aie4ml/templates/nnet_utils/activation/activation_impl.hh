#ifndef __ACTIVATION_IMPL_HH__
#define __ACTIVATION_IMPL_HH__

// UMBRELLA: dispatch only. One file per METHOD (act_common.hh: index
// arithmetic + linear/relu; act_lut.hh: `lut`; act_horner.hh: `horner`,
// including the native-fp32 and Cast<> paths; act_poly_coeffs.hh: the
// generated fit). Shape follows aie4ml's small `static inline` helpers over
// a ConfigT (dense_bias_relu_stream.cpp's finalize_tile).

#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <type_traits>
#include "activation_functions.hh"
#include "act_common.hh"
#include "act_lut.hh"
#include "act_horner.hh"

namespace Act {

    // ---- what the kernel calls ------------------------------------------
    // Dispatches on traits alone. Two table-bearing overloads, one per
    // generation, because aie::lut must never be INSTANTIATED on gen1 (its
    // `requires (arch::is(arch::Gen2))` fails even in a discarded
    // if-constexpr branch) -- the kernel picks the overload under
    // #if __AIE_ARCH__, not inside one.

    // GEN2: table reached through aie::parallel_lookup. The assert exists
    // because every table-bearing struct already requires METHOD == lut
    // and Poly_Eval requires needs_table == false, so A::method can never
    // legally be horner here -- stated explicitly rather than left implicit.
    template<typename A, typename V, typename L>
    static inline V apply(const V &x, L &lookup) {
        static_assert(A::method == lut, "a table-bearing overload only ever "
                      "sees a lut-method struct");
        if constexpr (A::fn == linear)     return apply_linear<A>(x);
        else if constexpr (A::fn == relu)  return apply_relu<A>(x);
        else if constexpr (A::residual)    return apply_residual<A>(x, lookup);
        else                                return apply_lut<A>(x, lookup);
    }

    // GEN1: table reached as a plain pointer, gathered one element at a time.
    template<typename A, typename V, typename T>
    static inline V apply_scalar(const V &x, const T *table) {
        static_assert(A::method == lut, "a table-bearing overload only ever "
                      "sees a lut-method struct");
        if constexpr (A::fn == linear)     return apply_linear<A>(x);
        else if constexpr (A::fn == relu)  return apply_relu<A>(x);
        else if constexpr (A::residual)    return apply_residual_scalar<A>(x, table);
        else                                return apply_lut_scalar<A>(x, table);
    }

    // Table-free: linear/relu/horner. Asserted explicitly so a future
    // table-free method can't be silently routed into apply_horner.
    template<typename A, typename V>
    static inline V apply(const V &x) {
        static_assert(!A::needs_table,
                      "this activation needs a table: pass the lookup object");
        if constexpr (A::fn == linear)     return apply_linear<A>(x);
        else if constexpr (A::fn == relu)  return apply_relu<A>(x);
        else {
            static_assert(A::method == horner,
                          "a table-free, non-linear/relu activation must be "
                          "a horner method -- nothing else is table-free yet");
            return apply_horner<A>(x);
        }
    }
}

#endif
