#ifndef __ACT_COMMON_HH__
#define __ACT_COMMON_HH__

// Shared by every method: the index arithmetic, and linear/relu (need no
// method at all). Both generations build their index with exactly this
// code, so a Gen1-vs-Gen2 difference can only come from the gather.
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include "activation_functions.hh"

namespace Act {

    // Per-method control registers (Act::rounding_for) -- the kernel must
    // never choose these itself: a mode set for one method once silently
    // moved another's result by 2020x (symmetric_inf, added for horner,
    // untested against the bfloat16 lut path). Called once per window, not
    // per vector: set_rounding costs ~1-2 cyc, up to 25% of the lut path's
    // per-value cost if hoisted inside apply().
    template<typename A>
    static inline void set_modes() {
        if constexpr (A::rounding == rmode_symmetric_inf)
            aie::set_rounding(aie::rounding_mode::symmetric_inf);
        else
            aie::set_rounding(aie::rounding_mode::floor);

        if constexpr (A::saturation == smode_saturate)
            aie::set_saturation(aie::saturation_mode::saturate);
        else
            aie::set_saturation(aie::saturation_mode::none);
    }

    // ---- the index ------------------------------------------------------
    // parallel_lookup indexes with int32 only (detail/aie2/parallel_lookup.hpp:
    // idx_type is always cast to int32, vector fixed at 16 lanes), so a
    // narrow fixed-point code must be widened before indexing regardless of
    // storage width. Widen-then-shift is the only order: AIE-ML has no int32
    // vector shift of its own (downshift goes through the 64-bit accumulator).
    // unpack() goes one step (8->16, 16->32), so int8 needs two.
    template<typename V>
    static inline aie::vector<int32, 16> widen(const V &x) {
        using T = typename V::value_type;
        if constexpr (sizeof(T) == 4)
            return x;
        else if constexpr (sizeof(T) == 2)
            return x.template unpack<int32>();
        else
            return x.unpack().template unpack<int32>();   // int8 -> 16 -> 32
    }

    template<typename A, typename V>
    static inline aie::vector<int32, 16> make_index(const V &x) {
        using T = typename V::value_type;
        if constexpr (std::is_same_v<T, bfloat16>) {
            // bfloat16 (gen2 only). to_fixed_floor<int32> IS bfloat16_to_int
            // verbatim (confirmed from detail/aie2/elementary.hpp) -- plain
            // to_fixed (no _floor) is a different, round-to-nearest op and
            // must not be used here. FLOORS: measured bit-exact against
            // act_model.py's model() (an earlier "truncates toward zero"
            // claim was wrong and is why this got checked).
            return aie::to_fixed_floor<int32>(x, A::shift);
        } else if constexpr (std::is_same_v<T, float>) {
            // Native float32 (gen1 only). to_fixed<int32> dispatches to the
            // real gen1 intrinsic (float2fix, detail/aie1/elementary.hpp) --
            // bfloat16_to_int doesn't exist on gen1 at all. Rounding mode is
            // undocumented in the toolchain; MEASURED bit-exact as ROUND HALF
            // TO EVEN (floor/truncate/round-half-away/ceil all mismatch).
            return aie::to_fixed<int32>(x, A::shift);
        } else {
            // A Qm.n code is already x * 2^frac, so the index is a right
            // shift by frac - log2(size/2r) -- arithmetic, so it floors
            // uniformly, including across zero.
            return aie::downshift(widen(x), A::shift);
        }
    }

    // Same, on |x|, for a folded table (valid only for an even residual --
    // Act::Residual_Lut asserts that). The clamp is LOAD-BEARING here, unlike
    // the bounded path: abs(-32768) wraps in two's complement to a negative
    // index on exactly one code in 65536; parallel_lookup's saturating
    // policy handles it for free once clamped.
    //
    // widen() is not just a parallel_lookup artefact: it's what makes abs()
    // safe for int8/int16 (abs(-32768) is unrepresentable in int16). Anyone
    // narrowing this for gen1's scalar gather must keep the widen here.
    template<typename A, typename V>
    static inline aie::vector<int32, 16> make_index_folded(const V &x) {
        if constexpr (std::is_same_v<typename V::value_type, bfloat16>) {
            // See make_index() above: to_fixed_floor IS bfloat16_to_int.
            return aie::to_fixed_floor<int32>(aie::abs(x), A::shift);
        } else if constexpr (std::is_same_v<typename V::value_type, float>) {
            // See make_index() above: dispatches to the real gen1 intrinsic.
            // MEASURED round half to even (gelu's own residual table uses
            // this folded path, and that measurement was bit-exact).
            return aie::to_fixed<int32>(aie::abs(x), A::shift);
        } else {
            // int32 has nothing left to widen into, so abs(INT32_MIN) wraps
            // (a raw intrinsic -- set_modes's `saturate` doesn't reach abs).
            // MEASURED: 1 code of 12288 in folded gelu int32 read the wrong
            // end of the table. Clamp the magnitude by hand; int8/int16 pay
            // nothing since widen() above already made them safe.
            auto v = widen(x);
            if constexpr (sizeof(elem_t<typename A::format>) == 4)
                v = aie::max(v, (int32)(-2147483647));   // -(2^31 - 1)
            return aie::downshift(aie::abs(v), A::shift);
        }
    }


    // linear: the identity. Costs nothing and exists so a graph can name it.
    template<typename A, typename V>
    static inline V apply_linear(const V &x) { return x; }

    // relu: one instruction. Same form aie4ml uses --
    // aie::max(v, result_t(0)) in finalize_tile.
    template<typename A, typename V>
    static inline V apply_relu(const V &x) {
        using T = typename V::value_type;
        return aie::max(x, (T)0);
    }
}

#endif
