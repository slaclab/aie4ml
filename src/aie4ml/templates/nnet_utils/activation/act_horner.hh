#ifndef __ACT_HORNER_HH__
#define __ACT_HORNER_HH__

// The `horner` method: a polynomial, no table.
//
// apply_horner_direct/_odd are the INTEGER chains (int16/int32), arch-
// independent. apply_horner_fp32 is the NATIVE fp32 chain (gen1 only): no
// Q schedule needed, so it's a separate, shorter function rather than a
// branch of apply_horner_direct. bfloat16 (gen2) and Cast<>-to-int32 (gen1)
// reuse the int chains unmodified, converting at the boundary -- see
// apply_horner's is_cast branch below.
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include "activation_functions.hh"
#include "act_common.hh"
#include "act_poly_coeffs.hh"
#include <utility>          // integer_sequence, for the structural unroll

namespace Act {

    // ---- the input clamp, shared by both chain forms --------------------
    // Keeps the polynomial inside its fit domain -- unlike a table, it has
    // no saturating gather to rescue it, and error grows unbounded outside
    // its domain. poly(r) == f(r), so the clamp costs nothing in accuracy.
    // +r is formed only where representable (`if constexpr`, not a runtime
    // ternary -- the format spans exactly [-r,r) and the cast would overflow
    // T when clamp_live is false anyway).
    template<typename A, typename V>
    static inline V clamp_to_range(const V &x) {
        using T = typename V::value_type;
        if constexpr (A::clamp_live) {
            constexpr T RCODE = (T)((long long)A::range << A::frac);
            return aie::min(aie::max(x, (T)(-RCODE)), RCODE);
        } else {
            return x;
        }
    }

    // ---- one chain step, with k as a TEMPLATE parameter -----------------
    // FORCED, NOT HOPEFUL: A::qshift(k)/coeff_hi(k)/... are ordinary
    // constexpr functions, so calling one with K as a plain argument is only
    // a candidate for the backend to constant-fold, not a guarantee -- that
    // gap once left real runtime `double` arithmetic (and a libsoftfloat
    // link overflow) in two Poly_Eval instantiations. The _v variable
    // templates below force the front end itself to fold them (see
    // activation_functions.hh's Poly_Eval for the _v definitions).
    template<typename A, typename ACC, int K, typename V>
    static inline V xstep(const V &acc, const V &xc) {
        using T = typename V::value_type;
        // Pre-scaled to q(K-1)+frac so it lines up with acc*x. An integer
        // coefficient also dodges the adf one-significant-digit float trap.
        // aie::vector<int64,N> doesn't exist, so an acc64 seed goes through
        // from_vector on the int32 half.
        auto seed = aie::from_vector<ACC>(
                        aie::broadcast<int32, V::size()>(
                            (int32)A::template coeff_hi_v<K>),
                        A::template coeff_lo_shift_v<K>);
        return aie::mac(seed, acc, xc)
                   .template to_vector<T>(A::template qshift_v<K>);
    }
    template<typename A, typename ACC, typename V, int... Ks>
    static inline V xfold(V acc, const V &xc, std::integer_sequence<int, Ks...>) {
        ((acc = xstep<A, ACC, Ks + 1>(acc, xc)), ...);
        return acc;
    }

    // The same, for the chain in u = x*x.
    template<typename A, typename ACC, int K, typename V>
    static inline V ustep(const V &acc, const V &u) {
        using T = typename V::value_type;
        auto seed = aie::from_vector<ACC>(
                        aie::broadcast<int32, V::size()>(
                            (int32)A::template ucoeff_hi_v<K>),
                        A::template ucoeff_lo_shift_v<K>);
        return aie::mac(seed, acc, u)
                   .template to_vector<T>(A::template qushift_v<K>);
    }
    template<typename A, typename ACC, typename V, int... Ks>
    static inline V ufold(V acc, const V &u, std::integer_sequence<int, Ks...>) {
        ((acc = ustep<A, ACC, Ks + 1>(acc, u)), ...);
        return acc;
    }

    // ---- the ODD form: f(x) = aconst + x * g(x*x) -----------------------
    // For tanh (odd) and sigmoid (odd about 1/2): a direct degree-13 chain
    // spends 7 of its 13 MACs seeding coefficients that are polyfit noise
    // (~1e-15). Restructuring drops them: tanh 13 MACs -> square + 6 MACs +
    // 1 multiply, sigmoid 9 -> 6. SAME polynomial (a[j] == c[2j]), so this
    // is not an approximation change -- but measurably better in fixed
    // point, since the chain is half as long and the leading coefficient
    // gets more resolution.
    //
    // The closing multiply uses xc, not x: above +r the clamped value keeps
    // g in its fit domain. tanh/sigmoid saturate, so there's no tail to add.
    template<typename A, typename V>
    static inline V apply_horner_odd(const V &x) {
        using T = typename V::value_type;
        using acc_t = std::conditional_t<sizeof(T) <= 2, acc32, acc64>;

        const V xc = clamp_to_range<A, V>(x);

        // u = x*x. mul_square over mul(xc,xc): returns an accumulator
        // directly and reaches a dedicated gen1 path; no gen2 win, but free
        // either way.
        const V u = aie::mul_square<acc_t>(xc)
                        .template to_vector<T>(A::usq_shift);

        V acc = aie::broadcast<T, V::size()>((T)A::ucoeff0_v);
        acc = ufold<A, acc_t, V>(acc, u,
                  std::make_integer_sequence<int, A::uterms - 1>{});

        // out = x * g(u), the product carrying frac + qu(last) bits, narrowed
        // to the SAME out_q the direct chain produces -- so nothing
        // downstream has to know which form ran.
        V out = aie::mul<acc_t>(xc, acc).template to_vector<T>(A::out_shift);
        if constexpr (A::sym == 2)
            out = aie::add(out, (T)A::uconst_v);
        return out;
    }

    // ---- Horner: the polynomial method, INTEGER ONLY --------------------
    // No table: A::nterms coefficients against a 4096-entry table's 32 KB --
    // the whole case for it, along with gen1 where aie::lut doesn't exist.
    // NOT an accuracy play: the int16 LUT beats it 3-45x. Both ops below are
    // dead code for a pinned frac (A::clamp_live is false), same as the
    // LUT's saturating gather.
    template<typename A, typename V>
    static inline V apply_horner_direct(const V &x) {
        using T = typename V::value_type;
        using acc_t = std::conditional_t<sizeof(T) <= 2, acc32, acc64>;

        const V xc = clamp_to_range<A, V>(x);

        // Each step narrows to ITS OWN q -- one shared scale can't serve
        // partial results spanning 4.7e-07 to 1.0. Rounding is nearest, not
        // the API default of floor: measured 39% worse at d13/int16.
        V acc = aie::broadcast<T, V::size()>((T)A::coeff0_v);
        acc = xfold<A, acc_t, V>(acc, xc,
                  std::make_integer_sequence<int, A::poly>{});

        // The linear tail restores f(x) -> x above +r (gelu/elu only;
        // tanh/sigmoid saturate so poly(clamp(x)) is complete). MUST BE
        // RESCALED: acc carries out_q fractional bits, x carries frac, and
        // they differ -- adding them directly was a real bug (gelu int32
        // d13 returned 5.0 for gelu(6)==6.0, unnoticed because tanh, the
        // only case with no tail, was the only one tested).
        //
        // MAX FIRST, THEN SUBTRACT, never sub-then-max: AIE-ML's integer
        // vector ops are raw intrinsics that WRAP (no saturation mode
        // reaches them -- the register only governs accumulator narrowing).
        // max(x,RCODE) first keeps the subtraction in [0, lim-1-RCODE] by
        // construction, so nothing can leave T -- a stronger guarantee than
        // saturation, for the same two instructions reordered.
        //
        // Gated on tail_live, not tail: when the format spans exactly
        // [-r,r) the tail is identically zero and RCODE is unrepresentable.
        if constexpr (A::tail_live) {
            constexpr T RCODE = (T)((long long)A::range << A::frac);
            constexpr int TS = A::out_q - A::frac;
            const V t = aie::sub(aie::max(x, RCODE), RCODE);
            if constexpr (TS > 0)      return aie::add(acc, aie::upshift(t, TS));
            else if constexpr (TS < 0) return aie::add(acc, aie::downshift(t, -TS));
            else                       return aie::add(acc, t);
        } else {
            return acc;
        }
    }

    // ---- the NATIVE fp32 chain, Gen1 only --------------------------------
    // fp32 self-normalises its scale via the exponent, so no Q schedule and
    // no narrowing shift. `k` is a runtime loop index here (unlike xstep's
    // compile-time one) since nothing needs it as an immediate operand.
    template<typename A, typename V>
    static inline V apply_horner_fp32(const V &x) {
        using T = typename V::value_type;
        static_assert(std::is_same_v<T, float>,
                      "apply_horner_fp32 is the native fp32 chain");

        const V xc = clamp_to_range<A, V>(x);

        V acc = aie::broadcast<T, V::size()>((T)Poly<A::fn, A::poly>::c[0]);
        for (int k = 1; k <= A::poly; ++k) {
            aie::accum<accfloat, V::size()> seed(
                aie::broadcast<T, V::size()>((T)Poly<A::fn, A::poly>::c[k]));
            acc = aie::mac(seed, acc, xc).template to_vector<T>();
        }

        // Linear tail, gelu/elu only. Same max-then-sub order as
        // apply_horner_direct, kept identical though float's range removes
        // the overflow risk that motivated it there.
        if constexpr (A::tail) {
            const T RCODE = (T)A::range;
            const V t = aie::sub(aie::max(x, RCODE), RCODE);
            acc = aie::add(acc, t);
        }
        return acc;
    }

    // ---- what the kernel calls ------------------------------------------
    // Dispatches on the MEASURED symmetry of the fit (Poly<>::sym), not on
    // the function id, so a new activation can't pick the wrong form by
    // omission. is_cast/is_native_float are checked first: Cast<> recurses
    // into `inner` (an ordinary fixed Poly_Eval landing on odd/direct), and
    // native float is a different kernel entirely (apply_horner_fp32).
    template<typename A, typename V>
    static inline V apply_horner(const V &x) {
        if constexpr (A::is_cast) {
            using Inner = typename A::inner;
            using T = typename V::value_type;
            using IVec = aie::vector<typename Inner::type, V::size()>;
            // CLAMP IN VALUE SPACE, before to_fixed, not after: the
            // bfloat16/float sweep reaches +/-3.4e38, which overflows
            // int16/int32 before Inner's own clamp_to_range ever runs --
            // MEASURED x=-2048 producing a positive result (to_fixed
            // wrapped rather than saturated the overflowed code).
            //
            // CLAMP TO Inner's MAX REPRESENTABLE CODE, NOT TO A::range: a
            // non-pinned frac deliberately leaves headroom past range so
            // the linear tail can see the overshoot. Clamping to exactly
            // A::range here discarded that headroom, collapsing every
            // above-range input to poly(range) instead of poly(range) +
            // (x - range) -- MEASURED as all 30 float32c residual x86sim
            // FAILs. Pinned is unaffected (its format can't represent past
            // range to begin with).
            constexpr long long max_code =
                (1ll << (8 * (int)sizeof(typename Inner::type) - 1)) - 1;
            // The division is done in float: bfloat16's operator/ is not constexpr in the AIE-ML compiler
            // ("constexpr variable 'MAXV' must be initialized by a constant expression"; only the hardware core
            // build hits it, x86sim compiles it). The bfloat16 conversion of the exact float quotient is the same.
            constexpr float MAXVF = (float)max_code / (float)(1ll << Inner::frac);
            const T MAXV = (T)MAXVF;
            const V xc = aie::min(aie::max(x, (T)(-MAXV)), (T)MAXV);
            const IVec code = aie::to_fixed<typename Inner::type>(xc, Inner::frac);
            const IVec out_code = apply_horner<Inner, IVec>(code);
            return aie::to_float<typename A::type>(out_code, Inner::out_q);
        } else if constexpr (A::is_native_float) {
            return apply_horner_fp32<A, V>(x);
        } else if constexpr (A::odd) {
            return apply_horner_odd<A, V>(x);
        } else {
            return apply_horner_direct<A, V>(x);
        }
    }
}

#endif
