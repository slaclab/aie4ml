#ifndef __ACT_LUT_HH__
#define __ACT_LUT_HH__

// The `lut` method, both generations: same table values, gather differs.
// GEN2 aie::lut<4> + aie::parallel_lookup (4 loads/cycle); GEN1 a scalar
// gather, one element at a time (no load_lut_2x_* or data-dependent permute
// on this hardware).
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include "activation_functions.hh"
#include "act_common.hh"

namespace Act {

    // tanh, sigmoid: table(x), biased to centre the index.
    template<typename A, typename V, typename L>
    static inline V apply_lut(const V &x, L &lookup) {
        return lookup.fetch(make_index<A>(x));
    }

    // gelu, elu: max(x,0) + table(residual). The table is stored at the
    // INPUT's frac (entry_frac == frac_of<T>) so the add needs no rescaling.
    // The residual is bounded both ways, so the saturating gather is correct
    // at both limits -- unlike a direct table of an unbounded function. For
    // elu the table's upper half is all zeros and load-bearing: it applies
    // the x > 0 branch with no compare and no select.
    template<typename A, typename V, typename L>
    static inline V apply_residual(const V &x, L &lookup) {
        using T = typename V::value_type;
        const V unbounded = aie::max(x, (T)0);
        const V remainder = A::folded ? lookup.fetch(make_index_folded<A>(x))
                                      : lookup.fetch(make_index<A>(x));
        return aie::add(unbounded, remainder);
    }


    // ---- GEN1: the same lookup, with a scalar gather --------------------
    // Gen1 has no parallel_lookup: aie::lut/parallel_lookup both require
    // arch::Gen2, the hardware has no load_lut_2x_* instruction, and
    // shuffle/blend can't express a data-dependent per-lane index either --
    // 16 scalar reads per vector is the floor. Reuses make_index<A>
    // unchanged, so a Gen1-vs-Gen2 difference can only come from the gather.
    //
    // ONE DIFFERENCE WORTH KNOWING: parallel_lookup works in ADDRESS units
    // (folds bias via byte_incr, pre-shifting its clamp too -- why the Gen2
    // float index wraps past 2^29 rather than 2^31). This path works in
    // ELEMENT units, so that wrap doesn't apply here.
    template<typename A, typename V, typename T>
    static inline V gather_scalar(const aie::vector<int32, V::size()> &idx,
                                  const T *table) {
        V out;
        // One scalar load + lane insert per element (~6.6 cyc/element,
        // measured). Unrolled so each lane index is a compile-time constant
        // -- a runtime index would spill the vector to memory.
        #pragma unroll
        for (unsigned i = 0; i < V::size(); i++)
            out.set((typename V::value_type)table[idx.get(i)], i);
        return out;
    }

    // Clamp in ELEMENT units. Dead code for a pinned fixed-point frac
    // (every code is in-range by construction); live for bfloat16/'wide'.
    template<typename A, typename V>
    static inline aie::vector<int32, V::size()>
    clamp_index(aie::vector<int32, V::size()> idx) {
        idx = aie::add(idx, (int32)A::bias);
        idx = aie::max(idx, (int32)0);
        return aie::min(idx, (int32)(A::lut_size - 1));
    }

    // tanh, sigmoid on Gen1.
    template<typename A, typename V, typename T>
    static inline V apply_lut_scalar(const V &x, const T *table) {
        return gather_scalar<A, V>(
                                    clamp_index<A, V>(
                                                        make_index<A>(x)), table);
    }

    // gelu, elu on Gen1. Same max(x,0) + table(residual) as the Gen2 path.
    template<typename A, typename V, typename T>
    static inline V apply_residual_scalar(const V &x, const T *table) {
        using E = typename V::value_type;
        const V unbounded = aie::max(x, (E)0);
        const auto raw = A::folded ? make_index_folded<A>(x) : make_index<A>(x);
        const V remainder = gather_scalar<A, V>(clamp_index<A, V>(raw), table);
        return aie::add(unbounded, remainder);
    }
}

#endif
