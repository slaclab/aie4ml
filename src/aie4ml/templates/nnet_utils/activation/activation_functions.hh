#ifndef __ACTIVATION_FUNCTIONS_HH__
#define __ACTIVATION_FUNCTIONS_HH__

#include <adf.h>
#include <cstdint>
#include <type_traits>

// The activation vocabulary: which function, how to evaluate it, and all the
// geometry that follows from those two choices plus the datatype.
//
// THIS HEADER IS THE AUTHORITY ON THE TABLE SPEC: the python generator must
// read lut_size/entry_bytes/entry_frac/shift off these structs, not keep its
// own copy. Includes <adf.h> ONLY, never aie_api: the graph includes this
// header to size its parameter arrays and must not pull in kernel
// intrinsics (that's activation_impl.hh).
namespace Act {

    // ---- which function ----
    // Plain ints, not enum class: an enum class template parameter breaks
    // aiecompiler's tracing of REGISTER_PARAMETER. Inside Act:: because
    // ::tanh already exists via <math.h>.
    constexpr int linear  = 0;   // passthrough
    constexpr int relu    = 1;   // aie::max(x, 0)
    constexpr int tanh    = 2;   // table
    constexpr int sigmoid = 3;   // table
    constexpr int gelu    = 4;   // max(x,0) + HALF a residual table
    constexpr int elu     = 5;   // max(x,0) + a FULL residual table

    // ---- how to evaluate it ----
    // horner is declared but unimplemented in this struct. Not a mere
    // alternative: aie::lut/parallel_lookup are gen2-only, so on gen1 the
    // table doesn't exist and horner is the ONLY path.
    constexpr int lut    = 0;
    constexpr int horner = 1;

    constexpr bool is_pow2(int v) { return v > 0 && (v & (v - 1)) == 0; }

    // ---- rounding and saturation, PER METHOD ------------------------------
    // A property of the activation, not a decision the kernel makes: these
    // used to be two hardcoded lines in lut_kernel.cc, which made them
    // global, so adding symmetric_inf for horner silently moved the
    // bfloat16 LUT path's error from 7.92e-03 to 1.6 -- unnoticed, because
    // nothing re-ran the 36 already-committed results. Now each struct
    // declares what it needs and the kernel reads it, so one method's mode
    // change can't reach another's.
    //
    // WHICH OPERATIONS ACTUALLY CARE, measured: horner's every step
    // narrows an accumulator (floor measured 5360/6144 values wrong,
    // symmetric_inf 43); lut's only sensitive op is the bfloat16 residual
    // add (integer tables are bit-exact either way). Saturation: both rely
    // on narrowing clamping rather than wrapping at the format's edge.
    //
    // Named as plain ints, not aie::rounding_mode, since this header
    // includes <adf.h> only (act_common.hh maps these to the real enums).
    //
    // DO NOT NAME THESE rnd_*: the toolchain's me_defines.h already owns
    // that whole prefix as preprocessor macros, so `constexpr int rnd_floor
    // = 0` silently expands to `constexpr int 0 = 0` with a misleading
    // error pointing at our line -- measured, not guessed.
    constexpr int rmode_unset         = 255;   // "no opinion; ask the method"
    constexpr int rmode_floor         = 0;
    constexpr int rmode_symmetric_inf = 1;
    constexpr int smode_unset         = 255;
    constexpr int smode_none          = 0;
    constexpr int smode_saturate      = 1;

    // The modes a method needs, by method id -- one function, so a struct
    // can't pick a mode by accident. Two separate decisions that currently
    // agree; written out rather than collapsed so changing one can't change
    // the other.
    constexpr int rounding_for(int method) {
        if (method == horner) return rmode_symmetric_inf;  // required: 5360/6144
        return rmode_symmetric_inf;                        // lut: 2020x on bf16
    }
    constexpr int saturation_for(int method) {
        if (method == horner) return smode_saturate;       // per-step clamp
        return smode_saturate;                             // integer add edge
    }

    // ---- generation ------------------------------------------------------
    // __AIE_ARCH__ is 10 for AIE (gen1), 20 for AIE-ML (gen2). Exposed as a
    // constexpr so traits can reason about it without repeating the
    // preprocessor test; the KERNEL still needs #if (aie::lut must never
    // be instantiated on gen1).
    //
    // The macro exists only in the kernel compiles (chess for hw, clang for
    // x86sim, both with __AIENGINE__), the same two places aie4ml's own
    // templates read it. The aiecompiler graph/CDO pass is a host compile
    // with NEITHER macro, and it parses this header through the graph's
    // kernel declarations. There is no generation there: has_arch is false,
    // is_gen1/is_gen2 are both false, and every generation-dependent check
    // below is written as `!has_arch || ...` so the host pass stays inert
    // rather than silently compiling as one generation (ERR-028: the old
    // `arch = 20` default made a gen1 graph pass look like gen2).
#if defined(__AIE_ARCH__)
    constexpr bool has_arch = true;
    constexpr int  arch     = __AIE_ARCH__;
#else
    constexpr bool has_arch = false;  // host pass (aiecompiler graph/CDO), stub tests
    constexpr int  arch     = 0;
#endif
    constexpr bool is_gen1 = has_arch && (arch == 10);
    constexpr bool is_gen2 = has_arch && (arch == 20);
    static_assert(!has_arch || arch == 10 || arch == 20,
                  "__AIE_ARCH__ must be 10 (AIE/gen1) or 20 (AIE-ML/gen2) -- "
                  "this header has no behaviour defined for any other value, "
                  "and every gen1/gen2 branch here is phrased as arch==10 vs. "
                  "'else', so an unrecognised value would silently compile as "
                  "gen2");

    // ---- datatype + its fixed-point scale --------------------------------
    // Q<int16_t,13> is aie4ml's AIEDataType(format='int16', frac=13): v is
    // stored as round(v * 2^13). A float keeps its scale in its exponent,
    // so bfloat16 is passed bare and can't be given a frac by mistake.
    template<typename T, int FRAC>
    struct Q {
        using type = T;
        static constexpr int frac = FRAC;
        static_assert(FRAC >= 0, "fractional bits cannot be negative");
    };

    // Read the scale back out. The primary template (frac 0, not fixed) is
    // what makes a bare bfloat16 legal alongside a Q<>, which specialises
    // to fixed-point.
    template<typename T> struct fmt {
        using type = T;
        static constexpr int  frac  = 0;
        static constexpr bool fixed = false;
    };
    template<typename T, int FRAC> struct fmt< Q <T, FRAC> > {
        using type = T;
        static constexpr int  frac  = FRAC;
        static constexpr bool fixed = true;
    };
    template<typename T> using elem_t = typename fmt<T>::type;
    template<typename T> constexpr int  frac_of  = fmt<T>::frac;
    template<typename T> constexpr bool is_fixed = fmt<T>::fixed;

    // ---- Cast<INNER, OUTER>: run horner's proven fixed-point kernel while
    // presenting a native type at the I/O boundary ------------------------
    // INNER must be a fixed Q<T,FRAC> (the already-measured kernel, reused
    // unmodified); OUTER is what the caller actually has: bfloat16 (gen2)
    // or float (gen1). See Poly_Eval's Cast<> specialisation for the
    // legality asserts and act_horner.hh's apply_horner for the boundary
    // conversion. `Tanh<bfloat16,horner,deg>` on gen2 is sugar for exactly
    // this (see horner_fmt); gen1's `Cast<Q<int32,f>,float>` has no such
    // sugar, since it's benchmarked explicitly against native fp32.
    template<typename INNER, typename OUTER>
    struct Cast {
        using inner = INNER;
        using outer = OUTER;
    };

    // Cast<>'s I/O-facing identity is OUTER: elem_t<Cast<I,O>> == O, so a
    // kernel's vector ports bind to bfloat16/float exactly as if the caller
    // had written that type directly.
    template<typename I, typename O> struct fmt<Cast<I, O>> {
        using type = O;
        static constexpr int  frac  = 0;
        static constexpr bool fixed = false;
    };

    // ---- where a config gets to override the modes -----------------------
    // THE hls4ml / aie4ml HOOK: rounding/saturation will eventually come
    // from the hls4ml config, so there has to be a seam. hw/case_config.hh
    // is our analogue of aie4ml's generated parameters.h -- an override is
    // one generator line:
    //     #define ACT_CONFIG_ROUNDING   Act::rmode_floor
    //
    // WHY A CONFIG MACRO, NOT TEMPLATE PARAMETERS ON Act::Q. The first
    // design was `Q<T, FRAC, RND, SAT>`, a literal AIEDataType transcription
    // -- MEASURED broken: a THIRD template parameter on Q makes the adf
    // frontend unable to reflect the kernel at all ("the number of argument
    // names(0) and the number of ports(2) are inconsistent"), pointing at
    // the GRAPH's create_object line with no hint a template was involved,
    // while a plain `clang++ -fsyntax-only` over the same sources is
    // completely clean. Two params compile; three or four don't. Related to
    // the known rule that a kernel's last template parameter must not be a
    // typename -- the frontend is fragile about template argument SHAPE.
    // Also the more faithful port: aie4ml doesn't put modes in its datatype
    // either, just in the per-layer config struct.
#ifndef ACT_CONFIG_ROUNDING
#define ACT_CONFIG_ROUNDING   Act::rmode_unset
#endif
#ifndef ACT_CONFIG_SATURATION
#define ACT_CONFIG_SATURATION Act::smode_unset
#endif

    // PLAIN functions taking the override as a VALUE -- not function templates
    // taking T. The frontend fragility above is reason enough to keep the
    // traits' constexpr initialisers as simple as possible.
    constexpr int resolve_rounding(int cfg_mode, int method) {
        return cfg_mode == rmode_unset ? rounding_for(method) : cfg_mode;
    }
    constexpr int resolve_saturation(int cfg_mode, int method) {
        return cfg_mode == smode_unset ? saturation_for(method) : cfg_mode;
    }

    // ---- and for now, ASSERT what we actually measured --------------------
    // The plumbing above accepts any mode; act_model.model mirrors only
    // symmetric_inf/saturate, so a build that quietly picked another mode
    // would be compared against the wrong reference. Horner additionally
    // has no floor model at all (floor measured 5360/6144 values wrong), so
    // this is a correctness bound, not just bookkeeping. Lifting it needs
    // the model taught to carry the mode through first.
#define ACT_ASSERT_MODES(RND, SAT)                                             \
    static_assert((RND) == Act::rmode_symmetric_inf,                           \
                  "only symmetric_inf is modelled today. The traits accept "   \
                  "any mode (Act::Q's RND parameter, aie4ml-style), but "      \
                  "act_model mirrors symmetric_inf -- teach the model and "    \
                  "re-run the bfloat16 residual cases before changing this");  \
    static_assert((SAT) == Act::smode_saturate,                                \
                  "only saturate is modelled. Horner relies on each step's "   \
                  "narrowing clamping rather than wrapping, and the integer "  \
                  "residual add must not wrap at the format's edge")

    // MEASURED: bfloat16 does not exist on gen1 (a build fails inside the
    // AIE API itself: no vector<bfloat16> on that part); float does. Hence
    // gen1's float type is fp32, gen2's is bfloat16 -- matching aie4ml's own
    // capability table.
    template<typename T> constexpr bool dtype_available() {
        return !(is_gen1 && sizeof(elem_t<T>) == 2 && !is_fixed<T>);
    }

    // One unit of x spans size/2r buckets; both powers of two, so exact.
    //
    //   float: MULTIPLY by size/2r        -> shift LEFT  by log2(size/2r)
    //   fixed: code is already x * 2^frac -> shift RIGHT by frac - log2(size/2r)
    //
    // Left is free: bfloat16_to_int(x, s) scales and converts in one
    // instruction. Right floors, giving uniform buckets; left truncates toward
    // zero, so the bucket at the origin comes out double width.
    template<typename T>
    constexpr int index_shift(int range, int size) {
        int s = __builtin_ctz(size / (2 * range));
        return is_fixed<T> ? frac_of<T> - s : s;
    }

    // A FOLDED table spans [0, range) instead of [-range, range), so its
    // buckets are half as wide: one more left shift, one less right shift.
    template<typename T>
    constexpr int fold_shift(int range, int size) {
        int s = __builtin_ctz(size / range);
        return is_fixed<T> ? frac_of<T> - s : s;
    }

    // ---- table size caps -------------------------------------------------
    // TWO independent limits; exceeding either is a silent wrong answer, not
    // a crash, so both are asserted on every table-bearing struct.
    //
    // 1. ADDRESSABILITY: shift >= 0 requires size <= 2^(magnitude bits + 1).
    //    int8 has 7 magnitude bits, so at range 4 (Q2.5) the table caps at
    //    256 entries -- a 4096-entry int8 LUT is unrepresentable, not just
    //    coarse. Floats are unconstrained here.
    //
    // 2. MEMORY: aie::lut<4> wants each array 2*size long, and the two
    //    arrays must fit in separate 16 KB banks (lut_graph.hh's BANKING
    //    note): 2*size*sizeof(entry) <= 16384, giving int8<=8192,
    //    int16<=4096, int32<=2048.
    constexpr int BANK_BYTES = 16384;

    // ---- the FLOOR on a table, from one parallel_lookup fetch -------------
    // A lookup always reads a 64-byte (512-bit) vector regardless of entry
    // width (detail/aie2/parallel_lookup.hpp's output_lanes), so any
    // aie::lut<4> array under 64 bytes (size*stored < 32) is READ PAST THE
    // END. MEASURED from a real sweep, not a probe: only gen2 + nonzero bias
    // + 2-byte entries triggered it (int8/int32 and bias==0 all happened to
    // survive) -- tanh s8 returned the wrong half of the table identically
    // across every frac variant. bias==0 is not exempted even though it
    // survives below the bound: nothing is gained by relying on an
    // over-read landing harmlessly.
    constexpr int MIN_TABLE_BYTES = 32;      // size * stored, i.e. 64 B/array

    // 2^(8*bytes), computed in int64 and capped (a 4-byte entry's 1<<32
    // overflows a 32-bit int outright). Well below the bank limit either way.
    constexpr int max_size_addressable(int bytes, bool fixed) {
        long long m = 1LL << (8 * bytes);
        long long cap = 1LL << 30;
        if (!fixed) return (int)cap;             // a float carries its own scale
        return (int)(m < cap ? m : cap);
    }
    // TAKES THE STORED WIDTH, NOT THE ENTRY WIDTH: the footprint is what has
    // to fit a bank, and an 8-bit entry occupies 2 bytes on gen2 (store<>
    // below) -- passing entry width made int8's cap 2x too permissive
    // (never bit in practice, since max_size_addressable caps it first, but
    // was wrong). Left conservative for gen1 too, whose true bound (one
    // plain array, not two) is 4x looser.
    constexpr int max_size_bankable(int stored_bytes) {
        return BANK_BYTES / (2 * stored_bytes);
    }

    // ---- the table's STORAGE type ---------------------------------------
    // A REGISTER_PARAMETER array must have the same element WIDTH as the table
    // entries, or load_lut_2x_* reads the wrong number of bytes per entry --
    // plausible-looking garbage, not a crash. uint16_t is right for int16 and
    // bfloat16 and wrong for int8 and int32, so the width follows the entry.
    //
    // Unsigned throughout: bit patterns on the wire (aie::lut takes a const
    // void* and reinterprets). adf also serialises a FLOAT parameter with
    // only one significant digit, so a bfloat16 table must travel as
    // uint16_t, never as bfloat16.
    //
    // gen2's 8-bit entries store as uint16_t (not uint8_t): parallel_lookup
    // requires 16-bit storage granularity for 8-bit value types (aie.hpp,
    // detail/aie2/parallel_lookup.hpp's pack_type<int8>). This rule is
    // GEN2-ONLY -- gen1's scalar gather indexes ELEMENTS, so inheriting it
    // there made index i read byte i instead of word i: MEASURED, every odd
    // index returned the high byte, failing 60/62 gen1 int8 LUT cases.
    //
    // Preprocessor, not `if constexpr`: the choice changes a TYPE.
    template<int BYTES> struct store;
#if defined(__AIE_ARCH__) && __AIE_ARCH__ == 10
    template<> struct store<1> { using type = uint8_t;  };   // gen1: scalar gather
#else
    template<> struct store<1> { using type = uint16_t; };   // gen2: 8b stored as 16b
#endif
    template<> struct store<2> { using type = uint16_t; };
    template<> struct store<4> { using type = uint32_t; };
    template<int BYTES> using store_t = typename store<BYTES>::type;


    // ---- the table spec the python generator must follow -----------------
    // Exposed as members so make_luts emits tables for exactly this
    // instantiation. THREE values are coupled; only lut_size is caught at
    // runtime (Lut_Graph::read_lut checks the file length) -- a wrong
    // entry_bytes/entry_frac is a plausible-looking wrong answer instead.

    // ---- the geometry every table-bearing activation must satisfy --------
    // A MACRO, not a constexpr predicate: a static_assert message must be a
    // string literal, so one bool would collapse five diagnoses into
    // "invalid geometry". ../test/reject/ holds one guard per assert below,
    // and run_guards.sh checks each actually fires.
#define ACT_ASSERT_LUT_GEOMETRY(SIZE, RANGE, T, EBYTES, SHIFT)                  \
    static_assert(is_pow2(SIZE) && (SIZE) >= 2 * (RANGE),                       \
                  "LUT size must be a power of two >= 2*range");                \
    static_assert((SHIFT) >= 0,                                                 \
                  "index shift is negative: more entries than the input's "     \
                  "fractional bits can address. Use a smaller LUT_SIZE or "     \
                  "a finer Q-point");                                          \
    static_assert((SIZE) <= max_size_addressable(EBYTES, is_fixed<T>),          \
                  "LUT size exceeds what this datatype can address "            \
                  "(size <= 2^(8*sizeof(T)))");                                 \
    static_assert((SIZE) <= max_size_bankable((int)sizeof(store_t<EBYTES>)),    \
                  "LUT size exceeds one 16 KB memory bank: the two "           \
                  "aie::lut<4> arrays (2*size entries each) must live in "      \
                  "different banks. Bound is on the STORED width, which is "   \
                  "2 bytes for an 8-bit entry on gen2");                        \
    static_assert((SIZE) * (int)sizeof(store_t<EBYTES>) >= MIN_TABLE_BYTES,      \
                  "LUT size is below one parallel_lookup fetch (512 bits = "   \
                  "64 bytes), which then reads past the end of the table. "    \
                  "MEASURED: size 8 returns garbage on every 2-byte-stored "   \
                  "type. Use a bigger table");                                 \
    static_assert(dtype_available<T>(),                                         \
                  "bfloat16 does not exist on gen1: a gen1 build fails "       \
                  "inside the AIE API itself. gen1's float type is FP32 -- "   \
                  "use a Q<int*,f> datatype, or build for gen2.");              \
    static_assert(!has_arch || is_gen1 || !std::is_same_v<elem_t<T>, float>,     \
                  "no LUT path for native float32 on gen2: gen2's float "      \
                  "type is bfloat16. Use bare bfloat16 on gen2, or build "     \
                  "for gen1.")

    // ---- bounded activations: a plain table ------------------------------
    // Shared by tanh and sigmoid, which differ ONLY in range and in the table's
    // contents -- same index arithmetic, same kernel.
    template<int FN, int RANGE, typename T, int METHOD, int PARAM>
    struct Bounded_Lut {
        static constexpr int  fn     = FN;
        static constexpr int  method = METHOD;
        // What the kernel must set before calling -- read from here, never
        // hardcoded at the call site (see resolve_rounding()).
        static constexpr int  rounding   = resolve_rounding(ACT_CONFIG_ROUNDING, METHOD);
        static constexpr int  saturation = resolve_saturation(ACT_CONFIG_SATURATION, METHOD);
        ACT_ASSERT_MODES(rounding, saturation);
        static constexpr int  range  = RANGE;
        using type   = elem_t<T>;   // storage: int16, bfloat16, ...
        using format = T;           // T WITH its scale -- needed for frac_of<>

        static constexpr bool needs_table = true;
        // The frac rule (see Poly_Eval): the format must hold [-RANGE, RANGE),
        // else the index never reaches most of the table (Residual_Lut has
        // the same bound for its own reason).
        static_assert(!is_fixed<T> ||
                      ((long long)RANGE << frac_of<T>) <= (1ll << (8 * (int)sizeof(elem_t<T>) - 1)),
                      "input frac leaves fewer integer bits than the table's "
                      "range [-RANGE, RANGE) needs: frac <= mag - log2(RANGE). "
                      "Use a coarser frac");
        static constexpr bool residual    = false;
        static constexpr bool folded      = false;

        static_assert(METHOD == lut,
                      "this shape is the lut method; Act::horner routes to "
                      "Poly_Eval through Act::pick");

        static constexpr int  lut_size    = PARAM;
        static constexpr int  shift       = index_shift<T>(RANGE, PARAM);
        // Centred: the clamp window comes from the bias in ADDRESS units,
        // so size-1 would give the lopsided window [-8188, +3].
        static constexpr int  bias        = PARAM / 2;

        // Bounded outputs are in [-1, 1]: one sign bit, no integer bits.
        static constexpr int  entry_bytes = (int)sizeof(elem_t<T>);
        static constexpr int  entry_frac  = is_fixed<T> ? 8 * entry_bytes - 2 : 0;
        using store_type = store_t<(int)sizeof(elem_t<T>)>;

        ACT_ASSERT_LUT_GEOMETRY(PARAM, RANGE, T, entry_bytes, shift);
    };

    // ---- unbounded activations: max(x,0) + a table of the REMAINDER ------
    // A direct table of an unbounded function is wrong, not imprecise: the
    // saturating gather returns ~range for every input past it. Instead:
    //     f(x) = max(x, 0) + residual(x),   residual(x) = f(x) - max(x, 0)
    // and the residual is bounded both ways, so the clamp is correct at
    // both limits. The upper half of a full-width residual table is all
    // zeros and load-bearing -- it applies the x > 0 branch with no compare
    // and no select.
    //
    // FOLDED (gelu only): the residual is exactly even
    // (r(x) = gelu(x)-x = -x*Phi(-x) = r(-x), measured to 8.8e-16), so
    // indexing on |x| halves the entries needed for the same accuracy.
    //
    // elu's residual is ONE-SIDED (0 above, exp(x)-1 below) -- half-trivial
    // is not the same property as symmetric, so folding it would apply the
    // negative branch to positive inputs.
    template<int FN, int RANGE, bool FOLDED, typename T, int METHOD, int PARAM>
    struct Residual_Lut {
        static constexpr int  fn     = FN;
        static constexpr int  method = METHOD;
        static constexpr int  rounding   = resolve_rounding(ACT_CONFIG_ROUNDING, METHOD);
        static constexpr int  saturation = resolve_saturation(ACT_CONFIG_SATURATION, METHOD);
        ACT_ASSERT_MODES(rounding, saturation);
        static constexpr int  range  = RANGE;
        using type   = elem_t<T>;   // storage: int16, bfloat16, ...
        using format = T;           // T WITH its scale -- needed for frac_of<>

        static constexpr bool needs_table = true;
        static constexpr bool residual    = true;
        static constexpr bool folded      = FOLDED;

        static_assert(METHOD == lut,
                      "this shape is the lut method; Act::horner routes to "
                      "Poly_Eval through Act::pick");
        static_assert(!FOLDED || FN == gelu,
                      "only gelu's residual is even and may be folded onto "
                      "|x|; folding a one-sided residual applies the negative "
                      "branch to positive inputs");

        static constexpr int  lut_size    = PARAM;
        static constexpr int  shift       = FOLDED ? fold_shift<T>(RANGE, PARAM)
                                                   : index_shift<T>(RANGE, PARAM);
        // A folded index is naturally [0, size), so no recentring.
        static constexpr int  bias        = FOLDED ? 0 : PARAM / 2;

        // The output format is pinned to T's own frac (see below), so T must
        // be able to hold max(x,0) up to RANGE at its own frac, full stop --
        // unlike Horner's clamp/tail there is no coarser-frac fallback here.
        static_assert(!is_fixed<T> ||
                      (1ll << (8 * (int)sizeof(elem_t<T>) - 1))
                          >= ((long long)RANGE << frac_of<T>),
                      "frac leaves no integer bits to hold max(x,0) up to "
                      "range: the residual LUT's output is pinned to T's own "
                      "frac, so this format must be able to represent the "
                      "function's own domain. Use a coarser frac or a wider T");

        // The table is stored at the INPUT's frac, so `max(x,0) + table[idx]`
        // is a plain add with no rescaling -- which also pins the output
        // format to the input's frac (it carries max(x,0), needing the
        // input's integer bits).
        static constexpr int  entry_bytes = (int)sizeof(elem_t<T>);
        static constexpr int  entry_frac  = frac_of<T>;
        using store_type = store_t<(int)sizeof(elem_t<T>)>;

        ACT_ASSERT_LUT_GEOMETRY(PARAM, RANGE, T, entry_bytes, shift);
    };

    // ---- table-free activations ------------------------------------------
    // No table, no REGISTER_PARAMETER, no geometry. PARAM is accepted and
    // ignored so every activation has the same template shape.
    template<int FN, typename T, int METHOD, int PARAM>
    struct Simple {
        static constexpr int  fn     = FN;
        static constexpr int  method = METHOD;
        static constexpr int  rounding   = resolve_rounding(ACT_CONFIG_ROUNDING, METHOD);
        static constexpr int  saturation = resolve_saturation(ACT_CONFIG_SATURATION, METHOD);
        ACT_ASSERT_MODES(rounding, saturation);
        static constexpr int  range  = 0;      // unbounded, and no table to span
        using type   = elem_t<T>;   // storage: int16, bfloat16, ...
        using format = T;           // T WITH its scale -- needed for frac_of<>

        static constexpr bool needs_table = false;
        static constexpr bool residual    = false;
        static constexpr bool folded      = false;

        // Nothing to index, but kept so a kernel can read them uniformly.
        static constexpr int  lut_size    = 0;
        static constexpr int  shift       = 0;
        static constexpr int  bias        = 0;
        static constexpr int  entry_bytes = 0;
        static constexpr int  entry_frac  = 0;
        using store_type = uint16_t;        // unused; no table to carry
    };


    // ---- Horner: the polynomial method ----------------------------------
    // INTEGER ONLY, deliberately: a bfloat16 chain narrows its accumulator
    // to 8 mantissa bits every step and is measurably worse than the fit it
    // evaluates at every degree, diverging past 7. So the chain runs in
    // integers and converts out once (to_fixed in -> integer Horner ->
    // to_float<bfloat16> out, the shift doubling as dequantisation) -- also
    // 2x the MAC lanes (int16xint16 vs bfloat16).
    //
    // NOT an accuracy play: the int16 4096-entry LUT wins 3-45x. Horner's
    // case is memory (degree+1 values vs the table's 32 KB) and gen1, where
    // aie::lut/parallel_lookup don't exist at all.

    // The fit, stored once per (function, degree), in act_poly_coeffs.hh.
    // DATATYPE-INDEPENDENT: np.polyfit runs in float64 and knows nothing
    // about int16/int32 -- per-step scaling is derived from amax below.
    template<int FN, int DEG> struct Poly;
}

// INCLUDED HERE, not at the top of the file, and the position is forced from
// both sides: the specialisations name the function ids (tanh, gelu, ...) so
// they must come AFTER those, and Poly_Eval reads Poly<FN,DEG>::amax so they
// must come BEFORE that. Hence the namespace closes and reopens around it
// rather than the include sitting with the others.
#include "act_poly_coeffs.hh"

namespace Act {

    // Fractional bits for Horner step k. TWO caps, and the accumulator one
    // is what bites: storage needs q <= floor(log2((2^mag-1)/amax_k)) so
    // the narrowed result fits; accum needs q+frac_in <= acc_bits-2 since
    // step k+1's pre-scaled coefficient must fit the accumulator too.
    // MEASURED: unconstrained at tanh d13, q[0]+frac overflows acc32 by
    // orders of magnitude and the chain returns 3.0 error against an 8.2e-03
    // fit. Per-step q is essential, not a refinement: partial results span
    // 4.7e-07 to 1.0, so one shared scale would quantise the leading term
    // to zero at the output's precision.
    //
    // constexpr floor(log2()) by shifting, because <cmath> is not constexpr.
    constexpr int floor_log2(double v) {
        int e = 0;
        while (v >= 2.0) { v /= 2.0; ++e; }
        while (v <  1.0) { v *= 2.0; --e; }
        return e;
    }
    constexpr int poly_q(double amax, int mag, int acc_bits, int frac_in) {
        const int by_storage = floor_log2(((double)(1ll << mag) - 1.0) / amax);
        const int by_accum   = acc_bits - 2 - frac_in;
        return by_storage < by_accum ? by_storage : by_accum;
    }

    // Accumulator width for a given storage width: int16 -> acc32,
    // int32 -> acc64. int8 Horner is not offered; its 7 magnitude bits leave
    // no room for a Q schedule at all.
    constexpr int acc_bits_for(int bytes) { return bytes <= 2 ? 32 : 64; }

    // The degree ceiling: a MEASURED TABLE, not a formula. A (range,
    // headroom) formula was tried and measured wrong three times -- most
    // tellingly, sigmoid and elu share a range (and so the same headroom)
    // yet measured 0.83x vs 29.06x error at the same degree. The cap
    // depends on the function's own coefficients, not just its range.
    //
    // Twin lives in test/act_model.py (max_degree_for): generated by
    // running the bit-exact integer model at every representable int16
    // frac/degree, picking the largest degree within
    // compare_outputs.py's ACCURACY_FACTOR (3x) -- the same threshold that
    // decides PASS/ACCURACY in the sweep. Checked exhaustively for
    // monotonicity (a higher frac never resurrects a degree a lower one
    // failed), so one "coarsens past this frac" threshold per degree
    // suffices. int32/acc64 never hits this ceiling in the same sweep
    // (<=1.22x at every frac), so only int16 consults the table below.
    constexpr int max_degree_int16(int fn, int frac) {
        switch (fn) {
        case tanh:    return 9;
        case sigmoid: return 7;
        case gelu:    return frac <= 5  ? 13 :
                             frac <= 8  ? 11 :
                             frac <= 12 ? 9  : 7;
        case elu:     return frac <= 4  ? 9  :
                             frac <= 11 ? 7  : 5;
        default:      return 13;        // linear/relu: no table, unused
        }
    }

    constexpr int poly_max_degree(int fn, int mag, int frac) {
        const int by_range = (fn == tanh || fn == gelu) ? 13 : 9;
        if (mag > 16) return by_range;   // int32+: measured frac-independent
        const int measured = max_degree_int16(fn, frac);
        return measured < by_range ? measured : by_range;
    }

    template<int FN, int RANGE, bool TAIL, typename T, int METHOD, int PARAM>
    struct Poly_Eval {
        static constexpr int  fn     = FN;
        static constexpr int  method = METHOD;
        static constexpr int  rounding   = resolve_rounding(ACT_CONFIG_ROUNDING, METHOD);
        static constexpr int  saturation = resolve_saturation(ACT_CONFIG_SATURATION, METHOD);
        ACT_ASSERT_MODES(rounding, saturation);
        static constexpr int  range  = RANGE;
        using type   = elem_t<T>;
        using format = T;

        // No table: reuses the table-free kernel specialisation.
        static constexpr bool needs_table = false;
        static constexpr bool residual    = false;
        static constexpr bool folded      = false;

        // Gen1 has a dedicated native fp32 vector MAC (fpmac/accfloat, not
        // scalar softfloat), so plain `float` is a second legal format --
        // see apply_horner_fp32. Gen2's equivalent intrinsic is unverified
        // on real silicon, so bfloat16 instead routes through Cast<> below.
        static constexpr bool is_native_float = std::is_same_v<elem_t<T>, float>;
        static constexpr bool is_cast         = false;   // Cast<> has its own specialisation

        static_assert(METHOD == horner, "Poly_Eval is the horner method");
        static_assert(is_fixed<T> || is_native_float,
                      "horner needs Q<int16,f>/Q<int32,f>, a Gen1 native "
                      "float, or Act::Cast<Q<...>,OUTER>. A bare bfloat16 "
                      "chain diverges past degree 7 -- use "
                      "Act::Tanh<bfloat16,horner,deg> on gen2 instead");
        static_assert(!has_arch || !is_native_float || is_gen1,
                      "native fp32 Horner is Gen1-only -- gen2's equivalent "
                      "intrinsic is unverified on real silicon. Use "
                      "Act::Cast<Q<int16,f>,bfloat16> instead");
        static_assert(!is_fixed<T> || sizeof(elem_t<T>) >= 2,
                      "int8 has 7 magnitude bits, which leaves no room for a "
                      "per-step Q schedule. Use the lut method for int8");
        static_assert(PARAM >= 1 &&
                      PARAM <= poly_max_degree(FN,
                          8 * (int)sizeof(elem_t<T>) - 1, frac_of<T>),
                      "polynomial degree too high for this (function, "
                      "datatype, frac) -- a MEASURED per-function cap, not a "
                      "formula (headroom alone can't set this: sigmoid and "
                      "elu share a range but measured 0.83x vs 29.06x error "
                      "at the same degree). Use int32, a lower degree, or lut");
        static_assert(TAIL == (FN == gelu || FN == elu),
                      "the linear tail max(x-r,0) is needed exactly for the "
                      "UNBOUNDED activations; tanh and sigmoid saturate, so "
                      "poly(clamp(x)) is already complete for them");

        static constexpr int  poly   = PARAM;
        static constexpr int  nterms = PARAM + 1;
        // Restores f(x) -> x above +r (see apply_horner: input clamped to
        // [-r,r], poly(r) == f(r)).
        static constexpr bool tail   = TAIL;

        static constexpr int  frac       = frac_of<T>;
        static constexpr int  acc_bits   = acc_bits_for((int)sizeof(elem_t<T>));
        // out_q (= q(PARAM)) can't sit here: a static member initialiser
        // isn't in complete-class context, so q() must already be declared.
        // Dead code for a pinned frac (format spans exactly [-r,r)), same
        // argument as the LUT's saturating gather.
        static constexpr bool clamp_live =
            (1ll << (8 * (int)sizeof(elem_t<T>) - 1)) > (long long)RANGE << frac_of<T>;

        // The tail is live EXACTLY when the clamp is (proven: they'd differ
        // only if range<<frac == 2^mag-1, which is never a power of two).
        // Computing it unconditionally was a real bug (128/1004 cases,
        // 2026-11-07 sweep): pinned truncated RCODE and fired on every
        // code; wide underflowed on sub and wrapped.
        static constexpr bool tail_live = tail && clamp_live;
        static_assert(!tail_live ||
                      ((long long)RANGE << frac_of<T>)
                          < (1ll << (8 * (int)sizeof(elem_t<T>) - 1)),
                      "the tail is live but +r is not representable in T. "
                      "tail_live is supposed to make this impossible -- if it "
                      "fires, the clamp_live/tail_live equivalence has been "
                      "broken");

        // THE FRAC RULE (user decision 2026-12-16): the input format must be
        // able to hold the fit range [-RANGE, RANGE), i.e. frac <= mag -
        // log2(RANGE) (int16: tanh/gelu 13, sigmoid/elu 12; int32: 29/28; an
        // int8 tensor runs as int16 at frac + 8, so 5/4 on the tensor). Above
        // it the clamp is dead and the function only ever sees the centre of
        // its domain (elu at int8 frac 7 sees x in [-1, 1)); it also removes
        // every accumulator overflow found so far (ERR-023 elu int16 frac 15,
        // ERR-026 elu int32 frac 31). Twins: precision_model.max_frac_for
        // (aie4ml, ConfigRefused), act_model.max_frac_for (driver expectation).
        static_assert(is_native_float ||
                      ((long long)RANGE << frac_of<T>) <= (1ll << (8 * (int)sizeof(elem_t<T>) - 1)),
                      "input frac leaves fewer integer bits than the fit range "
                      "[-RANGE, RANGE) needs: frac <= mag - log2(RANGE) "
                      "(int16 tanh/gelu 13, sigmoid/elu 12; int32 29/28; "
                      "int8 tensors 5/4). Use a coarser frac");

        // No table, so these exist only so a graph can read them uniformly --
        // Lut_Graph names store_type unconditionally to size its (unused)
        // parameter vectors.
        static constexpr int lut_size   = 0;
        static constexpr int entry_bytes = 0;
        static constexpr int entry_frac  = 0;
        static constexpr int shift       = 0;
        static constexpr int bias        = 0;
        using store_type = uint16_t;

        // ---- what the kernel reads, all compile-time -------------------
        static constexpr int mag = 8 * (int)sizeof(elem_t<T>) - 1;

        // q[k]: fractional bits of the partial result after step k. The
        // last step is capped at `frac` when there's a tail: gelu/elu add
        // max(x-r,0), so the output must hold x's own magnitude, which the
        // fit alone doesn't know -- without the cap the accumulator
        // saturates before the tail is even added (gelu int32 measured
        // returning 4.0 for x=6.0). Capped at frac-1, not frac, when the
        // tail is live: zero headroom there let the polynomial's boundary
        // overshoot wrap the add's sign (MEASURED: kernel returned -32768
        // where the model saturated to 32767). tanh/sigmoid (no tail) keep
        // the full extra bit the fit earns -- only the unbounded pair is
        // constrained, since only their output has to hold x.
        static constexpr int out_cap = tail_live ? frac - 1 : frac;
        static constexpr int q(int k) {
            const int v = poly_q(Poly<FN, PARAM>::amax[k], mag, acc_bits, frac);
            return (TAIL && k == PARAM && v > out_cap) ? out_cap : v;
        }
        // The right shift narrowing step k's accumulator back to a vector.
        // The product acc*x carries q(k-1)+frac bits; the result wants q(k).
        static constexpr int qshift(int k) { return q(k - 1) + frac - q(k); }

        // The OUTPUT's fractional bits: q after the last step, cap included.
        // Read it, never assume it -- it is 30 for tanh int32 d13 against an
        // input frac of 29, and 28 for elu int32 at frac 28.
        static constexpr int out_q = q(PARAM);

        // ---- the ODD form: f(x) = aconst + x * g(x*x) --------------------
        // For tanh (odd) and sigmoid (odd about 1/2) -- Poly<>::sym says
        // which, measured from the fit. gelu/elu are neither, so `odd` is
        // false for them. Same polynomial as the direct chain (a[j]==c[2j]),
        // but drops MACs spent on polyfit noise (tanh 13 -> square + 7,
        // sigmoid 9 -> 6) and measurably improves fixed-point accuracy since
        // the leading coefficient gets more resolution. Forced false for
        // native float: `sym` depends only on (FN,PARAM), and apply_horner_fp32
        // never uses these members, so there's no restructure benefit there.
        // Forced false when there is a linear tail (gelu/elu) as well: the
        // degree-1 fit of gelu and elu is a straight line, which the measured
        // `sym` calls "odd about a constant" (sym 2), and the odd form has no
        // tail -- the output then stopped at poly(+r) for every x above +r
        // (gelu int16 frac 9 d1: x = 8.0 gave 2.9, not 6.9; ERR-021). The
        // model dispatches on the function (tanh/sigmoid only), so this keeps
        // kernel and model on the same form.
        static constexpr int  sym  = Poly<FN, PARAM>::sym;
        static constexpr bool odd  = (sym != 0) && !is_native_float && !tail;
        static constexpr int  uterms = Poly<FN, PARAM>::uterms;

        // u = x*x reaches r*r: 2*log2(r) integer bits plus one for headroom.
        static constexpr int frac_u = mag - 2 * floor_log2((double)RANGE) - 1;
        static constexpr int usq_shift = 2 * frac - frac_u;   // narrow x*x to frac_u

        // The u-chain's own Q schedule -- same two caps as the direct chain.
        static constexpr int qu(int k) {
            return poly_q(Poly<FN, PARAM>::amax_u[k], mag, acc_bits, frac_u);
        }
        static constexpr int qushift(int k) { return qu(k - 1) + frac_u - qu(k); }

        // Closing narrow for x*g(u), landing on the SAME out_q as the
        // direct chain so nothing downstream has to know which form ran.
        static constexpr int out_shift = frac + qu(uterms - 1) - out_q;

        // sigmoid's 1/2, as a code at out_q. Zero for a purely odd function.
        static constexpr long long uconst() {
            const double v = Poly<FN, PARAM>::aconst * (double)(1ll << out_q);
            return (long long)(v + (v < 0 ? -0.5 : 0.5));
        }

        // Every shift must be a real right shift: a negative one would mean
        // the narrow is actually a widen, which to_vector cannot express.
        static_assert(!odd || usq_shift >= 0,
                      "u = x*x needs a non-negative narrowing shift");
        static_assert(!odd || out_shift >= 0,
                      "the closing x*g(u) needs a non-negative shift");

        // ERR-023: elu degree 1 at int16 frac 15 (the widened int8 frac 7) has a first product c0*x + c1 of
        // about 2.3e9, above the 2^31 of acc32. gen2 wraps (gen1 holds 48 bits and is fine) (negative outputs for x >= 95/128). Measured over
        // the whole int16 code range, every function, frac 0..15, degree 1..13: this is the only overflow.
        static_assert(!has_arch || is_native_float || is_gen1 || !(FN == elu && PARAM == 1 && mag <= 15 && frac >= 15),
                      "elu degree 1 at int16 frac 15 overflows the 32-bit accumulator -- use degree >= 2 or the lut method");

        // c[0] as an integer at q(0) -- the chain's seed.
        static constexpr long long coeff0() {
            const double v = Poly<FN, PARAM>::c[0] * (double)(1ll << q(0));
            return (long long)(v + (v < 0 ? -0.5 : 0.5));
        }

        // c[k] pre-scaled to q(k-1)+frac, so it lines up with acc*x and can be
        // seeded into the same accumulator the MAC writes.
        static constexpr long long coeff_scaled(int k) {
            const double sc = (double)(1ll << (q(k - 1) + frac));
            const double v = Poly<FN, PARAM>::c[k] * sc;
            return (long long)(v + (v < 0 ? -0.5 : 0.5));
        }

        // SPLIT, because aie::vector<int64,N> doesn't exist and an acc64
        // seed can't be broadcast directly -- carry the top 31 significant
        // bits and the shift separately, exact via from_vector.
        static constexpr int coeff_lo_shift(int k) {
            long long v = coeff_scaled(k);
            if (v < 0) v = -v;
            int sh = 0;
            while (v > 0x7FFFFFFFll) { v >>= 1; ++sh; } // is 2,147,483,647, the largest signed int32 value. If the magnitude is larger, it cannot yet be carried in the int32 seed vector.
            return sh;
        }
        static constexpr long long coeff_hi(int k) {
            const long long v = coeff_scaled(k);
            const int sh = coeff_lo_shift(k);
            // Round the discarded low bits rather than truncating them.
            const long long bias = sh > 0 ? (1ll << (sh - 1)) : 0;
            return (v < 0 ? -((-v + bias) >> sh) : ((v + bias) >> sh));
        }

        // ---- the same three, for the u-chain ----------------------------
        static constexpr long long ucoeff0() {
            const double v = Poly<FN, PARAM>::a[0] * (double)(1ll << qu(0));
            return (long long)(v + (v < 0 ? -0.5 : 0.5));
        }
        static constexpr long long ucoeff_scaled(int k) {
            const double sc = (double)(1ll << (qu(k - 1) + frac_u));
            const double v = Poly<FN, PARAM>::a[k] * sc;
            return (long long)(v + (v < 0 ? -0.5 : 0.5));
        }
        static constexpr int ucoeff_lo_shift(int k) {
            long long v = ucoeff_scaled(k);
            if (v < 0) v = -v;
            int sh = 0;
            while (v > 0x7FFFFFFFll) { v >>= 1; ++sh; }
            return sh;
        }
        static constexpr long long ucoeff_hi(int k) {
            const long long v = ucoeff_scaled(k);
            const int sh = ucoeff_lo_shift(k);
            const long long bias = sh > 0 ? (1ll << (sh - 1)) : 0;
            return (v < 0 ? -((-v + bias) >> sh) : ((v + bias) >> sh));
        }

        // ---- forced compile-time evaluation ------------------------------
        // q/qshift/coeff_hi/... above are ordinary constexpr FUNCTIONS: a
        // call site that passes a template-parameter K as a plain function
        // argument (act_horner.hh's xstep/ustep) is still only a candidate
        // for constant-folding, not a guarantee of it -- the standard does
        // not require a constant expression there. MEASURED 2026-11-13:
        // Poly_Eval<gelu, ..., d7> survived the frontend's own -O2 pass with
        // qshift(1..7) still present as real calls into a function that does
        // runtime `double` arithmetic (poly_q/floor_log2 against
        // Poly<FN,PARAM>::amax), which then needed libsoftfloat and
        // overflowed program memory on BOTH gen1 and gen2; the same gap hit
        // gen1 sigmoid d7 too (smaller PM budget, same unfolded call). A
        // variable template's initialiser IS required to be a constant
        // expression, so routing every (fn, degree)-dependent lookup through
        // one of these instead of the bare function closes the gap for good
        // -- it no longer matters whether the backend's optimiser feels like
        // folding it.
        template<int K> static constexpr int       q_v              = q(K);
        template<int K> static constexpr int       qshift_v         = qshift(K);
        template<int K> static constexpr int       qu_v             = qu(K);
        template<int K> static constexpr int       qushift_v        = qushift(K);
        template<int K> static constexpr long long coeff_hi_v       = coeff_hi(K);
        template<int K> static constexpr int       coeff_lo_shift_v = coeff_lo_shift(K);
        template<int K> static constexpr long long ucoeff_hi_v      = ucoeff_hi(K);
        template<int K> static constexpr int       ucoeff_lo_shift_v = ucoeff_lo_shift(K);
        static constexpr long long coeff0_v  = coeff0();
        static constexpr long long ucoeff0_v = ucoeff0();
        static constexpr long long uconst_v  = uconst();
    };

    // ---- Poly_Eval<Cast<INNER,OUTER>>: compose, do not reimplement --------
    // The ENTIRE Q-schedule (q/qshift/coeff*/the odd form) lives on `inner`,
    // a fully ordinary fixed-point Poly_Eval instantiated unmodified -- this
    // specialisation adds nothing to that math, only the I/O-boundary
    // identity (`type` = OUTER) and the conversion contract apply_horner
    // reads (`inner`, `is_cast`). See activation_impl.hh's apply_horner for
    // where aie::to_fixed/aie::to_float actually happen.
    template<int FN, int RANGE, bool TAIL, typename INNER, typename OUTER,
             int METHOD, int PARAM>
    struct Poly_Eval<FN, RANGE, TAIL, Cast<INNER, OUTER>, METHOD, PARAM> {
        static_assert(METHOD == horner, "Poly_Eval is the horner method");
        static_assert(is_fixed<INNER>,
                      "Cast<>'s INNER must be a fixed Q<T,FRAC> -- it is "
                      "the already-measured kernel this reuses unmodified");
        // `bfloat16` is not a declared identifier on a real gen1 KERNEL
        // build at all (adf.h gates it behind !__AIENGINE__), and two-phase
        // lookup resolves a non-dependent name at definition time -- so
        // merely naming the word fails a gen1 build even for a
        // Cast<...,float> instantiation that never selects that branch.
#if !defined(__AIE_ARCH__) || __AIE_ARCH__ != 10
        static_assert(std::is_same_v<OUTER, bfloat16> ||
                      std::is_same_v<OUTER, float>,
                      "Cast<>'s OUTER must be bfloat16 or float -- the "
                      "native type actually at the I/O boundary");
        static_assert(!std::is_same_v<OUTER, bfloat16> || !is_gen1,
                      "bfloat16 Horner is Gen2-only -- gen1 has no "
                      "bfloat16 vector type at all (see dtype_available)");
#else
        static_assert(std::is_same_v<OUTER, float>,
                      "Cast<>'s OUTER must be bfloat16 (gen2) or float -- "
                      "a gen1 build can only ever legally reach this "
                      "specialisation with OUTER=float");
#endif
        static_assert(!has_arch || !std::is_same_v<OUTER, float> || is_gen1,
                      "Act::Cast<..,float> is Gen1-only today, matching "
                      "the native fp32 path (Act::Tanh<float,...>) it is "
                      "being benchmarked against");

        using inner = Poly_Eval<FN, RANGE, TAIL, INNER, horner, PARAM>;

        static constexpr int  fn     = FN;
        static constexpr int  method = horner;
        static constexpr int  rounding   = inner::rounding;
        static constexpr int  saturation = inner::saturation;
        static constexpr int  range  = RANGE;
        using type   = OUTER;
        using format = Cast<INNER, OUTER>;

        static constexpr bool needs_table     = false;
        static constexpr bool residual        = false;
        static constexpr bool folded          = false;
        static constexpr bool is_cast         = true;
        static constexpr bool is_native_float = false;

        static constexpr int  poly   = inner::poly;
        static constexpr int  nterms = inner::nterms;
        static constexpr bool tail   = inner::tail;
        static_assert(TAIL == (FN == gelu || FN == elu),
                      "the linear tail max(x-r,0) is needed exactly for the "
                      "UNBOUNDED activations; tanh and sigmoid saturate, so "
                      "poly(clamp(x)) is already complete for them");

        // No table, so these exist only so a graph can read them uniformly.
        static constexpr int lut_size    = 0;
        static constexpr int entry_bytes = 0;
        static constexpr int entry_frac  = 0;
        static constexpr int shift       = 0;
        static constexpr int bias        = 0;
        using store_type = uint16_t;
    };

    // ---- the six activations ---------------------------------------------
    // Ranges are where the function reaches its asymptote to within the
    // output type's precision (tanh(4)=0.99933, sigmoid(8)=0.99966). elu's
    // range is 8, not 4: at range 4 the clamp entry holds exp(-4)-1=-0.9817
    // against a true limit of -1 (1.8e-02 error); at 8 that gap is 3.4e-04,
    // below bfloat16's own quantum.
    template<typename T, int METHOD = lut, int PARAM = 0>
    using Linear = Simple<linear, T, METHOD, PARAM>;

    template<typename T, int METHOD = lut, int PARAM = 0>
    using Relu = Simple<relu, T, METHOD, PARAM>;

    // ROUTE BY METHOD. A partial specialisation can't key on a member of its
    // own argument, so a small chooser selects instead: `lut` picks the
    // table shape, `horner` picks Poly_Eval; naming neither leaves `type`
    // undefined and fails. PARAM means whatever METHOD needs (table size
    // vs degree), hence the differing defaults below.
    template<int METHOD, typename LUT_SHAPE, typename POLY_SHAPE>
    struct pick;
    template<typename L, typename P> struct pick<lut,    L, P> { using type = L; };
    template<typename L, typename P> struct pick<horner, L, P> { using type = P; };

    // bfloat16 Horner on gen2 is SUGAR for Cast<Q<int16,F>,bfloat16> --
    // direct bfloat16 Horner measures worse than its own fit at every
    // degree, so callers never spell the cast out. Only on the horner
    // branch; lut keeps bare bfloat16 natively.
    constexpr int bf16_cast_frac(int range) { return 15 - floor_log2((double)range); }

    // `bfloat16` can't be named at all on a gen1 KERNEL build:
    // std::conditional_t needs BOTH branches well-formed regardless of
    // which is picked, so the whole alias body must avoid the word on
    // gen1. horner_fmt is the identity there, which is also correct (gen1
    // can never have T=bfloat16).
#if !defined(__AIE_ARCH__) || __AIE_ARCH__ != 10
    template<int RANGE, typename T>
    using horner_fmt = std::conditional_t<std::is_same_v<T, bfloat16>,
                            Cast<Q<int16_t, bf16_cast_frac(RANGE)>, bfloat16>, T>;
#else
    template<int RANGE, typename T>
    using horner_fmt = T;
#endif

    template<typename T, int METHOD = lut,
             int PARAM = (METHOD == lut ? 4096 : 13)>
    using Tanh = typename pick<METHOD,
        Bounded_Lut<tanh, 4, T, METHOD, PARAM>,
        Poly_Eval<tanh, 4, false, horner_fmt<4, T>, METHOD, PARAM>>::type;

    template<typename T, int METHOD = lut,
             int PARAM = (METHOD == lut ? 4096 : 9)>
    using Sigmoid = typename pick<METHOD,
        Bounded_Lut<sigmoid, 8, T, METHOD, PARAM>,
        Poly_Eval<sigmoid, 8, false, horner_fmt<8, T>, METHOD, PARAM>>::type;

    // Folded: half the table, same accuracy. See Residual_Lut.
    // As a polynomial it carries the linear TAIL instead -- see Poly_Eval.
    template<typename T, int METHOD = lut,
             int PARAM = (METHOD == lut ? 2048 : 13)>
    using Gelu = typename pick<METHOD,
        Residual_Lut<gelu, 4, true, T, METHOD, PARAM>,
        Poly_Eval<gelu, 4, true, horner_fmt<4, T>, METHOD, PARAM>>::type;

    // Full width: elu's residual is not even and cannot be folded.
    template<typename T, int METHOD = lut,
             int PARAM = (METHOD == lut ? 4096 : 9)>
    using Elu = typename pick<METHOD,
        Residual_Lut<elu, 8, false, T, METHOD, PARAM>,
        Poly_Eval<elu, 8, true, horner_fmt<8, T>, METHOD, PARAM>>::type;
}

#endif
