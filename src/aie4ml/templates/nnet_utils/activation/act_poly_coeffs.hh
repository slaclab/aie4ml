#ifndef __ACT_POLY_COEFFS_HH__
#define __ACT_POLY_COEFFS_HH__

// Polynomial coefficients for Act::horner, one specialisation per
// (function, degree). GENERATED -- do not hand-edit:
//
//     PYTHONPATH=test python python/hw_support/gen_poly_coeffs.py --fn tanh --degree 13
//
// Split out of activation_functions.hh because it was 273 of its 892 lines and
// is pure data: nothing here is a design decision, and nothing else in the
// project needs to be read to understand it.
//
// THE FIT IS DATATYPE-INDEPENDENT, which is why one table serves int16, int32
// and (eventually) fp32: np.polyfit runs in float64 over [-r, r) and knows
// nothing about the storage type. What IS datatype-dependent is the per-step
// scale, and that is DERIVED from amax[] by Act::poly_q -- so there is no
// second hand-written table to keep in step.
//
// Each entry carries, for the DIRECT chain in x:
//   c[]      coefficients, HIGHEST POWER FIRST (the order Horner consumes)
//   amax[]   max|partial result| after each Horner step -- what poly_q needs
//   nterms   DEG + 1, as a plain member (arithmetic in a REGISTER_PARAMETER
//            extent makes aiecompiler emit process() with no arguments)
//
// and for the ODD form, f(x) = aconst + x*g(x*x):
//   sym      0 none, 1 odd, 2 odd + constant
//   a[]      the odd-power coefficients, a[j] == c[2j]
//   aconst   the x^0 term (sigmoid's 1/2; zero for a purely odd function)
//   amax_u[] max|partial| after each step of the chain in u = x*x
//   uterms   a[]'s length
//
// THE ODD FORM IS A RESTRUCTURE, NOT A REFIT. a[j] is literally c[2j] out of
// the same fit, so it is the SAME polynomial and the fp64 error is identical
// to 7 significant figures -- it just stops spending MACs on coefficients that
// are already zero. Which functions qualify is MEASURED, not assumed, from
// the size of the even-power coefficients:
//
//   tanh      odd          every even-power coeff <= 1.0e-14 (polyfit noise)
//   sigmoid   odd + 1/2    all ~1e-18 except the constant, exactly 0.5, as
//                          sigmoid(x) = 1/2 + 1/2 tanh(x/2) predicts
//   gelu      NEITHER      even-power coeffs reach 3.9e-01
//   elu       NEITHER      1.4e-01
//
// so gelu and elu keep the direct chain. (gelu's RESIDUAL is exactly even,
// which is why the lut folds it, but exploiting that needs a refit in u rather
// than a restructure, and a naive least-squares refit measured WORSE --
// 9.37e-02 against the direct 2.01e-03.)
//
// DEGREE COVERAGE. d1..d13, every degree not just odd ones, for range 4
// (tanh, gelu) and d1..d9 for range 8 (sigmoid, elu) -- dense enough to read
// the accuracy/latency tradeoff as a curve, not six points. Which of those a
// given datatype may actually use is capped by the Q headroom, not by the
// fit -- see Act::poly_max_degree.
//
// To add a degree, run the generator and paste. To add an ACTIVATION, add its
// specialisations here and a Poly_Eval alias in activation_functions.hh.

namespace Act {

    // Declared in activation_functions.hh, which includes this file after the
    // declaration so these specialisations can attach to it.

    // ---- tanh, degree 1 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 4.237e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 1
    template<> struct Poly<tanh, 1> {
        static constexpr int nterms = 2;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[2] = {
             3.5575537757e-01,  1.6634903371e-18,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [16, 14]
        //   int32/acc64 Q3.29 -> q [32, 30]
        static constexpr double amax[2] = {
             3.5575537757e-01,  1.4230215103e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 4.237e-01 against the direct 4.237e-01.
        // 1 MACs -> 1 square + 0 MACs + 1 multiply = 2 ops.
        // Dropped even-power coeffs peak at 0.0e+00.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             3.5575537757e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [16]
        //   int32 Q.26 -> q [32]
        static constexpr double amax_u[1] = {
             3.5575537757e-01,
        };
    };
    // ---- tanh, degree 2 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 4.237e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 2
    template<> struct Poly<tanh, 2> {
        static constexpr int nterms = 3;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[3] = {
             1.0469647562e-17,  3.5575537757e-01,  0.0000000000e+00,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 16, 14]
        //   int32/acc64 Q3.29 -> q [33, 32, 30]
        static constexpr double amax[3] = {
             1.0469647562e-17,  3.5575537757e-01,  1.4230215103e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 4.237e-01 against the direct 4.237e-01.
        // 2 MACs -> 1 square + 0 MACs + 1 multiply = 2 ops.
        // Dropped even-power coeffs peak at 1.0e-17.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             3.5575537757e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [16]
        //   int32 Q.26 -> q [32]
        static constexpr double amax_u[1] = {
             3.5575537757e-01,
        };
    };
    // ---- tanh, degree 3 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 2.284e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 3
    template<> struct Poly<tanh, 3> {
        static constexpr int nterms = 4;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[4] = {
            -2.5480649544e-02,  2.0236479469e-17,  6.0042933589e-01, -1.7875354690e-17,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 31, 30]
        static constexpr double amax[4] = {
             2.5480649544e-02,  1.0192259818e-01,  6.0042932981e-01,  1.1218523978e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 2.284e-01 against the direct 2.284e-01.
        // 3 MACs -> 1 square + 1 MACs + 1 multiply = 3 ops.
        // Dropped even-power coeffs peak at 2.0e-17.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 2;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[2] = {
            -2.5480649544e-02,  6.0042933589e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 15]
        //   int32 Q.26 -> q [36, 31]
        static constexpr double amax_u[2] = {
             2.5480649544e-02,  6.0042933589e-01,
        };
    };
    // ---- tanh, degree 4 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 2.284e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 4
    template<> struct Poly<tanh, 4> {
        static constexpr int nterms = 5;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[5] = {
            -6.9614854431e-18, -2.5480649544e-02,  7.4503994444e-17,  6.0042933589e-01,
            -9.6146012242e-17,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 31, 30]
        static constexpr double amax[5] = {
             6.9614854431e-18,  2.5480649544e-02,  1.0192259818e-01,  6.0042932981e-01,
             1.1218523978e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 2.284e-01 against the direct 2.284e-01.
        // 4 MACs -> 1 square + 1 MACs + 1 multiply = 3 ops.
        // Dropped even-power coeffs peak at 7.5e-17.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 2;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[2] = {
            -2.5480649544e-02,  6.0042933589e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 15]
        //   int32 Q.26 -> q [36, 31]
        static constexpr double amax_u[2] = {
             2.5480649544e-02,  6.0042933589e-01,
        };
    };
    // ---- tanh, degree 5 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 1.225e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 5
    template<> struct Poly<tanh, 5> {
        static constexpr int nterms = 6;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[6] = {
             2.7014642445e-03, -5.8004094759e-19, -7.3518402799e-02,  3.9193724911e-17,
             7.6517040127e-01,  1.0752539749e-17,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 31, 30]
        static constexpr double amax[6] = {
             2.7014642445e-03,  1.0805856978e-02,  7.3518402155e-02,  1.4761911284e-01,
             7.6517038374e-01,  1.1218032123e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 1.225e-01 against the direct 1.225e-01.
        // 5 MACs -> 1 square + 2 MACs + 1 multiply = 4 ops.
        // Dropped even-power coeffs peak at 3.9e-17.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 3;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[3] = {
             2.7014642445e-03, -7.3518402799e-02,  7.6517040127e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 18, 15]
        //   int32 Q.26 -> q [36, 34, 31]
        static constexpr double amax_u[3] = {
             2.7014642445e-03,  7.3518402799e-02,  7.6517040127e-01,
        };
    };
    // ---- tanh, degree 6 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 1.225e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 6
    template<> struct Poly<tanh, 6> {
        static constexpr int nterms = 7;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[7] = {
            -3.3732830633e-18,  2.7014642445e-03,  6.8358189492e-17, -7.3518402799e-02,
            -1.9115296548e-16,  7.6517040127e-01, -1.0256582798e-16,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 31, 30]
        static constexpr double amax[7] = {
             3.3732830633e-18,  2.7014642445e-03,  1.0805856978e-02,  7.3518402155e-02,
             1.4761911284e-01,  7.6517038374e-01,  1.1218032123e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 1.225e-01 against the direct 1.225e-01.
        // 6 MACs -> 1 square + 2 MACs + 1 multiply = 4 ops.
        // Dropped even-power coeffs peak at 1.9e-16.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 3;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[3] = {
             2.7014642445e-03, -7.3518402799e-02,  7.6517040127e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 18, 15]
        //   int32 Q.26 -> q [36, 34, 31]
        static constexpr double amax_u[3] = {
             2.7014642445e-03,  7.3518402799e-02,  7.6517040127e-01,
        };
    };
    // ---- tanh, degree 7 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 6.411e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 7
    template<> struct Poly<tanh, 7> {
        static constexpr int nterms = 8;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[8] = {
            -3.0612577151e-04,  6.9054015527e-19,  1.0615568378e-02, -2.8272158359e-18,
            -1.3108956493e-01, -2.0424765713e-17,  8.6754410008e-01, -3.6354900156e-17,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 31, 30]
        static constexpr double amax[8] = {
             3.0612577151e-04,  1.2245030861e-03,  1.0615568305e-02,  2.4060964569e-02,
             1.3108956240e-01,  1.9225883853e-01,  8.6754406882e-01,  1.0272509832e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 6.411e-02 against the direct 6.411e-02.
        // 7 MACs -> 1 square + 3 MACs + 1 multiply = 5 ops.
        // Dropped even-power coeffs peak at 2.0e-17.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 4;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[4] = {
            -3.0612577151e-04,  1.0615568378e-02, -1.3108956493e-01,  8.6754410008e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 20, 17, 15]
        //   int32 Q.26 -> q [36, 36, 33, 31]
        static constexpr double amax_u[4] = {
             3.0612577151e-04,  1.0615568378e-02,  1.3108956493e-01,  8.6754410008e-01,
        };
    };
    // ---- tanh, degree 8 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 6.411e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 8
    template<> struct Poly<tanh, 8> {
        static constexpr int nterms = 9;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[9] = {
            -7.6604054721e-19, -3.0612577151e-04,  1.1134157065e-17,  1.0615568378e-02,
             2.0603568111e-18, -1.3108956493e-01, -1.3730594952e-16,  8.6754410008e-01,
            -9.7480704083e-17,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 31, 30]
        static constexpr double amax[9] = {
             7.6604054721e-19,  3.0612577151e-04,  1.2245030861e-03,  1.0615568305e-02,
             2.4060964569e-02,  1.3108956240e-01,  1.9225883853e-01,  8.6754406882e-01,
             1.0272509832e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 6.411e-02 against the direct 6.411e-02.
        // 8 MACs -> 1 square + 3 MACs + 1 multiply = 5 ops.
        // Dropped even-power coeffs peak at 1.4e-16.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 4;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[4] = {
            -3.0612577151e-04,  1.0615568378e-02, -1.3108956493e-01,  8.6754410008e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 20, 17, 15]
        //   int32 Q.26 -> q [36, 36, 33, 31]
        static constexpr double amax_u[4] = {
             3.0612577151e-04,  1.0615568378e-02,  1.3108956493e-01,  8.6754410008e-01,
        };
    };
    // ---- tanh, degree 9 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 3.285e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 9
    template<> struct Poly<tanh, 9> {
        static constexpr int nterms = 10;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[10] = {
             3.5277502101e-05, -2.4211157543e-18, -1.5017019861e-03,  2.4450640934e-17,
             2.4009286611e-02, -1.3439173336e-16, -1.8605154808e-01,  3.6406708453e-15,
             9.2751724283e-01, -8.5336253839e-15,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 33, 31, 30]
        static constexpr double amax[10] = {
             3.5277502101e-05,  1.4111000841e-04,  1.5017019777e-03,  3.7711588705e-03,
             2.4009286253e-02,  4.0343183860e-02,  1.8605154236e-01,  2.2359506885e-01,
             9.2751719846e-01,  1.0321795542e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 3.285e-02 against the direct 3.285e-02.
        // 9 MACs -> 1 square + 4 MACs + 1 multiply = 6 ops.
        // Dropped even-power coeffs peak at 3.6e-15.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 5;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[5] = {
             3.5277502101e-05, -1.5017019861e-03,  2.4009286611e-02, -1.8605154808e-01,
             9.2751724283e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 20, 20, 17, 15]
        //   int32 Q.26 -> q [36, 36, 36, 33, 31]
        static constexpr double amax_u[5] = {
             3.5277502101e-05,  1.5017019861e-03,  2.4009286611e-02,  1.8605154808e-01,
             9.2751724283e-01,
        };
    };
    // ---- tanh, degree 10 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 3.285e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 10
    template<> struct Poly<tanh, 10> {
        static constexpr int nterms = 11;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[11] = {
            -5.1867253790e-19,  3.5277502101e-05,  1.9443420732e-17, -1.5017019861e-03,
            -2.6372758741e-16,  2.4009286611e-02,  1.5711108878e-15, -1.8605154808e-01,
            -4.1189672627e-15,  9.2751724283e-01,  3.6744335754e-15,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 33, 33, 31, 30]
        static constexpr double amax[11] = {
             5.1867253790e-19,  3.5277502101e-05,  1.4111000841e-04,  1.5017019777e-03,
             3.7711588705e-03,  2.4009286253e-02,  4.0343183860e-02,  1.8605154236e-01,
             2.2359506885e-01,  9.2751719846e-01,  1.0321795542e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 3.285e-02 against the direct 3.285e-02.
        // 10 MACs -> 1 square + 4 MACs + 1 multiply = 6 ops.
        // Dropped even-power coeffs peak at 4.1e-15.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 5;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[5] = {
             3.5277502101e-05, -1.5017019861e-03,  2.4009286611e-02, -1.8605154808e-01,
             9.2751724283e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 20, 20, 17, 15]
        //   int32 Q.26 -> q [36, 36, 36, 33, 31]
        static constexpr double amax_u[5] = {
             3.5277502101e-05,  1.5017019861e-03,  2.4009286611e-02,  1.8605154808e-01,
             9.2751724283e-01,
        };
    };
    // ---- tanh, degree 11 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 1.656e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 11
    template<> struct Poly<tanh, 11> {
        static constexpr int nterms = 12;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[12] = {
            -4.0851134776e-06,  5.4025951626e-20,  2.0650491637e-04, -2.2439824237e-18,
            -4.0977813948e-03,  2.2778307650e-17,  4.1117034930e-02,  3.3567558453e-18,
            -2.3168332228e-01, -5.5079388007e-16,  9.6122276013e-01,  1.7862724606e-16,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 31, 30]
        static constexpr double amax[12] = {
             4.0851134776e-06,  1.6340453910e-05,  2.0650491539e-04,  5.6457240291e-04,
             4.0977813456e-03,  7.7210021227e-03,  4.1117033953e-02,  5.6628221375e-02,
             2.3168331248e-01,  2.4285141959e-01,  9.6122270488e-01,  1.0061049148e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 1.656e-02 against the direct 1.656e-02.
        // 11 MACs -> 1 square + 5 MACs + 1 multiply = 7 ops.
        // Dropped even-power coeffs peak at 5.5e-16.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 6;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[6] = {
            -4.0851134776e-06,  2.0650491637e-04, -4.0977813948e-03,  4.1117034930e-02,
            -2.3168332228e-01,  9.6122276013e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 20, 20, 19, 17, 15]
        //   int32 Q.26 -> q [36, 36, 36, 35, 33, 31]
        static constexpr double amax_u[6] = {
             4.0851134776e-06,  2.0650491637e-04,  4.0977813948e-03,  4.1117034930e-02,
             2.3168332228e-01,  9.6122276013e-01,
        };
    };
    // ---- tanh, degree 12 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 1.656e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 12
    template<> struct Poly<tanh, 12> {
        static constexpr int nterms = 13;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[13] = {
            -3.4340009396e-19, -4.0851134776e-06,  1.5407266639e-17,  2.0650491637e-04,
            -2.6358260211e-16, -4.0977813948e-03,  2.1490529459e-15,  4.1117034930e-02,
            -8.3348466730e-15, -2.3168332228e-01,  1.2160960337e-14,  9.6122276013e-01,
            -2.5252078012e-15,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 31, 30]
        static constexpr double amax[13] = {
             3.4340009396e-19,  4.0851134776e-06,  1.6340453910e-05,  2.0650491539e-04,
             5.6457240291e-04,  4.0977813456e-03,  7.7210021227e-03,  4.1117033953e-02,
             5.6628221375e-02,  2.3168331248e-01,  2.4285141959e-01,  9.6122270488e-01,
             1.0061049148e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 1.656e-02 against the direct 1.656e-02.
        // 12 MACs -> 1 square + 5 MACs + 1 multiply = 7 ops.
        // Dropped even-power coeffs peak at 1.2e-14.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 6;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[6] = {
            -4.0851134776e-06,  2.0650491637e-04, -4.0977813948e-03,  4.1117034930e-02,
            -2.3168332228e-01,  9.6122276013e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 20, 20, 19, 17, 15]
        //   int32 Q.26 -> q [36, 36, 36, 35, 33, 31]
        static constexpr double amax_u[6] = {
             4.0851134776e-06,  2.0650491637e-04,  4.0977813948e-03,  4.1117034930e-02,
             2.3168332228e-01,  9.6122276013e-01,
        };
    };
    // ---- tanh, degree 13 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 8.246e-03 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn tanh --degree 13
    template<> struct Poly<tanh, 13> {
        static constexpr int nterms = 14;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[14] = {
             4.7378966354e-07, -3.0650903910e-19, -2.7742450402e-05,  1.1656226219e-17,
             6.5919020773e-04, -1.7937355808e-16, -8.2376255948e-03,  1.4557341590e-15,
             5.9423957852e-02, -6.5865164611e-15, -2.6615179752e-01,  1.0221916522e-14,
             9.7961041967e-01, -5.3160667776e-15,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 16, 16, 15, 14]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 32, 32, 31, 30]
        static constexpr double amax[14] = {
             4.7378966354e-07,  1.8951586542e-06,  2.7742450289e-05,  8.0647263141e-05,
             6.5919020111e-04,  1.3666175905e-03,  8.2376254376e-03,  1.2753485461e-02,
             5.9423955887e-02,  7.0808718109e-02,  2.6615178335e-01,  2.5354907718e-01,
             9.7961035619e-01,  1.0075749515e+00,
        };
        // ---- odd form: f(x) = x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 8.246e-03 against the direct 8.246e-03.
        // 13 MACs -> 1 square + 6 MACs + 1 multiply = 8 ops.
        // Dropped even-power coeffs peak at 1.0e-14.
        static constexpr int    sym    = 1;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 7;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[7] = {
             4.7378966354e-07, -2.7742450402e-05,  6.5919020773e-04, -8.2376255948e-03,
             5.9423957852e-02, -2.6615179752e-01,  9.7961041967e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [20, 20, 20, 20, 19, 16, 15]
        //   int32 Q.26 -> q [36, 36, 36, 36, 35, 32, 31]
        static constexpr double amax_u[7] = {
             4.7378966354e-07,  2.7742450402e-05,  6.5919020773e-04,  8.2376255948e-03,
             5.9423957852e-02,  2.6615179752e-01,  9.7961041967e-01,
        };
    };
    // ---- gelu, degree 1 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 1.062e+00 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 1
    template<> struct Poly<gelu, 1> {
        static constexpr int nterms = 2;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[2] = {
             5.0000000000e-01,  9.3763722480e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [15, 13]
        //   int32/acc64 Q3.29 -> q [31, 29]
        static constexpr double amax[2] = {
             5.0000000000e-01,  2.9376372248e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 1.062e+00 against the direct 1.062e+00.
        // 1 MACs -> 1 square + 0 MACs + 1 multiply = 2 ops.
        // Dropped even-power coeffs peak at 0.0e+00.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  9.3763722480e-01;
        static constexpr double a[1] = {
             5.0000000000e-01,
        };
        // u = x*x reaches r*r = 16, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.10 -> q [15]
        //   int32 Q.26 -> q [31]
        static constexpr double amax_u[1] = {
             5.0000000000e-01,
        };
    };
    // ---- gelu, degree 2 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 2.998e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 2
    template<> struct Poly<gelu, 2> {
        static constexpr int nterms = 3;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[3] = {
             1.2770306547e-01,  5.0000000000e-01,  2.5638790864e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 14, 12]
        //   int32/acc64 Q3.29 -> q [33, 30, 28]
        static constexpr double amax[3] = {
             1.2770306547e-01,  1.0108122619e+00,  4.2996369561e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 2.6e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 3 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 2.998e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 3
    template<> struct Poly<gelu, 3> {
        static constexpr int nterms = 4;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[4] = {
            -9.7900456287e-17,  1.2770306547e-01,  5.0000000000e-01,  2.5638790864e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 14, 12]
        //   int32/acc64 Q3.29 -> q [33, 33, 30, 28]
        static constexpr double amax[4] = {
             9.7900456287e-17,  1.2770306547e-01,  1.0108122619e+00,  4.2996369561e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 2.6e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 4 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 1.359e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 4
    template<> struct Poly<gelu, 4> {
        static constexpr int nterms = 5;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[5] = {
            -7.4508738516e-03, -2.6226386110e-17,  2.2991142338e-01,  5.0000000000e-01,
             9.2814617342e-02,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 15, 13]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 31, 29]
        static constexpr double amax[5] = {
             7.4508738516e-03,  2.9803495407e-02,  2.2991142160e-01,  9.9156995556e-01,
             3.8639736854e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 2.3e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 5 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 1.359e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 5
    template<> struct Poly<gelu, 5> {
        static constexpr int nterms = 6;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[6] = {
             5.3670957645e-18, -7.4508738516e-03, -5.5245189501e-17,  2.2991142338e-01,
             5.0000000000e-01,  9.2814617342e-02,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 15, 13]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 31, 29]
        static constexpr double amax[6] = {
             5.3670957645e-18,  7.4508738516e-03,  2.9803495407e-02,  2.2991142160e-01,
             9.9156995556e-01,  3.8639736854e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 2.3e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 6 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 5.835e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 6
    template<> struct Poly<gelu, 6> {
        static constexpr int nterms = 7;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[7] = {
             6.8595283849e-04,  5.5875511963e-18, -2.2420769833e-02, -9.1312010435e-17,
             3.0977035035e-01,  5.0000000000e-01,  3.1954874960e-02,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 16, 14, 12]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 32, 30, 28]
        static constexpr double amax[7] = {
             6.8595283849e-04,  2.7438113539e-03,  2.2420769669e-02,  4.9337457442e-02,
             3.0977034500e-01,  1.0065678387e+00,  4.0582262299e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 3.1e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 7 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 5.835e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 7
    template<> struct Poly<gelu, 7> {
        static constexpr int nterms = 8;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[8] = {
            -3.2953918505e-19,  6.8595283849e-04, -4.6282737384e-18, -2.2420769833e-02,
             9.0596537488e-17,  3.0977035035e-01,  5.0000000000e-01,  3.1954874960e-02,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 16, 14, 12]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 32, 30, 28]
        static constexpr double amax[8] = {
             3.2953918505e-19,  6.8595283849e-04,  2.7438113539e-03,  2.2420769669e-02,
             4.9337457442e-02,  3.0977034500e-01,  1.0065678387e+00,  4.0582262299e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 3.1e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 8 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 2.185e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 8
    template<> struct Poly<gelu, 8> {
        static constexpr int nterms = 9;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[9] = {
            -6.1737860951e-05, -1.2803659120e-18,  2.5303066844e-03,  2.0935162013e-17,
            -3.9449726612e-02, -7.0558304186e-17,  3.5932121436e-01,  5.0000000000e-01,
             9.9268986876e-03,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 16, 15, 13]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 32, 31, 29]
        static constexpr double amax[9] = {
             6.1737860951e-05,  2.4695144381e-04,  2.5303066697e-03,  6.2349369799e-03,
             3.9449726009e-02,  6.5577010746e-02,  3.5932120495e-01,  9.9977589163e-01,
             3.9780200397e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 3.6e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 9 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 2.185e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 9
    template<> struct Poly<gelu, 9> {
        static constexpr int nterms = 10;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[10] = {
             6.4512797419e-20, -6.1737860951e-05, -5.9854823940e-18,  2.5303066844e-03,
             1.4502433674e-16, -3.9449726612e-02, -1.0189356288e-15,  3.5932121436e-01,
             5.0000000000e-01,  9.9268986876e-03,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 16, 15, 13]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 32, 31, 29]
        static constexpr double amax[10] = {
             6.4512797419e-20,  6.1737860951e-05,  2.4695144381e-04,  2.5303066697e-03,
             6.2349369799e-03,  3.9449726009e-02,  6.5577010746e-02,  3.5932120495e-01,
             9.9977589163e-01,  3.9780200397e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 3.6e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 10 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 7.086e-03 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 10
    template<> struct Poly<gelu, 10> {
        static constexpr int nterms = 11;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[11] = {
             5.0068829900e-06, -5.7503426635e-19, -2.5151861886e-04,  1.4304268192e-17,
             5.0315566987e-03, -9.3877369916e-17, -5.2792977559e-02,  4.6776612760e-17,
             3.8396091099e-01,  5.0000000000e-01,  2.7572404501e-03,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 17, 16, 14, 12]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 33, 32, 30, 28]
        static constexpr double amax[11] = {
             5.0068829900e-06,  2.0027531960e-05,  2.5151861767e-04,  6.8563396408e-04,
             5.0315566387e-03,  9.5408121829e-03,  5.2792976360e-02,  7.4897746831e-02,
             3.8396089840e-01,  1.0010504228e+00,  4.0069589315e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 3.8e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 11 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 7.086e-03 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 11
    template<> struct Poly<gelu, 11> {
        static constexpr int nterms = 12;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[12] = {
            -5.3463429796e-20,  5.0068829900e-06,  3.5444237120e-18, -2.5151861886e-04,
            -7.7596173930e-17,  5.0315566987e-03,  7.3599097657e-16, -5.2792977559e-02,
            -2.5994449876e-15,  3.8396091099e-01,  5.0000000000e-01,  2.7572404501e-03,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 17, 17, 16, 14, 12]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 33, 33, 32, 30, 28]
        static constexpr double amax[12] = {
             5.3463429796e-20,  5.0068829900e-06,  2.0027531960e-05,  2.5151861767e-04,
             6.8563396408e-04,  5.0315566387e-03,  9.5408121829e-03,  5.2792976360e-02,
             7.4897746831e-02,  3.8396089840e-01,  1.0010504228e+00,  4.0069589315e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 3.8e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 12 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 2.007e-03 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 12
    template<> struct Poly<gelu, 12> {
        static constexpr int nterms = 13;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[13] = {
            -3.6068609231e-07, -1.0416515193e-19,  2.1571112043e-05,  3.4546633652e-18,
            -5.3554597635e-04, -4.0485384877e-17,  7.2644556144e-03,  2.1721758148e-16,
            -6.0675715965e-02, -6.1665781458e-16,  3.9405327249e-01,  5.0000000000e-01,
             6.8650850503e-04,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 16, 14, 13]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 32, 31, 29]
        static constexpr double amax[13] = {
             3.6068609231e-07,  1.4427443692e-06,  2.1571111957e-05,  6.3200538263e-05,
             5.3554597120e-04,  1.1396369972e-03,  7.2644554867e-03,  1.1811531494e-02,
             6.0675714233e-02,  7.8948986153e-02,  3.9405325802e-01,  9.9998298918e-01,
             3.9978665745e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 3.9e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- gelu, degree 13 ----
    // np.polyfit over [-4, 4), 8192 points, float64.
    // fp64 fit max abs err 2.007e-03 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn gelu --degree 13
    template<> struct Poly<gelu, 13> {
        static constexpr int nterms = 14;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[14] = {
            -5.7905582690e-20, -3.6068609231e-07,  2.3859610931e-18,  2.1571112043e-05,
            -3.3530775066e-17, -5.3554597635e-04,  1.7726610998e-16,  7.2644556144e-03,
            -1.1742513449e-16, -6.0675715965e-02, -1.1723953605e-15,  3.9405327249e-01,
             5.0000000000e-01,  6.8650850503e-04,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q3.13 -> q [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 16, 14, 13]
        //   int32/acc64 Q3.29 -> q [33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 32, 31, 29]
        static constexpr double amax[14] = {
             5.7905582690e-20,  3.6068609231e-07,  1.4427443693e-06,  2.1571111957e-05,
             6.3200538263e-05,  5.3554597120e-04,  1.1396369972e-03,  7.2644554867e-03,
             1.1811531494e-02,  6.0675714233e-02,  7.8948986153e-02,  3.9405325802e-01,
             9.9998298918e-01,  3.9978665745e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // gelu is neither odd nor even -- its even-power
        // coefficients reach 3.9e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- sigmoid, degree 1 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 2.118e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn sigmoid --degree 1
    template<> struct Poly<sigmoid, 1> {
        static constexpr int nterms = 2;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[2] = {
             8.8938844392e-02,  5.0000000000e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 14]
        //   int32/acc64 Q4.28 -> q [34, 30]
        static constexpr double amax[2] = {
             8.8938844392e-02,  1.2115107551e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 2.118e-01 against the direct 2.118e-01.
        // 1 MACs -> 1 square + 0 MACs + 1 multiply = 2 ops.
        // Dropped even-power coeffs peak at 0.0e+00.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  5.0000000000e-01;
        static constexpr double a[1] = {
             8.8938844392e-02,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [18]
        //   int32 Q.24 -> q [34]
        static constexpr double amax_u[1] = {
             8.8938844392e-02,
        };
    };
    // ---- sigmoid, degree 2 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 2.118e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn sigmoid --degree 2
    template<> struct Poly<sigmoid, 2> {
        static constexpr int nterms = 3;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[3] = {
             1.1358436390e-18,  8.8938844392e-02,  5.0000000000e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 14]
        //   int32/acc64 Q4.28 -> q [34, 34, 30]
        static constexpr double amax[3] = {
             1.1358436390e-18,  8.8938844392e-02,  1.2115107551e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 2.118e-01 against the direct 2.118e-01.
        // 2 MACs -> 1 square + 0 MACs + 1 multiply = 2 ops.
        // Dropped even-power coeffs peak at 1.1e-18.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  5.0000000000e-01;
        static constexpr double a[1] = {
             8.8938844392e-02,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [18]
        //   int32 Q.24 -> q [34]
        static constexpr double amax_u[1] = {
             8.8938844392e-02,
        };
    };
    // ---- sigmoid, degree 3 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 1.142e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn sigmoid --degree 3
    template<> struct Poly<sigmoid, 3> {
        static constexpr int nterms = 4;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[4] = {
            -1.5925405965e-03, -2.9547783023e-18,  1.5010733397e-01,  5.0000000000e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 17, 14]
        //   int32/acc64 Q4.28 -> q [34, 34, 33, 30]
        static constexpr double amax[4] = {
             1.5925405965e-03,  1.2740324772e-02,  1.5010733245e-01,  1.0609261989e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 1.142e-01 against the direct 1.142e-01.
        // 3 MACs -> 1 square + 1 MACs + 1 multiply = 3 ops.
        // Dropped even-power coeffs peak at 3.0e-18.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 2;
        static constexpr double aconst =  5.0000000000e-01;
        static constexpr double a[2] = {
            -1.5925405965e-03,  1.5010733397e-01,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [22, 17]
        //   int32 Q.24 -> q [38, 33]
        static constexpr double amax_u[2] = {
             1.5925405965e-03,  1.5010733397e-01,
        };
    };
    // ---- sigmoid, degree 4 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 1.142e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn sigmoid --degree 4
    template<> struct Poly<sigmoid, 4> {
        static constexpr int nterms = 5;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[5] = {
             2.1996931166e-19, -1.5925405965e-03, -3.7946455071e-18,  1.5010733397e-01,
             5.0000000000e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 17, 14]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 33, 30]
        static constexpr double amax[5] = {
             2.1996931166e-19,  1.5925405965e-03,  1.2740324772e-02,  1.5010733245e-01,
             1.0609261989e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 1.142e-01 against the direct 1.142e-01.
        // 4 MACs -> 1 square + 1 MACs + 1 multiply = 3 ops.
        // Dropped even-power coeffs peak at 3.8e-18.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 2;
        static constexpr double aconst =  5.0000000000e-01;
        static constexpr double a[2] = {
            -1.5925405965e-03,  1.5010733397e-01,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [22, 17]
        //   int32 Q.24 -> q [38, 33]
        static constexpr double amax_u[2] = {
             1.5925405965e-03,  1.5010733397e-01,
        };
    };
    // ---- sigmoid, degree 5 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 6.124e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn sigmoid --degree 5
    template<> struct Poly<sigmoid, 5> {
        static constexpr int nterms = 6;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[6] = {
             4.2210378820e-05,  3.2669634817e-19, -4.5949001749e-03, -9.9930272219e-19,
             1.9129260032e-01,  5.0000000000e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 17, 14]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 33, 30]
        static constexpr double amax[6] = {
             4.2210378820e-05,  3.3768303056e-04,  4.5949001347e-03,  1.8452389105e-02,
             1.9129259594e-01,  1.0609016062e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 6.124e-02 against the direct 6.124e-02.
        // 5 MACs -> 1 square + 2 MACs + 1 multiply = 4 ops.
        // Dropped even-power coeffs peak at 1.0e-18.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 3;
        static constexpr double aconst =  5.0000000000e-01;
        static constexpr double a[3] = {
             4.2210378820e-05, -4.5949001749e-03,  1.9129260032e-01,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [22, 22, 17]
        //   int32 Q.24 -> q [38, 38, 33]
        static constexpr double amax_u[3] = {
             4.2210378820e-05,  4.5949001749e-03,  1.9129260032e-01,
        };
    };
    // ---- sigmoid, degree 6 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 6.124e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn sigmoid --degree 6
    template<> struct Poly<sigmoid, 6> {
        static constexpr int nterms = 7;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[7] = {
            -6.2378739335e-21,  4.2210378820e-05,  8.2748463801e-19, -4.5949001749e-03,
             1.1846701458e-17,  1.9129260032e-01,  5.0000000000e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 18, 17, 14]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 34, 33, 30]
        static constexpr double amax[7] = {
             6.2378739335e-21,  4.2210378820e-05,  3.3768303056e-04,  4.5949001347e-03,
             1.8452389105e-02,  1.9129259594e-01,  1.0609016062e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 6.124e-02 against the direct 6.124e-02.
        // 6 MACs -> 1 square + 2 MACs + 1 multiply = 4 ops.
        // Dropped even-power coeffs peak at 1.2e-17.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 3;
        static constexpr double aconst =  5.0000000000e-01;
        static constexpr double a[3] = {
             4.2210378820e-05, -4.5949001749e-03,  1.9129260032e-01,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [22, 22, 17]
        //   int32 Q.24 -> q [38, 38, 33]
        static constexpr double amax_u[3] = {
             4.2210378820e-05,  4.5949001749e-03,  1.9129260032e-01,
        };
    };
    // ---- sigmoid, degree 7 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 3.205e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn sigmoid --degree 7
    template<> struct Poly<sigmoid, 7> {
        static constexpr int nterms = 8;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[8] = {
            -1.1958037950e-06,  2.1579379852e-21,  1.6586825590e-04,  1.4153125700e-19,
            -8.1930978083e-03,  5.0272693206e-18,  2.1688602502e-01,  5.0000000000e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 18, 18, 17, 14]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 34, 34, 33, 30]
        static constexpr double amax[8] = {
             1.1958037950e-06,  9.5664303598e-06,  1.6586825476e-04,  7.5190514279e-04,
             8.1930976501e-03,  2.4032354816e-02,  2.1688601721e-01,  1.0136254916e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 3.205e-02 against the direct 3.205e-02.
        // 7 MACs -> 1 square + 3 MACs + 1 multiply = 5 ops.
        // Dropped even-power coeffs peak at 5.0e-18.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 4;
        static constexpr double aconst =  5.0000000000e-01;
        static constexpr double a[4] = {
            -1.1958037950e-06,  1.6586825590e-04, -8.1930978083e-03,  2.1688602502e-01,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [22, 22, 21, 17]
        //   int32 Q.24 -> q [38, 38, 37, 33]
        static constexpr double amax_u[4] = {
             1.1958037950e-06,  1.6586825590e-04,  8.1930978083e-03,  2.1688602502e-01,
        };
    };
    // ---- sigmoid, degree 8 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 3.205e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn sigmoid --degree 8
    template<> struct Poly<sigmoid, 8> {
        static constexpr int nterms = 9;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[9] = {
            -1.0111439436e-21, -1.1958037950e-06,  7.2093429212e-20,  1.6586825590e-04,
            -1.4148310143e-18, -8.1930978083e-03,  2.5758430979e-17,  2.1688602502e-01,
             5.0000000000e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 18, 18, 18, 17, 14]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 34, 34, 34, 33, 30]
        static constexpr double amax[9] = {
             1.0111439436e-21,  1.1958037950e-06,  9.5664303598e-06,  1.6586825476e-04,
             7.5190514279e-04,  8.1930976501e-03,  2.4032354816e-02,  2.1688601721e-01,
             1.0136254916e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 3.205e-02 against the direct 3.205e-02.
        // 8 MACs -> 1 square + 3 MACs + 1 multiply = 5 ops.
        // Dropped even-power coeffs peak at 2.6e-17.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 4;
        static constexpr double aconst =  5.0000000000e-01;
        static constexpr double a[4] = {
            -1.1958037950e-06,  1.6586825590e-04, -8.1930978083e-03,  2.1688602502e-01,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [22, 22, 21, 17]
        //   int32 Q.24 -> q [38, 38, 37, 33]
        static constexpr double amax_u[4] = {
             1.1958037950e-06,  1.6586825590e-04,  8.1930978083e-03,  2.1688602502e-01,
        };
    };
    // ---- sigmoid, degree 9 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 1.643e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn sigmoid --degree 9
    template<> struct Poly<sigmoid, 9> {
        static constexpr int nterms = 10;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[10] = {
             3.4450685646e-08, -2.1845505842e-21, -5.8660233832e-06, -1.0030099571e-19,
             3.7514510330e-04,  5.5990942664e-18, -1.1628221755e-02,  3.6889499175e-16,
             2.3187931071e-01,  5.0000000000e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 18, 18, 18, 18, 17, 14]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 34, 34, 34, 34, 33, 30]
        static constexpr double amax[10] = {
             3.4450685646e-08,  2.7560548517e-07,  5.8660233503e-06,  2.9462178676e-05,
             3.7514509770e-04,  1.2607244956e-03,  1.1628221397e-02,  2.7949383606e-02,
             2.3187929961e-01,  1.0160897771e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 1.643e-02 against the direct 1.643e-02.
        // 9 MACs -> 1 square + 4 MACs + 1 multiply = 6 ops.
        // Dropped even-power coeffs peak at 3.7e-16.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 5;
        static constexpr double aconst =  5.0000000000e-01;
        static constexpr double a[5] = {
             3.4450685646e-08, -5.8660233832e-06,  3.7514510330e-04, -1.1628221755e-02,
             2.3187931071e-01,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [22, 22, 22, 21, 17]
        //   int32 Q.24 -> q [38, 38, 38, 37, 33]
        static constexpr double amax_u[5] = {
             3.4450685646e-08,  5.8660233832e-06,  3.7514510330e-04,  1.1628221755e-02,
             2.3187931071e-01,
        };
    };
    // ---- elu, degree 1 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 2.164e+00 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn elu --degree 1
    template<> struct Poly<elu, 1> {
        static constexpr int nterms = 2;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[2] = {
             5.9081877634e-01,  1.5627155877e+00,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [15, 12]
        //   int32/acc64 Q4.28 -> q [31, 28]
        static constexpr double amax[2] = {
             5.9081877634e-01,  6.2892657984e+00,
        };
        // ---- odd form: f(x) = aconst + x * g(x*x) ----
        // RESTRUCTURED, NOT REFITTED: a[j] == c[2j], so this is the SAME
        // polynomial -- fp64 err 2.164e+00 against the direct 2.164e+00.
        // 1 MACs -> 1 square + 0 MACs + 1 multiply = 2 ops.
        // Dropped even-power coeffs peak at 0.0e+00.
        static constexpr int    sym    = 2;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  1.5627155877e+00;
        static constexpr double a[1] = {
             5.9081877634e-01,
        };
        // u = x*x reaches r*r = 64, so it needs 2*log2(r)+1 integer bits:
        //   int16 Q.8 -> q [15]
        //   int32 Q.24 -> q [31]
        static constexpr double amax_u[1] = {
             5.9081877634e-01,
        };
    };
    // ---- elu, degree 2 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 6.470e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn elu --degree 2
    template<> struct Poly<elu, 2> {
        static constexpr int nterms = 3;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[3] = {
             5.5265454808e-02,  5.9081877634e-01,  3.8343134243e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 14, 11]
        //   int32/acc64 Q4.28 -> q [34, 30, 27]
        static constexpr double amax[3] = {
             5.5265454808e-02,  1.0329424148e+00,  8.6469706609e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // elu is neither odd nor even -- its even-power
        // coefficients reach 3.8e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- elu, degree 3 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 5.613e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn elu --degree 3
    template<> struct Poly<elu, 3> {
        static constexpr int nterms = 4;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[4] = {
            -1.7962402470e-03,  5.5265454808e-02,  6.5981124226e-01,  3.8343134243e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 15, 11]
        //   int32/acc64 Q4.28 -> q [34, 34, 31, 27]
        static constexpr double amax[4] = {
             1.7962402470e-03,  6.9635376783e-02,  9.8697550492e-01,  8.2792353818e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // elu is neither odd nor even -- its even-power
        // coefficients reach 3.8e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- elu, degree 4 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 3.113e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn elu --degree 4
    template<> struct Poly<elu, 4> {
        static constexpr int nterms = 5;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[5] = {
            -6.3122874422e-04, -1.7962402470e-03,  8.9901313473e-02,  6.5981124226e-01,
             1.6170773725e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 15, 12]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 31, 28]
        static constexpr double amax[5] = {
             6.3122874422e-04,  6.8460702007e-03,  9.1179169949e-02,  9.9820962627e-01,
             7.6886937949e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // elu is neither odd nor even -- its even-power
        // coefficients reach 1.6e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- elu, degree 5 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 2.634e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn elu --degree 5
    template<> struct Poly<elu, 5> {
        static constexpr int nterms = 6;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[6] = {
             5.6344681914e-05, -6.3122874422e-04, -5.8039511504e-03,  8.9901313473e-02,
             7.1478754896e-01,  1.6170773725e-01,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 15, 12]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 31, 28]
        static constexpr double amax[6] = {
             5.6344681914e-05,  1.0819861995e-03,  7.5718630161e-03,  1.0016410689e-01,
             9.8195995263e-01,  7.9228588028e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // elu is neither odd nor even -- its even-power
        // coefficients reach 1.6e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- elu, degree 6 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 1.768e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn elu --degree 6
    template<> struct Poly<elu, 6> {
        static constexpr int nterms = 7;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[7] = {
             1.4008990934e-05,  5.6344681914e-05, -1.8541299427e-03, -5.8039511504e-03,
             1.1599623828e-01,  7.1478754896e-01,  8.2160943347e-02,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 18, 14, 11]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 34, 30, 27]
        static constexpr double amax[7] = {
             1.4008990934e-05,  1.6841660938e-04,  1.9107850436e-03,  1.1967686102e-02,
             1.2041146022e-01,  1.0118244829e+00,  8.1767568069e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // elu is neither odd nor even -- its even-power
        // coefficients reach 1.2e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- elu, degree 7 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 1.472e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn elu --degree 7
    template<> struct Poly<elu, 7> {
        static constexpr int nterms = 8;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[8] = {
            -2.0096682184e-06,  1.4008990934e-05,  2.6416414743e-04, -1.8541299427e-03,
            -1.1851083178e-02,  1.1599623828e-01,  7.5779986623e-01,  8.2160943347e-02,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 18, 17, 15, 11]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 34, 33, 31, 27]
        static constexpr double amax[8] = {
             2.0096682184e-06,  3.0086336681e-05,  2.8857760818e-04,  2.5775959238e-03,
             1.4830951165e-02,  1.3075339530e-01,  9.9222641573e-01,  8.0199722692e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // elu is neither odd nor even -- its even-power
        // coefficients reach 1.2e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- elu, degree 8 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 1.093e-01 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn elu --degree 8
    template<> struct Poly<elu, 8> {
        static constexpr int nterms = 9;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[9] = {
            -3.8866774566e-07, -2.0096682184e-06,  6.0453156017e-05,  2.6416414743e-04,
            -3.5694096471e-03, -1.1851083178e-02,  1.3596072406e-01,  7.5779986623e-01,
             4.6659869625e-02,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 18, 18, 17, 14, 12]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 34, 34, 33, 30, 28]
        static constexpr double amax[9] = {
             3.8866774566e-07,  5.1190101837e-06,  6.3050983076e-05,  4.7147781518e-04,
             3.8465180354e-03,  1.9029594659e-02,  1.4513430108e-01,  1.0006719321e+00,
             7.8907091070e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // elu is neither odd nor even -- its even-power
        // coefficients reach 1.4e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
    // ---- elu, degree 9 ----
    // np.polyfit over [-8, 8), 8192 points, float64.
    // fp64 fit max abs err 9.046e-02 -- the floor any fixed-point
    // chain can reach, and the number to verify against.
    // Regenerate: docs/gen_poly_coeffs.py --fn elu --degree 9
    template<> struct Poly<elu, 9> {
        static constexpr int nterms = 10;
        // HIGHEST POWER FIRST, the order Horner consumes them in.
        static constexpr double c[10] = {
             7.7063368639e-08, -3.8866774566e-07, -1.2456567809e-05,  6.0453156017e-05,
             7.3229935391e-04, -3.5694096471e-03, -1.9535174745e-02,  1.3596072406e-01,
             7.9133862113e-01,  4.6659869625e-02,
        };
        // max|partial result| after each step. The datatype-free
        // summary the per-step Q is derived from; see poly_q.
        //   int16/acc32 Q4.12 -> q [18, 18, 18, 18, 18, 18, 18, 17, 15, 12]
        //   int32/acc64 Q4.28 -> q [34, 34, 34, 34, 34, 34, 34, 33, 31, 28]
        static constexpr double amax[10] = {
             7.7063368639e-08,  1.0051746948e-06,  1.2946627479e-05,  1.0459468519e-04,
             8.0288465317e-04,  4.9577554672e-03,  2.3503094323e-02,  1.5624827339e-01,
             9.9449269834e-01,  7.9991525916e+00,
        };
        // ---- odd form: NOT APPLICABLE ----
        // elu is neither odd nor even -- its even-power
        // coefficients reach 1.4e-01, so there is nothing to
        // drop. The arrays below are placeholders, never read.
        static constexpr int    sym    = 0;   // 0 none, 1 odd, 2 odd+const
        static constexpr int    uterms = 1;
        static constexpr double aconst =  0.0000000000e+00;
        static constexpr double a[1] = {
             0.0000000000e+00,
        };
        static constexpr double amax_u[1] = {
             1.0000000000e+00,
        };
    };
}

#endif
