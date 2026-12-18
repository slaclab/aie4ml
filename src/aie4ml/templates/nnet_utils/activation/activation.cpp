#include "activation.h"
#include "activation_impl.hh"

using namespace adf;

template<typename ConfigT>
void activation_kernel<ConfigT>::run(
    input_buffer<data_t>& in_buf,
    output_buffer<result_t>& out_buf)
{
  Act::set_modes<ActT>();

  const data_t* __restrict in_ptr = in_buf.data();
  result_t* __restrict out_ptr = out_buf.data();

  constexpr int VEC = ConfigT::VEC_SIZE;
  constexpr int iters = ConfigT::TILE_ELEMENTS / VEC;

  // One vector's Horner chain is a long dependent sequence (ERR-012: II 51 at 16 lanes on AIE, 37 bundles per
  // 32-lane vector on AIE-ML, mostly NOPs). Two independent vectors per iteration let the scheduler overlap two
  // chains; the arithmetic per vector is untouched, so the result is bit-identical.
  auto one = [&](const data_t* src) __attribute__((always_inline)) {
    if constexpr (is_float) {
      // float: Act:: takes and returns the float type itself (no accumulator, no shift)
      aie::vector<data_t, VEC> x = aie::load_v<VEC>(src);
      return Act::apply<ActT>(x);
    } else {
      aie::vector<act_t, VEC> x;
      if constexpr (wide) {
        // int8: widen to the int16 code at frac + 8 (code << 8); the narrow below rounds in the kernel's mode
        aie::vector<data_t, VEC> x8 = aie::load_v<VEC>(src);
        x = aie::to_vector<int16>(aie::from_vector<acc_scalar_t>(x8.unpack(), 8), 0);
      } else {
        x = aie::load_v<VEC>(src);
      }
      auto y = Act::apply<ActT>(x);
      auto acc = aie::from_vector<acc_scalar_t>(y);
      return aie::to_vector<result_t>(acc, ConfigT::ACT_SHIFT);
    }
  };

  // U independent vectors per iteration: 2 when the tile holds an even count. Measured statically (gen2 int16 tanh,
  // bundles per vector): U=1 37, U=2 18.5, U=4 25 (spills), so 4 is worse.
  constexpr int U = (iters % 2 == 0) ? 2 : 1;
  for (int i = 0; i < iters / U; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(1, )
  {
    aie::vector<result_t, VEC> r[U];
    for (int u = 0; u < U; ++u) chess_unroll_loop(*)
      r[u] = one(in_ptr + u * VEC);
    in_ptr += U * VEC;
    for (int u = 0; u < U; ++u) chess_unroll_loop(*)
      aie::store_v(out_ptr + u * VEC, r[u]);
    out_ptr += U * VEC;
  }
}
