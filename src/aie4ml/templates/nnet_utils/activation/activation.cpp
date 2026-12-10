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

  for (int i = 0; i < iters; ++i)
    chess_prepare_for_pipelining
  {
    aie::vector<act_t, VEC> x;
    if constexpr (wide) {
      // int8: widen to the int16 code at frac + 8 (code << 8); the narrow below rounds in the kernel's mode
      aie::vector<data_t, VEC> x8 = aie::load_v<VEC>(in_ptr);
      x = aie::to_vector<int16>(aie::from_vector<acc_scalar_t>(x8.unpack(), 8), 0);
    } else {
      x = aie::load_v<VEC>(in_ptr);
    }
    in_ptr += VEC;
    auto y = Act::apply<ActT>(x);
    auto acc = aie::from_vector<acc_scalar_t>(y);
    aie::store_v(out_ptr, aie::to_vector<result_t>(acc, ConfigT::ACT_SHIFT));
    out_ptr += VEC;
  }
}
