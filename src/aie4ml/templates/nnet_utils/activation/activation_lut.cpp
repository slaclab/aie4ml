#include "activation_lut.h"
#include "activation_impl.hh"

using namespace adf;

template<typename ConfigT>
void activation_lut_kernel<ConfigT>::run(
    input_buffer<data_t>& in_buf,
    output_buffer<result_t>& out_buf)
{
  Act::set_modes<ActT>();

  aie::lut<4, data_t> table(ConfigT::ACT_LUT_SIZE, (const void*)&lut_ab_[0], (const void*)&lut_cd_[0]);
  aie::parallel_lookup<int32, decltype(table)> lookup(table, 0, ActT::bias);

  const data_t* __restrict in_ptr = in_buf.data();
  result_t* __restrict out_ptr = out_buf.data();

  constexpr int VEC = 16;
  constexpr int iters = ConfigT::TILE_ELEMENTS / VEC;

  for (int i = 0; i < iters; ++i)
    chess_prepare_for_pipelining
  {
    aie::vector<data_t, VEC> x = aie::load_v<VEC>(in_ptr);
    in_ptr += VEC;
    aie::vector<data_t, VEC> y = Act::apply<ActT>(x, lookup);
    aie::store_v(out_ptr, y);
    out_ptr += VEC;
  }
}
