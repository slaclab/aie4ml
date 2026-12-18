#include "activation_lut.h"
#include "activation_impl.hh"

using namespace adf;

template<typename ConfigT>
void activation_lut_kernel<ConfigT>::run(
    input_buffer<data_t>& in_buf,
    output_buffer<result_t>& out_buf)
{
  Act::set_modes<ActT>();

  aie::lut<4, act_t> table(ConfigT::ACT_LUT_SIZE, (const void*)&lut_ab_[0], (const void*)&lut_cd_[0]);
  aie::parallel_lookup<int32, decltype(table)> lookup(table, 0, ActT::bias);

  const data_t* __restrict in_ptr = in_buf.data();
  result_t* __restrict out_ptr = out_buf.data();

  constexpr int VEC = 16;
  constexpr int iters = ConfigT::TILE_ELEMENTS / VEC;

  if constexpr (wide) {
    // int8 through the int16 table: widen (code << 8 = the int16 code at frac + 8), the unchanged int16
    // lookup, then one narrow by 8 that rounds half up and saturates -- lut_model.model_wide.
    aie::set_rounding(aie::rounding_mode::positive_inf);
    constexpr int W = ConfigT::ACT_SHIFT;
    for (int i = 0; i < iters; ++i)
      chess_prepare_for_pipelining
    {
      aie::vector<data_t, VEC> x8 = aie::load_v<VEC>(in_ptr);
      in_ptr += VEC;
      aie::vector<int16, VEC> x = aie::to_vector<int16>(aie::from_vector<acc32>(x8.unpack(), W), 0);
      aie::vector<int16, VEC> y = Act::apply<ActT>(x, lookup);
      aie::vector<data_t, VEC> y8 = aie::to_vector<data_t>(aie::from_vector<acc32>(y, 0), W);
      aie::store_v(out_ptr, y8);
      out_ptr += VEC;
    }
  } else {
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
}
