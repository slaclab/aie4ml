#include "activation_lut_gather.h"
#include "activation_impl.hh"

using namespace adf;

template<typename ConfigT>
void activation_lut_gather_kernel<ConfigT>::run(
    input_buffer<data_t>& in_buf,
    output_buffer<result_t>& out_buf)
{
  Act::set_modes<ActT>();
  const act_t* table = reinterpret_cast<const act_t*>(&lut_tab_[0]);
  const data_t* __restrict in_ptr = in_buf.data();
  result_t* __restrict out_ptr = out_buf.data();
  if constexpr (wide) {
    // int8 through the int16 table: widen (code << 8 = the int16 code at frac + 8), the unchanged int16
    // gather, then one narrow by 8 that rounds half up and saturates -- lut_model.model_wide.
    aie::set_rounding(aie::rounding_mode::positive_inf);
    constexpr int W = ConfigT::ACT_SHIFT;
    for (int i = 0; i < ConfigT::TILE_ELEMENTS / 16; ++i)
      chess_prepare_for_pipelining
    {
      aie::vector<data_t, 16> x8 = aie::load_v<16>(in_ptr); in_ptr += 16;
      aie::vector<int16, 16> x = aie::to_vector<int16>(aie::from_vector<acc48>(x8.unpack(), W), 0);
      aie::vector<int16, 16> y = Act::apply_scalar<ActT>(x, table);
      aie::vector<data_t, 16> y8 = aie::to_vector<data_t>(aie::from_vector<acc48>(y, 0), W);
      aie::store_v(out_ptr, y8); out_ptr += 16;
    }
  } else {
    for (int i = 0; i < ConfigT::TILE_ELEMENTS / 16; ++i)
      chess_prepare_for_pipelining
    {
      aie::vector<data_t, 16> x = aie::load_v<16>(in_ptr); in_ptr += 16;
      aie::vector<data_t, 16> y = Act::apply_scalar<ActT>(x, table);
      aie::store_v(out_ptr, y); out_ptr += 16;
    }
  }
}
