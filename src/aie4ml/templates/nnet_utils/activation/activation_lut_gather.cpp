#include "activation_lut_gather.h"
#include "activation_impl.hh"

using namespace adf;

template<typename ConfigT>
void activation_lut_gather_kernel<ConfigT>::run(
    input_buffer<data_t>& in_buf,
    output_buffer<result_t>& out_buf)
{
  Act::set_modes<ActT>();
  const data_t* table = reinterpret_cast<const data_t*>(&lut_tab_[0]);
  const data_t* __restrict in_ptr = in_buf.data();
  result_t* __restrict out_ptr = out_buf.data();
  for (int i = 0; i < ConfigT::TILE_ELEMENTS / 16; ++i)
    chess_prepare_for_pipelining
  {
    aie::vector<data_t, 16> x = aie::load_v<16>(in_ptr); in_ptr += 16;
    aie::vector<data_t, 16> y = Act::apply_scalar<ActT>(x, table);
    aie::store_v(out_ptr, y); out_ptr += 16;
  }
}
