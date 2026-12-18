#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include <type_traits>
#include "parameters.h"
#include "activation_functions.hh"
#include "act_select.hh"

using namespace adf;


template<typename ConfigT>
class activation_lut_kernel {
public:
  using data_t = typename ConfigT::data_t;
  using result_t = typename ConfigT::result_t;
  // ACT_WIDE: an int8 tensor is computed through the int16 table (see run()); the Act:: type is then int16
  // at frac + 8, and data_t / result_t stay int8.
  static constexpr bool wide = ConfigT::ACT_WIDE != 0;
  using act_t = std::conditional_t<wide, int16, data_t>;
  using ActT = typename act_select<ConfigT::ACT_FN,
                                   typename act_format<act_t, ConfigT::ACT_FRAC_IN, ConfigT::ACT_FLOAT != 0>::type,
                                   Act::lut, ConfigT::ACT_LUT_SIZE>::type;
  using store_t = typename ActT::store_type;
  static constexpr int N = 2 * ConfigT::ACT_LUT_SIZE;
  static_assert(ActT::needs_table, "activation_lut_kernel is the table path");
  static_assert(std::is_same_v<store_t, typename ConfigT::store_t>, "table storage type");
  static_assert(ActT::entry_frac == ConfigT::ACT_OUT_Q, "Python entry_frac disagrees with Act::");
  static_assert(std::is_same_v<data_t, result_t>, "the LUT output has the input's storage");
  static_assert(ConfigT::TILE_ELEMENTS % 16 == 0, "16-lane lookups");

  activation_lut_kernel(store_t (&lut_ab)[N], store_t (&lut_cd)[N]) : lut_ab_(lut_ab), lut_cd_(lut_cd) {}
  void run(input_buffer<data_t>& in_buf, output_buffer<result_t>& out_buf);

  static void registerKernelClass() {
    REGISTER_FUNCTION(activation_lut_kernel::run);
    REGISTER_PARAMETER(lut_ab_);   // param[0]
    REGISTER_PARAMETER(lut_cd_);   // param[1]
  }
private:
  store_t (&lut_ab_)[N];
  store_t (&lut_cd_)[N];
};
