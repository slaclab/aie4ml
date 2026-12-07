#pragma once
#include <adf.h>
#include <vector>
#include "activation_lut.h"
#include "buffer_location.h"
#include "parameters.h"

using namespace adf;

template<typename ConfigT>
class activation_lut_graph : public graph {
public:
  static constexpr unsigned CAS_NUM = ConfigT::CAS_NUM;
  static constexpr unsigned TILE_ELEMENTS = ConfigT::TILE_ELEMENTS;

  input_port in1[CAS_NUM];
  output_port out1[CAS_NUM];
  kernel kk[CAS_NUM];

  void place_graph(int COL_START, int ROW_START)
  {
    for (int row = 0; row < CAS_NUM; ++row)
    {
      const int tileCol = COL_START;
      const int tileRow = ROW_START + row;
      adf::location<adf::kernel>(kk[row]) = adf::tile(tileCol, tileRow);
      pin_buffer(kk[row].in[0], ConfigT::IN1_BUFFER_LOCATIONS[row], COL_START, ROW_START);
      adf::location<adf::stack>(kk[row]) = adf::bank(tileCol, tileRow, ConfigT::ACT_LUT_STACK_BANK);
      if (kk[row].param.size() >= 2) {  // empty under x86sim
        adf::location<adf::parameter>(kk[row].param[0]) = adf::bank(tileCol, tileRow, AIE4ML_STACK_BANK);   // lut_ab -> 1
        adf::location<adf::parameter>(kk[row].param[1]) = adf::bank(tileCol, tileRow, AIE4ML_WEIGHT_BANK);  // lut_cd -> 2
      }
      pin_buffer(kk[row].out[0], ConfigT::OUT1_BUFFER_LOCATIONS[row], COL_START, ROW_START);
    }
  }

  activation_lut_graph()
  {
    for (int row = 0; row < CAS_NUM; ++row) {
      // every create_object stays braced: the graph front end appends a statement to it
      {
        kk[row] = kernel::create_object<activation_lut_kernel<ConfigT>>(table(ConfigT::LUT_AB), table(ConfigT::LUT_CD));
      }
      source(kk[row]) = "activation_lut.cpp";
      runtime<ratio>(kk[row]) = 1.0;
    }

    for (int row = 0; row < CAS_NUM; ++row) {
      connect<>(in1[row], kk[row].in[0]);
      connect<>(kk[row].out[0], out1[row]);
      dimensions(kk[row].in[0]) = {TILE_ELEMENTS};
      dimensions(kk[row].out[0]) = {TILE_ELEMENTS};
    }
  }

private:
  using store_t = typename ConfigT::store_t;
  static std::vector<store_t> table(const store_t (&t)[2 * ConfigT::ACT_LUT_SIZE])
  {
    return std::vector<store_t>(t, t + 2 * ConfigT::ACT_LUT_SIZE);
  }
};
