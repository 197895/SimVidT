#ifndef __GELU_H__
#define __GELU_H__

#include "common.h"
#include <cstdint>

#include "hls_stream.h"
#include "hls_vector.h"

// #define GELU_ROW 197
// #define GELU_COL 768
// #define GELU_N 23

typedef float gelu_scaler_t;

extern "C" {

void GELU(hls::stream<hls::vector<int8_t, 192>>& in0,
          hls::stream<hls::vector<int8_t, 192>>& in1,
          hls::stream<hls::vector<int8_t, 192>>& in2,
          hls::stream<hls::vector<int8_t, 192>>& in3,
          hls::stream<hls::vector<int8_t, 192>>& out0,
          hls::stream<hls::vector<int8_t, 192>>& out1,
          hls::stream<hls::vector<int8_t, 192>>& out2,
          hls::stream<hls::vector<int8_t, 192>>& out3, const float scaler,
          const float in_quant_scale, float* out_scale);
}

void GELU(const int8_t in1[GELU_ROW][GELU_COL], const gelu_scaler_t scaler,
          const gelu_scaler_t in_quant_scale, gelu_scaler_t* out_quant_scale,
          int8_t out[GELU_ROW][GELU_COL]);

#endif