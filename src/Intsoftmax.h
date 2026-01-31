#ifndef __INTSOFTMAX_H__
#define __INTSOFTMAX_H__

#include "common.h"
#include "hls_stream.h"
#include "hls_vector.h"

extern "C" {

void Shiftmax(hls::stream<hls::vector<int8_t, 197>> &in0,
              hls::stream<hls::vector<int8_t, 197>> &in1,
              hls::stream<hls::vector<int8_t, 197>> &in2,
              hls::stream<hls::vector<int8_t, 197>> &in3,
              hls::stream<hls::vector<int8_t, 197>> &in4,
              hls::stream<hls::vector<int8_t, 197>> &in5,
              hls::stream<hls::vector<uint16_t, 197>> &out0,
              hls::stream<hls::vector<uint16_t, 197>> &out1,
              hls::stream<hls::vector<uint16_t, 197>> &out2,
              hls::stream<hls::vector<uint16_t, 197>> &out3,
              hls::stream<hls::vector<uint16_t, 197>> &out4,
              hls::stream<hls::vector<uint16_t, 197>> &out5,
              const float in_scale, float *out_scale);
}

void Shiftmax(const int8_t in[SOFTMAX_ROW][SOFTMAX_COL], const scale_t in_scale,
              int16_t out[SOFTMAX_ROW][SOFTMAX_COL], scale_t *out_scale);

#endif
