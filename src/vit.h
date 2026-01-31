#ifndef __VIT_H__
#define __VIT_H__

#include "common.h"
#include <hls_stream.h>
#include <hls_vector.h>

extern "C" {

void vit_block(hls::stream<hls::vector<int16_t, 192>> &in,
               hls::stream<hls::vector<int8_t, 192>> &out,
               const float in_scaling_factor, float *out_scaling_factor);
}

void block(const int16_t x1[197][192], const scale_t x1_scale,
           int16_t out[197][192], scale_t *out_scale);

#endif //__VIT_H__
