#include "Gamma.h"
#include <bits/stdint-intn.h>
#include <bits/stdint-uintn.h>
#include <bits/types/FILE.h>
#include <cstdio>
#include <iostream>
#include <cmath>
#include "common.h"
#include "hls_round_copysign_apfixed.h"

extern "C" {
void Residual_Connections(hls::stream<hls::vector<int16_t, 192>> &in_data1,
                          hls::stream<hls::vector<int16_t, 192>> &in_data2,
                          hls::stream<hls::vector<int16_t, 192>> &out,
                          const hls::vector<float, 96> *gamma,
                          const float factor_scale1,
                          const float gamma_quant_scale,
                          const float factor_scale2, const float in_quant_scale,
                          float *out_quant_scale) {
#pragma HLS interface ap_fifo port = in_data1 depth = 197
#pragma HLS interface ap_fifo port = in_data2 depth = 197
#pragma HLS interface ap_fifo port = out depth = 197
#pragma HLS interface ap_memory port = gamma depth = 2

#ifdef DEBUG
    FILE *file_residual_connections;
    file_residual_connections =
        fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/residual_connections.dat", "w");
#endif

    const float in1_scale = gamma_quant_scale / in_quant_scale;
    const float in2_scale = factor_scale2 / in_quant_scale;
    *out_quant_scale = in_quant_scale;

    static hls::vector<float, 96> gamma_scale[2];
#pragma HLS bind_storage variable = gamma_scale type = RAM_2P impl = auto

    int8_t quant_gamma[192];
    int16_t quant1[192];
    int16_t quant2[192];
#pragma HLS array_partition variable = quant_gamma type = complete
#pragma HLS array_partition variable = quant1 type = complete
#pragma HLS array_partition variable = quant2 type = complete

QUANT_READ:
    for (uint8_t i = 0; i < 2; i++) {
#pragma HLS loop_tripcount min = 2 max = 2
        for (uint8_t j = 0; j < 96; j++) {
#pragma HLS unroll skip_exit_check
            (*(gamma_scale + i))[j] =
                (*(gamma + i))[j] / gamma_quant_scale * factor_scale1;
        }
    }

    for (uint8_t i = 0; i < 197; i++) {
#pragma HLS loop_tripcount min = 197 max = 197
        const hls::vector<int16_t, 192> in1 = in_data1.read();
        const hls::vector<int16_t, 192> in2 = in_data2.read();

        for (uint8_t j = 0; j < 2; j++) {
#pragma HLS unroll skip_exit_check
            for (uint8_t k = 0; k < 96; k++) {
#pragma HLS unroll skip_exit_check
                quant_gamma[j * 96 + k] =
                    round(in1[j * 96 + k] * (*(gamma_scale + j))[k]);
            }
        }

        for (uint8_t j = 0; j < 192; j++) {
#pragma HLS unroll skip_exit_check
            quant1[j] = round(quant_gamma[j] * in1_scale);
        }

        for (uint8_t j = 0; j < 192; j++) {
#pragma HLS unroll skip_exit_check
            quant2[j] = round((in2[j] * in2_scale));
        }

        hls::vector<int16_t, 192> out_vec;

        for (uint8_t i = 0; i < 2; i++) {
#pragma HLS unroll skip_exit_check
            for (uint8_t j = 0; j < 96; j++) {
#pragma HLS unroll skip_exit_check
                (out_vec)[i * 96 + j] = quant2[i * 96 + j] + quant1[i * 96 + j];
            }
        }

        out.write(out_vec);

#ifdef DEBUG
        if (file_residual_connections) {
            for (uint8_t j = 0; j < 192; j++) {
                fprintf(file_residual_connections, "%d\n", out_vec[j]);
            }
        }
#endif
    }

#ifdef DEBUG
    fclose(file_residual_connections);
#endif
}
}

void Residual_Connections(const int16_t in_data1[197][192],
                          const fix24_8I_t gamma[192],
                          const scale_t factor_scale1,
                          const scale_t gamma_quant_scale,
                          const int16_t in_data2[197][192],
                          const scale_t factor_scale2,
                          const scale_t in_quant_scale, int16_t out[197][192],
                          scale_t *out_quant_scale) {
#pragma HLS array_partition variable = in_data1 type = block dim = 2 factor = \
    192
#pragma HLS array_partition variable = gamma type = complete
#pragma HLS array_partition variable = in_data2 type = block dim = 2 factor = \
    192
#pragma HLS array_partition variable = gamma type = complete
#pragma HLS array_partition variable = out type = block dim = 2 factor = 192

    int16_t in1[192];
    int16_t in2[192];
#pragma HLS array_partition variable = in1 type = complete
#pragma HLS array_partition variable = in2 type = complete

    const scale_t gamma_quant = gamma_quant_scale;
    const scale_t qunat_scale = in_quant_scale;
    const scale_t fc_scale1 = factor_scale1;
    const scale_t fc_scale2 = factor_scale2;

#ifdef DEBUG
    Log("Residual_Connections.fc_scale1: %f", fc_scale1.to_float());
    Log("Residual_Connections.fc_scale2: %f", fc_scale2.to_float());
    Log("Residual_Connections.in_quant_scale: %f", qunat_scale.to_float());
#endif

    *out_quant_scale = qunat_scale;

    scale_t gamma_scale[192];
    const ap_fixed<32, 16, AP_RND, AP_SAT> in1_scale =
        gamma_quant / qunat_scale;
    const ap_fixed<32, 16, AP_RND, AP_SAT> in2_scale =
        factor_scale2 / qunat_scale;
#pragma HLS array_partition variable = gamma_scale type = complete

    int8_t quant_gamma[192];
    int16_t quant1[192];
    int16_t quant2[192];
#pragma HLS array_partition variable = quant_gamma type = complete
#pragma HLS array_partition variable = quant1 type = complete
#pragma HLS array_partition variable = quant2 type = complete

QUANT_READ:
    for (uint8_t j = 0; j < 192; j++) {
        gamma_scale[j] = gamma[j] / gamma_quant * fc_scale1;
    }

    for (uint8_t i = 0; i < 197; i++) {
        for (uint8_t j = 0; j < 192; j++) {
#pragma HLS unroll skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 197 max = 197
            in1[j] = in_data1[i][j];
            in2[j] = in_data2[i][j];
        }

        for (uint8_t j = 0; j < 192; j++) {
#pragma HLS unroll skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 192 max = 192
            quant_gamma[j] = round_fixed((in1[j] * gamma_scale[j])).to_char();
        }

        for (uint8_t j = 0; j < 192; j++) {
#pragma HLS unroll skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 192 max = 192
            quant1[j] =
                round_fixed(ap_fixed<32, 16>(quant_gamma[j] * in1_scale))
                    .to_ap_int();
        }

        for (uint8_t j = 0; j < 192; j++) {
#pragma HLS unroll skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 192 max = 192
            quant2[j] =
                round_fixed((ap_fixed<32, 16>)(in2[j] * in2_scale)).to_ap_int();
        }

        for (uint8_t j = 0; j < 192; j++) {
#pragma HLS unroll skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 192 max = 192
            out[i][j] = quant2[j] + quant1[j];
        }
    }
}
