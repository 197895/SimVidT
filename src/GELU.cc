#include "GELU.h"
#include <bits/stdint-intn.h>
#include <bits/stdint-uintn.h>

#include <cstdint>
#include <cmath>

#include "hls_round_copysign_apfixed.h"
#include "hls_stream.h"
#include "hls_vector.h"

typedef ap_int<10> x_shift_t;
typedef struct {
    ap_uint<5> q;
    ap_int<8> r;
} exp_int;

extern "C" {

void GELU(hls::stream<hls::vector<int8_t, 192>>& in0,
          hls::stream<hls::vector<int8_t, 192>>& in1,
          hls::stream<hls::vector<int8_t, 192>>& in2,
          hls::stream<hls::vector<int8_t, 192>>& in3,
          hls::stream<hls::vector<int8_t, 192>>& out0,
          hls::stream<hls::vector<int8_t, 192>>& out1,
          hls::stream<hls::vector<int8_t, 192>>& out2,
          hls::stream<hls::vector<int8_t, 192>>& out3, const float scaler,
          const float in_quant_scale, float* out_scale) {
#pragma HLS interface ap_fifo port = in0 depth = 197
#pragma HLS interface ap_fifo port = in1 depth = 197
#pragma HLS interface ap_fifo port = in2 depth = 197
#pragma HLS interface ap_fifo port = in3 depth = 197
#pragma HLS interface ap_fifo port = out0 depth = 197
#pragma HLS interface ap_fifo port = out1 depth = 197
#pragma HLS interface ap_fifo port = out2 depth = 197
#pragma HLS interface ap_fifo port = out3 depth = 197

#ifdef DEBUG
    FILE* file_gelu;
    file_gelu = fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/GELU.dat", "w");
#endif

    int8_t x_0 = floor(-0.5875440658049353 / scaler);
    float o_scale = scaler / in_quant_scale;
    *out_scale = in_quant_scale;

    int8_t temp_sum_stage1_part0[96];
#pragma HLS array_partition variable = temp_sum_stage1_part0 type = complete
    int8_t temp_sum_stage1_part1[96];
#pragma HLS array_partition variable = temp_sum_stage1_part1 type = complete
    int8_t temp_sum_stage1_part2[96];
#pragma HLS array_partition variable = temp_sum_stage1_part2 type = complete
    int8_t temp_sum_stage1_part3[96];
#pragma HLS array_partition variable = temp_sum_stage1_part3 type = complete

    hls::vector<int8_t, 192> in0_vec[2];
#pragma HLS bind_storage variable = in0_vec type = RAM_1P impl = auto
    hls::vector<int8_t, 192> in1_vec[2];
#pragma HLS bind_storage variable = in1_vec type = RAM_1P impl = auto
    hls::vector<int8_t, 192> in2_vec[2];
#pragma HLS bind_storage variable = in2_vec type = RAM_1P impl = auto
    hls::vector<int8_t, 192> in3_vec[2];
#pragma HLS bind_storage variable = in3_vec type = RAM_1P impl = auto

    ap_int<9> sub_0[192];
#pragma HLS array_partition variable = sub_0 type = complete
    ap_int<9> sub_1[192];
#pragma HLS array_partition variable = sub_1 type = complete
    ap_int<9> sub_2[192];
#pragma HLS array_partition variable = sub_2 type = complete
    ap_int<9> sub_3[192];
#pragma HLS array_partition variable = sub_3 type = complete

    ap_int<10> exp_shift0[192];
#pragma HLS array_partition variable = exp_shift0 type = complete
    ap_int<10> exp_shift1[192];
#pragma HLS array_partition variable = exp_shift0 type = complete
    ap_int<10> exp_shift2[192];
#pragma HLS array_partition variable = exp_shift0 type = complete
    ap_int<10> exp_shift3[192];
#pragma HLS array_partition variable = exp_shift0 type = complete

    int32_t exp_int0[192];
#pragma HLS array_partition variable = exp_int0 type = complete
    int32_t exp_int1[192];
#pragma HLS array_partition variable = exp_int1 type = complete
    int32_t exp_int2[192];
#pragma HLS array_partition variable = exp_int2 type = complete
    int32_t exp_int3[192];
#pragma HLS array_partition variable = exp_int3 type = complete

    const static ap_int<10> x0 = (x_0 * GELU_N);

    for (uint16_t row = 0; row < GELU_ROW; row++) {
#pragma HLS loop_tripcount min = GELU_ROW max = GELU_ROW

    read_A:
        in0_vec[0] = in0.read();
        in1_vec[0] = in1.read();
        in2_vec[0] = in2.read();
        in3_vec[0] = in3.read();

    Find_max:
        for (uint8_t i = 0; i < 96; i++) {
#pragma HLS unroll skip_exit_check
            temp_sum_stage1_part0[i] = in0_vec[0][i] > in0_vec[0][i + 96]
                                           ? in0_vec[0][i]
                                           : in0_vec[0][i + 96];
            temp_sum_stage1_part1[i] = in1_vec[0][i] > in1_vec[0][i + 96]
                                           ? in1_vec[0][i]
                                           : in1_vec[0][i + 96];
            temp_sum_stage1_part2[i] = in2_vec[0][i] > in2_vec[0][i + 96]
                                           ? in2_vec[0][i]
                                           : in2_vec[0][i + 96];
            temp_sum_stage1_part3[i] = in3_vec[0][i] > in3_vec[0][i + 96]
                                           ? in3_vec[0][i]
                                           : in3_vec[0][i + 96];
        }

        for (uint8_t i = 0; i < 48; i++) {
#pragma HLS unroll skip_exit_check
            temp_sum_stage1_part0[i] =
                temp_sum_stage1_part0[i] > temp_sum_stage1_part0[i + 48]
                    ? temp_sum_stage1_part0[i]
                    : temp_sum_stage1_part0[i + 48];
            temp_sum_stage1_part1[i] =
                temp_sum_stage1_part1[i] > temp_sum_stage1_part1[i + 48]
                    ? temp_sum_stage1_part1[i]
                    : temp_sum_stage1_part1[i + 48];
            temp_sum_stage1_part2[i] =
                temp_sum_stage1_part2[i] > temp_sum_stage1_part2[i + 48]
                    ? temp_sum_stage1_part2[i]
                    : temp_sum_stage1_part2[i + 48];
            temp_sum_stage1_part3[i] =
                temp_sum_stage1_part3[i] > temp_sum_stage1_part3[i + 48]
                    ? temp_sum_stage1_part3[i]
                    : temp_sum_stage1_part3[i + 48];
        }

        for (uint8_t i = 0; i < 24; i++) {
#pragma HLS unroll skip_exit_check
            temp_sum_stage1_part0[i] =
                temp_sum_stage1_part0[i] > temp_sum_stage1_part0[i + 24]
                    ? temp_sum_stage1_part0[i]
                    : temp_sum_stage1_part0[i + 24];
            temp_sum_stage1_part1[i] =
                temp_sum_stage1_part1[i] > temp_sum_stage1_part1[i + 24]
                    ? temp_sum_stage1_part1[i]
                    : temp_sum_stage1_part1[i + 24];
            temp_sum_stage1_part2[i] =
                temp_sum_stage1_part2[i] > temp_sum_stage1_part2[i + 24]
                    ? temp_sum_stage1_part2[i]
                    : temp_sum_stage1_part2[i + 24];
            temp_sum_stage1_part3[i] =
                temp_sum_stage1_part3[i] > temp_sum_stage1_part3[i + 24]
                    ? temp_sum_stage1_part3[i]
                    : temp_sum_stage1_part3[i + 24];
        }

        for (uint8_t i = 0; i < 12; i++) {
#pragma HLS unroll skip_exit_check
            temp_sum_stage1_part0[i] =
                temp_sum_stage1_part0[i] > temp_sum_stage1_part0[i + 12]
                    ? temp_sum_stage1_part0[i]
                    : temp_sum_stage1_part0[i + 12];
            temp_sum_stage1_part1[i] =
                temp_sum_stage1_part1[i] > temp_sum_stage1_part1[i + 12]
                    ? temp_sum_stage1_part1[i]
                    : temp_sum_stage1_part1[i + 12];
            temp_sum_stage1_part2[i] =
                temp_sum_stage1_part2[i] > temp_sum_stage1_part2[i + 12]
                    ? temp_sum_stage1_part2[i]
                    : temp_sum_stage1_part2[i + 12];
            temp_sum_stage1_part3[i] =
                temp_sum_stage1_part3[i] > temp_sum_stage1_part3[i + 12]
                    ? temp_sum_stage1_part3[i]
                    : temp_sum_stage1_part3[i + 12];
        }

        for (uint8_t i = 0; i < 6; i++) {
#pragma HLS unroll skip_exit_check
            temp_sum_stage1_part0[i] =
                temp_sum_stage1_part0[i] > temp_sum_stage1_part0[i + 6]
                    ? temp_sum_stage1_part0[i]
                    : temp_sum_stage1_part0[i + 6];
            temp_sum_stage1_part1[i] =
                temp_sum_stage1_part1[i] > temp_sum_stage1_part1[i + 6]
                    ? temp_sum_stage1_part1[i]
                    : temp_sum_stage1_part1[i + 6];
            temp_sum_stage1_part2[i] =
                temp_sum_stage1_part2[i] > temp_sum_stage1_part2[i + 6]
                    ? temp_sum_stage1_part2[i]
                    : temp_sum_stage1_part2[i + 6];
            temp_sum_stage1_part3[i] =
                temp_sum_stage1_part3[i] > temp_sum_stage1_part3[i + 6]
                    ? temp_sum_stage1_part3[i]
                    : temp_sum_stage1_part3[i + 6];
        }

        for (uint8_t i = 0; i < 3; i++) {
#pragma HLS unroll skip_exit_check
            temp_sum_stage1_part0[i] =
                temp_sum_stage1_part0[i] > temp_sum_stage1_part0[i + 3]
                    ? temp_sum_stage1_part0[i]
                    : temp_sum_stage1_part0[i + 3];
            temp_sum_stage1_part1[i] =
                temp_sum_stage1_part1[i] > temp_sum_stage1_part1[i + 3]
                    ? temp_sum_stage1_part1[i]
                    : temp_sum_stage1_part1[i + 3];
            temp_sum_stage1_part2[i] =
                temp_sum_stage1_part2[i] > temp_sum_stage1_part2[i + 3]
                    ? temp_sum_stage1_part2[i]
                    : temp_sum_stage1_part2[i + 3];
            temp_sum_stage1_part3[i] =
                temp_sum_stage1_part3[i] > temp_sum_stage1_part3[i + 3]
                    ? temp_sum_stage1_part3[i]
                    : temp_sum_stage1_part3[i + 3];
        }

        for (uint8_t i = 0; i < 2; i++) {
#pragma HLS unroll skip_exit_check
            temp_sum_stage1_part0[i] =
                temp_sum_stage1_part0[i] > temp_sum_stage1_part0[i + 2]
                    ? temp_sum_stage1_part0[i]
                    : temp_sum_stage1_part0[i + 2];
            temp_sum_stage1_part1[i] =
                temp_sum_stage1_part1[i] > temp_sum_stage1_part1[i + 2]
                    ? temp_sum_stage1_part1[i]
                    : temp_sum_stage1_part1[i + 2];
            temp_sum_stage1_part2[i] =
                temp_sum_stage1_part2[i] > temp_sum_stage1_part2[i + 2]
                    ? temp_sum_stage1_part2[i]
                    : temp_sum_stage1_part2[i + 2];
            temp_sum_stage1_part3[i] =
                temp_sum_stage1_part3[i] > temp_sum_stage1_part3[i + 2]
                    ? temp_sum_stage1_part3[i]
                    : temp_sum_stage1_part3[i + 2];
        }

        for (uint8_t i = 0; i < 1; i++) {
#pragma HLS unroll skip_exit_check
            temp_sum_stage1_part0[i] =
                temp_sum_stage1_part0[i] > temp_sum_stage1_part0[i + 1]
                    ? temp_sum_stage1_part0[i]
                    : temp_sum_stage1_part0[i + 1];
            temp_sum_stage1_part1[i] =
                temp_sum_stage1_part1[i] > temp_sum_stage1_part1[i + 1]
                    ? temp_sum_stage1_part1[i]
                    : temp_sum_stage1_part1[i + 1];
            temp_sum_stage1_part2[i] =
                temp_sum_stage1_part2[i] > temp_sum_stage1_part2[i + 1]
                    ? temp_sum_stage1_part2[i]
                    : temp_sum_stage1_part2[i + 1];
            temp_sum_stage1_part3[i] =
                temp_sum_stage1_part3[i] > temp_sum_stage1_part3[i + 1]
                    ? temp_sum_stage1_part3[i]
                    : temp_sum_stage1_part3[i + 1];
        }

        int8_t temp_max0 = temp_sum_stage1_part0[0] > temp_sum_stage1_part1[0]
                               ? temp_sum_stage1_part0[0]
                               : temp_sum_stage1_part1[0];

        int8_t temp_max1 = temp_sum_stage1_part2[0] > temp_sum_stage1_part3[0]
                               ? temp_sum_stage1_part2[0]
                               : temp_sum_stage1_part3[0];

        int8_t max = temp_max0 > temp_max1 ? temp_max0 : temp_max1;

        for (uint8_t i = 0; i < 192; i++) {
#pragma HLS unroll skip_exit_check
            sub_0[i] = in0_vec[0][i] - max;
            sub_1[i] = in1_vec[0][i] - max;
            sub_2[i] = in2_vec[0][i] - max;
            sub_3[i] = in3_vec[0][i] - max;
        }

        for (uint8_t i = 0; i < 192; i++) {
            exp_shift0[i] = sub_0[i] + (sub_0[i] >> 1) - (sub_0[i] >> 4);
            ap_int<10> x_integer = exp_shift0[i] > x0 ? exp_shift0[i] : x0;

            ap_uint<5> q = x_integer / x_0;
            if (q > GELU_N) {
                q = GELU_N;
            }

            int8_t r = x_integer - q * x_0;
            int8_t exp_int = (r >> 1) - x_0;
            exp_int0[i] = (exp_int << (GELU_N - q));
            if (exp_int0[i] < 0) {
                exp_int0[i] = 0;
            }
        }

        for (uint8_t i = 0; i < 192; i++) {
            exp_shift1[i] = sub_1[i] + (sub_1[i] >> 1) - (sub_1[i] >> 4);
            ap_int<10> x_integer = exp_shift1[i] > x0 ? exp_shift1[i] : x0;

            ap_uint<5> q = x_integer / x_0;
            if (q > GELU_N) {
                q = GELU_N;
            }

            int8_t r = x_integer - q * x_0;
            int8_t exp_int = (r >> 1) - x_0;
            exp_int1[i] = (exp_int << (GELU_N - q));
            if (exp_int1[i] < 0) {
                exp_int1[i] = 0;
            }
        }

        for (uint8_t i = 0; i < 192; i++) {
            exp_shift2[i] = sub_2[i] + (sub_2[i] >> 1) - (sub_2[i] >> 4);
            ap_int<10> x_integer = exp_shift2[i] > x0 ? exp_shift2[i] : x0;

            ap_uint<5> q = x_integer / x_0;
            if (q > GELU_N) {
                q = GELU_N;
            }

            int8_t r = x_integer - q * x_0;
            int8_t exp_int = (r >> 1) - x_0;
            exp_int2[i] = (exp_int << (GELU_N - q));
            if (exp_int2[i] < 0) {
                exp_int2[i] = 0;
            }
        }

        for (uint8_t i = 0; i < 192; i++) {
            exp_shift3[i] = sub_3[i] + (sub_3[i] >> 1) - (sub_3[i] >> 4);
            ap_int<10> x_integer = exp_shift3[i] > x0 ? exp_shift3[i] : x0;

            ap_uint<5> q = x_integer / x_0;
            if (q > GELU_N) {
                q = GELU_N;
            }

            int8_t r = x_integer - q * x_0;
            int8_t exp_int = (r >> 1) - x_0;
            exp_int3[i] = (exp_int << (GELU_N - q));
            if (exp_int3[i] < 0) {
                exp_int3[i] = 0;
            }
        }

        int8_t neg_max = -max;
        ap_int<10> max_temp = neg_max + (neg_max >> 1) - (neg_max >> 4);
        ap_int<10> x_integer = max_temp > x0 ? max_temp : x0;

        ap_uint<5> q = x_integer / x_0;
        if (q > GELU_N) {
            q = GELU_N;
        }

        int8_t r = x_integer - q * x_0;
        int8_t exp_int = (r >> 1) - x_0;
        int32_t exp_int_max = (exp_int << (GELU_N - q));
        if (exp_int_max < 0) {
            exp_int_max = 0;
        }

        for (uint8_t i = 0; i < 192; i++) {
#pragma HLS unroll skip_exit_check
            int64_t temp0 = (in0_vec[0][i] * exp_int0[i] *
                             (2147483647 / (exp_int0[i] + exp_int_max))) >>
                            24;
            in0_vec[1][i] = temp0 * o_scale;

            int64_t temp1 = (in1_vec[0][i] * exp_int1[i] *
                             (2147483647 / (exp_int1[i] + exp_int_max))) >>
                            24;
            in1_vec[1][i] = temp1 * o_scale;

            int64_t temp2 = (in2_vec[0][i] * exp_int2[i] *
                             (2147483647 / (exp_int2[i] + exp_int_max))) >>
                            24;
            in2_vec[1][i] = temp2 * o_scale;

            int64_t temp3 = (in3_vec[0][i] * exp_int3[i] *
                             (2147483647 / (exp_int3[i] + exp_int_max))) >>
                            24;
            in3_vec[1][i] = temp3 * o_scale;
        }

        out0.write(in0_vec[1]);
        out1.write(in1_vec[1]);
        out2.write(in2_vec[1]);
        out3.write(in3_vec[1]);

#ifdef DEBUG
        if (file_gelu) {
            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_gelu, "%d\n", in0_vec[1][i]);
            }

            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_gelu, "%d\n", in1_vec[1][i]);
            }

            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_gelu, "%d\n", in2_vec[1][i]);
            }

            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_gelu, "%d\n", in3_vec[1][i]);
            }
        }
#endif
    }

#ifdef DEBUG
    if (file_gelu) {
        fclose(file_gelu);
    }
#endif
}
}

void int_exp_shift(const int16_t x_int, const int32_t x_0, int32_t* res) {
    int32_t x_p = x_int + (x_int >> 1) - (x_int >> 4);
    int32_t x_integer = x_p > (x_0 * GELU_N) ? x_p : (x_0 * GELU_N);
    int32_t q = x_integer / x_0;
    if (q > GELU_N) {
        q = GELU_N;
    }
    int32_t r = x_integer - q * x_0;
    int32_t exp_int = (r >> 1) - x_0;
    exp_int = (exp_int << (GELU_N - q));
    if (exp_int < 0) {
        exp_int = 0;
    }
    *res = exp_int;
}

/*
typedef ap_int<10> x_shift_t;

static void inline int_exp_shift(const ap_int<9> in[SOFTMAX_COL],
                                 const int8_t max, const scale_t scale,
                                 ap_uint<24> out[SOFTMAX_COL]) {
    x_shift_t x_shift[SOFTMAX_COL];
#pragma HLS ARRAY_PARTITION variable = x_shift type = complete

    for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS loop_tripcount min = SOFTMAX_COL max = SOFTMAX_COL
#pragma HLS UNROLL skip_exit_check
        ap_int<9> temp = in[i] - max;
        // x_shift[i] = in[i] + (in[i] >> 1) - (in[i] >> 4);
        x_shift[i] = (ap_int<10>)temp + (ap_int<10>)(temp >> 1) -
                     (ap_int<10>)(temp >> 4);
    }

    exp_int x_scale[SOFTMAX_COL + 1];
#pragma HLS ARRAY_PARTITION variable = x_scale type = complete

    const int8_t I_0 = (round_fixed((ap_fixed<24, 8>)((ap_fixed<24, 8>)(-1)
/ (ap_fixed<24, 8>)scale))) .to_char();

    for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS loop_tripcount min = SOFTMAX_COL max = SOFTMAX_COL
#pragma HLS UNROLL skip_exit_check
        x_scale[i].q = x_shift[i] / I_0;
        x_scale[i].r = x_shift[i] - x_scale[i].q * I_0;

        if (x_scale[i].q > 16) {
            x_scale[i].q = 15;
        }
    }

    for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS loop_tripcount min = SOFTMAX_COL max = SOFTMAX_COL
#pragma HLS UNROLL skip_exit_check
        out[i] = ((x_scale[i].r.to_char() >> 1) - I_0)
                 << (15 - x_scale[i].q.to_uchar());
    }
}

static void gelu(const int8_t in[GELU_COL], const scale_t in_scale,
                 int16_t out[GELU_COL], scale_t* out_scale) {
#pragma HLS ARRAY_PARTITION variable = in type = complete
#pragma HLS ARRAY_PARTITION variable = out type = complete

    ap_int<9> in_p[GELU_COL];

    for (uint16_t i = 0; i < GELU_COL; i++) {
        in_p[i] = in[i] + (in[i] >> 1) + (in[i] >> 3) + (in[4]);
    }

    ap_int<9> in_sort[384];

    for (uint16_t i = 0; i < 384; i++) {
#pragma HLS loop_tripcount min = 99 max = 99
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = max(in_p[i], in_p[i + 384]);
    }

    for (uint8_t i = 0; i < 49; i++) {
#pragma HLS loop_tripcount min = 49 max = 49
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = max(in_sort[i], in_sort[i + 49]);
    }

    for (uint8_t i = 0; i < 25; i++) {
#pragma HLS loop_tripcount min = 25 max = 25
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = max(in_sort[i], in_sort[i + 25]);
    }

    for (uint8_t i = 0; i < 13; i++) {
#pragma HLS loop_tripcount min = 13 max = 13
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = max(in_sort[i], in_sort[i + 13]);
    }

    for (uint8_t i = 0; i < 7; i++) {
#pragma HLS loop_tripcount min = 7 max = 7
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = max(in_sort[i], in_sort[i + 7]);
    }

    for (uint8_t i = 0; i < 4; i++) {
#pragma HLS loop_tripcount min = 4 max = 4
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = max(in_sort[i], in_sort[i + 4]);
    }

    for (uint8_t i = 0; i < 2; i++) {
#pragma HLS loop_tripcount min = 2 max = 2
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = max(in_sort[i], in_sort[i + 2]);
    }

    for (uint8_t i = 0; i < 1; i++) {
#pragma HLS loop_tripcount min = 1 max = 1
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = max(in_sort[i], in_sort[i + 1]);
    }

    max = max(in_sort[0], max);

    ap_uint<24> vals[SOFTMAX_COL];
#pragma HLS ARRAY_PARTITION variable = vals type = complete
    int_exp_shift(in, max, in_scale, vals);

    // partitioning Array reduce_sum
    ap_uint<25> temp_sum_stage1[99]; // 196 / 2 + 1 = 99
#pragma HLS ARRAY_PARTITION variable = temp_sum_stage1 type = complete
    ap_uint<26> temp_sum_stage2[50]; // 98 / 2 + 1 = 50
#pragma HLS ARRAY_PARTITION variable = temp_sum_stage2 type = complete
    ap_uint<27> temp_sum_stage3[25]; // 50 / 2 = 25
#pragma HLS ARRAY_PARTITION variable = temp_sum_stage3 type = complete
    ap_uint<28> temp_sum_stage4[13]; // 24 / 2 + 1 = 13
#pragma HLS ARRAY_PARTITION variable = temp_sum_stage4 type = complete
    ap_uint<29> temp_sum_stage5[7]; // 12 / 2 + 1 = 7
#pragma HLS ARRAY_PARTITION variable = temp_sum_stage5 type = complete
    ap_uint<30> temp_sum_stage6[4]; // 6 / 2 + 1 = 4
#pragma HLS ARRAY_PARTITION variable = temp_sum_stage6 type = complete
    ap_uint<31> temp_sum_stage7[2]; // 4 / 2 = 2
#pragma HLS ARRAY_PARTITION variable = temp_sum_stage7 type = complete

    for (uint8_t i = 0; i < 98; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
        temp_sum_stage1[i] = vals[i] + vals[i + 98];
    }
    temp_sum_stage1[98] = vals[196];

    for (uint8_t i = 0; i < 49; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
        temp_sum_stage2[i] = temp_sum_stage1[i] + temp_sum_stage1[i + 49];
    }
    temp_sum_stage2[49] = temp_sum_stage1[98];

    for (uint8_t i = 0; i < 25; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
        temp_sum_stage3[i] = temp_sum_stage2[i] + temp_sum_stage2[i + 25];
    }

    for (uint8_t i = 0; i < 12; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
        temp_sum_stage4[i] = temp_sum_stage3[i] + temp_sum_stage3[i + 12];
    }
    temp_sum_stage4[12] = temp_sum_stage3[24];

    for (uint8_t i = 0; i < 6; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
        temp_sum_stage5[i] = temp_sum_stage4[i] + temp_sum_stage4[i + 6];
    }
    temp_sum_stage5[6] = temp_sum_stage4[12];

    for (uint8_t i = 0; i < 3; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
        temp_sum_stage6[i] = temp_sum_stage5[i] + temp_sum_stage5[i + 3];
    }
    temp_sum_stage6[3] = temp_sum_stage5[6];

    for (uint8_t i = 0; i < 2; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
        temp_sum_stage7[i] = temp_sum_stage6[i] + temp_sum_stage6[i + 2];
    }

    uint32_t O = temp_sum_stage7[1] + temp_sum_stage7[0];

    const uint32_t factor_scale = 2147483647u / O;
    *out_scale = ((scale_t)1 >> 15);

    for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS loop_tripcount min = SOFTMAX_COL max = SOFTMAX_COL
        out[i] = (factor_scale * vals[i]) >> 16;
    }
}
*/

void GELU(const int8_t in1[GELU_ROW][GELU_COL], const gelu_scaler_t scaler,
          const gelu_scaler_t in_quant_scale, gelu_scaler_t* out_quant_scale,
          int8_t out[GELU_ROW][GELU_COL]) {
#pragma HLS ARRAY_PARTITION variable = in1 type = block dim = 2 factor = \
    GELU_COL
#pragma HLS ARRAY_PARTITION variable = out type = block dim = 1 factor = \
    GELU_ROW

    int16_t max;
    int16_t A[GELU_COL];
    int16_t B[GELU_COL];
    int32_t O[GELU_COL];
    int32_t max_output;

    int32_t x_0 = floor(-0.5875440658049353 / scaler);
    gelu_scaler_t o_scale = scaler * 0.0078125 / in_quant_scale;
    *out_quant_scale = in_quant_scale;

#pragma HLS ARRAY_PARTITION variable = A type = complete
#pragma HLS ARRAY_PARTITION variable = O type = complete

    for (int16_t row = 0; row < GELU_ROW; row++) {
#pragma HLS loop_tripcount min = GELU_ROW max = GELU_ROW
    read_A:
        for (int16_t col = 0; col < GELU_COL; col++) {
#pragma HLS loop_tripcount min = GELU_COL max = GELU_COL
#pragma HLS UNROLL skip_exit_check
            A[col] = in1[row][col];
        }

    find_row_max:
        max = -200;
        for (int16_t col = 0; col < GELU_COL; col++) {
#pragma HLS loop_tripcount min = GELU_COL max = GELU_COL
            max = max < A[col] ? A[col] : max;
        }

    sub_max:
        for (int col = 0; col < GELU_COL; col++) {
#pragma HLS loop_tripcount min = GELU_COL max = GELU_COL
#pragma HLS UNROLL skip_exit_check
            B[col] = A[col] - max;
        }

    exp_shift1:
        for (int col = 0; col < GELU_COL; col++) {
#pragma HLS loop_tripcount min = GELU_COL max = GELU_COL
#pragma HLS UNROLL skip_exit_check
            int_exp_shift(B[col], x_0, &O[col]);
        }

    exp_shift2:
        int_exp_shift(-max, x_0, &max_output);

    compute_out32:
        for (int col = 0; col < GELU_COL; col++) {
#pragma HLS loop_tripcount min = GELU_COL max = GELU_COL
#pragma HLS UNROLL skip_exit_check
            O[col] = A[col] *
                     (O[col] * (2147483647 / (O[col] + max_output)) / 16777216);
        }

    compute_out8:
        for (int col = 0; col < GELU_COL; col++) {
#pragma HLS loop_tripcount min = GELU_COL max = GELU_COL
#pragma HLS UNROLL skip_exit_check
            out[row][col] = round(O[col] * o_scale);
        }
    }
}