#include <bits/stdint-uintn.h>
#include "common.h"
#include "Intsoftmax.h"

#include "ap_fixed.h"
#include "hls_round_copysign_apfixed.h"
#include "hls_stream.h"
#include "hls_vector.h"
#include <cmath>

typedef ap_int<10> x_shift_t;
typedef struct {
    ap_uint<5> q;
    ap_int<8> r;
} exp_int_t;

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
              const float in_scale, float *out_scale) {
#pragma HLS interface ap_fifo port = in0 depth = 197
#pragma HLS interface ap_fifo port = in1 depth = 197
#pragma HLS interface ap_fifo port = in2 depth = 197
#pragma HLS interface ap_fifo port = in3 depth = 197
#pragma HLS interface ap_fifo port = in4 depth = 197
#pragma HLS interface ap_fifo port = in5 depth = 197
#pragma HLS interface ap_fifo port = out0 depth = 197
#pragma HLS interface ap_fifo port = out1 depth = 197
#pragma HLS interface ap_fifo port = out2 depth = 197
#pragma HLS interface ap_fifo port = out3 depth = 197
#pragma HLS interface ap_fifo port = out4 depth = 197
#pragma HLS interface ap_fifo port = out5 depth = 197
#ifdef DEBUG
    FILE *file_shiftmax;
    file_shiftmax = fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/shiftmax.dat", "w");
#endif
    const int8_t I_0 = round((-1.f) / in_scale);

    int8_t max_temp_head0[98];
#pragma HLS array_partition variable = max_temp_head0 type = complete
    int8_t max_temp_head1[98];
#pragma HLS array_partition variable = max_temp_head1 type = complete
    int8_t max_temp_head2[98];
#pragma HLS array_partition variable = max_temp_head2 type = complete
    int8_t max_temp_head3[98];
#pragma HLS array_partition variable = max_temp_head3 type = complete
    int8_t max_temp_head4[98];
#pragma HLS array_partition variable = max_temp_head4 type = complete
    int8_t max_temp_head5[98];
#pragma HLS array_partition variable = max_temp_head5 type = complete

    uint32_t sum_temp_head0[98];
#pragma HLS array_partition variable = sum_temp_head0 type = complete
    uint32_t sum_temp_head1[98];
#pragma HLS array_partition variable = sum_temp_head1 type = complete
    uint32_t sum_temp_head2[98];
#pragma HLS array_partition variable = sum_temp_head2 type = complete
    uint32_t sum_temp_head3[98];
#pragma HLS array_partition variable = sum_temp_head3 type = complete
    uint32_t sum_temp_head4[98];
#pragma HLS array_partition variable = sum_temp_head4 type = complete
    uint32_t sum_temp_head5[98];
#pragma HLS array_partition variable = sum_temp_head5 type = complete

    x_shift_t x_shift_head0[197];
#pragma HLS array_partition variable = x_shift_head0 type = complete
    x_shift_t x_shift_head1[197];
#pragma HLS array_partition variable = x_shift_head1 type = complete
    x_shift_t x_shift_head2[197];
#pragma HLS array_partition variable = x_shift_head2 type = complete
    x_shift_t x_shift_head3[197];
#pragma HLS array_partition variable = x_shift_head3 type = complete
    x_shift_t x_shift_head4[197];
#pragma HLS array_partition variable = x_shift_head4 type = complete
    x_shift_t x_shift_head5[197];
#pragma HLS array_partition variable = x_shift_head5 type = complete

    exp_int_t x_scale_head0[197];
#pragma HLS array_partition variable = x_scale_head0 type = complete
    exp_int_t x_scale_head1[197];
#pragma HLS array_partition variable = x_scale_head1 type = complete
    exp_int_t x_scale_head2[197];
#pragma HLS array_partition variable = x_scale_head2 type = complete
    exp_int_t x_scale_head3[197];
#pragma HLS array_partition variable = x_scale_head3 type = complete
    exp_int_t x_scale_head4[197];
#pragma HLS array_partition variable = x_scale_head4 type = complete
    exp_int_t x_scale_head5[197];
#pragma HLS array_partition variable = x_scale_head5 type = complete

    ap_uint<24> exp_res_head0[197];
#pragma HLS array_partition variable = exp_res_head0 type = complete
    ap_uint<24> exp_res_head1[197];
#pragma HLS array_partition variable = exp_res_head1 type = complete
    ap_uint<24> exp_res_head2[197];
#pragma HLS array_partition variable = exp_res_head2 type = complete
    ap_uint<24> exp_res_head3[197];
#pragma HLS array_partition variable = exp_res_head3 type = complete
    ap_uint<24> exp_res_head4[197];
#pragma HLS array_partition variable = exp_res_head4 type = complete
    ap_uint<24> exp_res_head5[197];
#pragma HLS array_partition variable = exp_res_head5 type = complete

    int32_t sum_head0;
    int32_t sum_head1;
    int32_t sum_head2;
    int32_t sum_head3;
    int32_t sum_head4;
    int32_t sum_head5;

    *out_scale = ((scale_t)1 >> 15).to_float();

    hls::vector<int8_t, 197> in0_vec;
    hls::vector<int8_t, 197> in1_vec;
    hls::vector<int8_t, 197> in2_vec;
    hls::vector<int8_t, 197> in3_vec;
    hls::vector<int8_t, 197> in4_vec;
    hls::vector<int8_t, 197> in5_vec;
#pragma HLS bind_storage variable = in0_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = in1_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = in2_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = in3_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = in4_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = in5_vec type = RAM_1P impl = auto

    hls::vector<ap_int<9>, 197> sub0_vec;
    hls::vector<ap_int<9>, 197> sub1_vec;
    hls::vector<ap_int<9>, 197> sub2_vec;
    hls::vector<ap_int<9>, 197> sub3_vec;
    hls::vector<ap_int<9>, 197> sub4_vec;
    hls::vector<ap_int<9>, 197> sub5_vec;
#pragma HLS bind_storage variable = sub0_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = sub1_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = sub2_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = sub3_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = sub4_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = sub5_vec type = RAM_1P impl = auto

    hls::vector<uint16_t, 197> out0_vec;
    hls::vector<uint16_t, 197> out1_vec;
    hls::vector<uint16_t, 197> out2_vec;
    hls::vector<uint16_t, 197> out3_vec;
    hls::vector<uint16_t, 197> out4_vec;
    hls::vector<uint16_t, 197> out5_vec;
#pragma HLS bind_storage variable = out0_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = out1_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = out2_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = out3_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = out4_vec type = RAM_1P impl = auto
#pragma HLS bind_storage variable = out5_vec type = RAM_1P impl = auto

    for (uint8_t row = 0; row < 197; row++) {
        in0_vec = in0.read();
        in1_vec = in1.read();
        in2_vec = in2.read();
        in3_vec = in3.read();
        in4_vec = in4.read();
        in5_vec = in5.read();

        int8_t max_head0 = in0_vec[0];
        int8_t max_head1 = in1_vec[0];
        int8_t max_head2 = in2_vec[0];
        int8_t max_head3 = in3_vec[0];
        int8_t max_head4 = in4_vec[0];
        int8_t max_head5 = in5_vec[0];

    find_max:
        for (uint8_t i = 0; i < 98; i++) {
#pragma HLS unroll skip_exit_check
            max_temp_head0[i] = in0_vec[i + 1] > in0_vec[i + 1 + 98]
                                    ? in0_vec[i + 1]
                                    : in0_vec[i + 1 + 98];
            max_temp_head1[i] = in1_vec[i + 1] > in1_vec[i + 1 + 98]
                                    ? in1_vec[i + 1]
                                    : in1_vec[i + 1 + 98];
            max_temp_head2[i] = in2_vec[i + 1] > in2_vec[i + 1 + 98]
                                    ? in2_vec[i + 1]
                                    : in2_vec[i + 1 + 98];
            max_temp_head3[i] = in3_vec[i + 1] > in3_vec[i + 1 + 98]
                                    ? in3_vec[i + 1]
                                    : in3_vec[i + 1 + 98];
            max_temp_head4[i] = in4_vec[i + 1] > in4_vec[i + 1 + 98]
                                    ? in4_vec[i + 1]
                                    : in4_vec[i + 1 + 98];
            max_temp_head5[i] = in5_vec[i + 1] > in5_vec[i + 1 + 98]
                                    ? in5_vec[i + 1]
                                    : in5_vec[i + 1 + 98];
        }

        for (uint8_t i = 0; i < 49; i++) {
#pragma HLS unroll skip_exit_check
            max_temp_head0[i] = max_temp_head0[i] > max_temp_head0[i + 49]
                                    ? max_temp_head0[i]
                                    : max_temp_head0[i + 49];
            max_temp_head1[i] = max_temp_head1[i] > max_temp_head1[i + 49]
                                    ? max_temp_head1[i]
                                    : max_temp_head1[i + 49];
            max_temp_head2[i] = max_temp_head2[i] > max_temp_head2[i + 49]
                                    ? max_temp_head2[i]
                                    : max_temp_head2[i + 49];
            max_temp_head3[i] = max_temp_head3[i] > max_temp_head3[i + 49]
                                    ? max_temp_head3[i]
                                    : max_temp_head3[i + 49];
            max_temp_head4[i] = max_temp_head4[i] > max_temp_head4[i + 49]
                                    ? max_temp_head4[i]
                                    : max_temp_head4[i + 49];
            max_temp_head5[i] = max_temp_head5[i] > max_temp_head5[i + 49]
                                    ? max_temp_head5[i]
                                    : max_temp_head5[i + 49];
        }

        for (uint8_t i = 0; i < 25; i++) {
#pragma HLS unroll skip_exit_check
            max_temp_head0[i] = max_temp_head0[i] > max_temp_head0[i + 25]
                                    ? max_temp_head0[i]
                                    : max_temp_head0[i + 25];
            max_temp_head1[i] = max_temp_head1[i] > max_temp_head1[i + 25]
                                    ? max_temp_head1[i]
                                    : max_temp_head1[i + 25];
            max_temp_head2[i] = max_temp_head2[i] > max_temp_head2[i + 25]
                                    ? max_temp_head2[i]
                                    : max_temp_head2[i + 25];
            max_temp_head3[i] = max_temp_head3[i] > max_temp_head3[i + 25]
                                    ? max_temp_head3[i]
                                    : max_temp_head3[i + 25];
            max_temp_head4[i] = max_temp_head4[i] > max_temp_head4[i + 25]
                                    ? max_temp_head4[i]
                                    : max_temp_head4[i + 25];
            max_temp_head5[i] = max_temp_head5[i] > max_temp_head5[i + 25]
                                    ? max_temp_head5[i]
                                    : max_temp_head5[i + 25];
        }

        for (uint8_t i = 0; i < 13; i++) {
#pragma HLS unroll skip_exit_check
            max_temp_head0[i] = max_temp_head0[i] > max_temp_head0[i + 13]
                                    ? max_temp_head0[i]
                                    : max_temp_head0[i + 13];
            max_temp_head1[i] = max_temp_head1[i] > max_temp_head1[i + 13]
                                    ? max_temp_head1[i]
                                    : max_temp_head1[i + 13];
            max_temp_head2[i] = max_temp_head2[i] > max_temp_head2[i + 13]
                                    ? max_temp_head2[i]
                                    : max_temp_head2[i + 13];
            max_temp_head3[i] = max_temp_head3[i] > max_temp_head3[i + 13]
                                    ? max_temp_head3[i]
                                    : max_temp_head3[i + 13];
            max_temp_head4[i] = max_temp_head4[i] > max_temp_head4[i + 13]
                                    ? max_temp_head4[i]
                                    : max_temp_head4[i + 13];
            max_temp_head5[i] = max_temp_head5[i] > max_temp_head5[i + 13]
                                    ? max_temp_head5[i]
                                    : max_temp_head5[i + 13];
        }

        for (uint8_t i = 0; i < 7; i++) {
#pragma HLS unroll skip_exit_check
            max_temp_head0[i] = max_temp_head0[i] > max_temp_head0[i + 7]
                                    ? max_temp_head0[i]
                                    : max_temp_head0[i + 7];
            max_temp_head1[i] = max_temp_head1[i] > max_temp_head1[i + 7]
                                    ? max_temp_head1[i]
                                    : max_temp_head1[i + 7];
            max_temp_head2[i] = max_temp_head2[i] > max_temp_head2[i + 7]
                                    ? max_temp_head2[i]
                                    : max_temp_head2[i + 7];
            max_temp_head3[i] = max_temp_head3[i] > max_temp_head3[i + 7]
                                    ? max_temp_head3[i]
                                    : max_temp_head3[i + 7];
            max_temp_head4[i] = max_temp_head4[i] > max_temp_head4[i + 7]
                                    ? max_temp_head4[i]
                                    : max_temp_head4[i + 7];
            max_temp_head5[i] = max_temp_head5[i] > max_temp_head5[i + 7]
                                    ? max_temp_head5[i]
                                    : max_temp_head5[i + 7];
        }

        for (uint8_t i = 0; i < 4; i++) {
#pragma HLS unroll skip_exit_check
            max_temp_head0[i] = max_temp_head0[i] > max_temp_head0[i + 4]
                                    ? max_temp_head0[i]
                                    : max_temp_head0[i + 4];
            max_temp_head1[i] = max_temp_head1[i] > max_temp_head1[i + 4]
                                    ? max_temp_head1[i]
                                    : max_temp_head1[i + 4];
            max_temp_head2[i] = max_temp_head2[i] > max_temp_head2[i + 4]
                                    ? max_temp_head2[i]
                                    : max_temp_head2[i + 4];
            max_temp_head3[i] = max_temp_head3[i] > max_temp_head3[i + 4]
                                    ? max_temp_head3[i]
                                    : max_temp_head3[i + 4];
            max_temp_head4[i] = max_temp_head4[i] > max_temp_head4[i + 4]
                                    ? max_temp_head4[i]
                                    : max_temp_head4[i + 4];
            max_temp_head5[i] = max_temp_head5[i] > max_temp_head5[i + 4]
                                    ? max_temp_head5[i]
                                    : max_temp_head5[i + 4];
        }

        for (uint8_t i = 0; i < 2; i++) {
#pragma HLS unroll skip_exit_check
            max_temp_head0[i] = max_temp_head0[i] > max_temp_head0[i + 2]
                                    ? max_temp_head0[i]
                                    : max_temp_head0[i + 2];
            max_temp_head1[i] = max_temp_head1[i] > max_temp_head1[i + 2]
                                    ? max_temp_head1[i]
                                    : max_temp_head1[i + 2];
            max_temp_head2[i] = max_temp_head2[i] > max_temp_head2[i + 2]
                                    ? max_temp_head2[i]
                                    : max_temp_head2[i + 2];
            max_temp_head3[i] = max_temp_head3[i] > max_temp_head3[i + 2]
                                    ? max_temp_head3[i]
                                    : max_temp_head3[i + 2];
            max_temp_head4[i] = max_temp_head4[i] > max_temp_head4[i + 2]
                                    ? max_temp_head4[i]
                                    : max_temp_head4[i + 2];
            max_temp_head5[i] = max_temp_head5[i] > max_temp_head5[i + 2]
                                    ? max_temp_head5[i]
                                    : max_temp_head5[i + 2];
        }

        for (uint8_t i = 0; i < 1; i++) {
#pragma HLS unroll skip_exit_check
            max_temp_head0[i] = max_temp_head0[i] > max_temp_head0[i + 1]
                                    ? max_temp_head0[i]
                                    : max_temp_head0[i + 1];
            max_temp_head1[i] = max_temp_head1[i] > max_temp_head1[i + 1]
                                    ? max_temp_head1[i]
                                    : max_temp_head1[i + 1];
            max_temp_head2[i] = max_temp_head2[i] > max_temp_head2[i + 1]
                                    ? max_temp_head2[i]
                                    : max_temp_head2[i + 1];
            max_temp_head3[i] = max_temp_head3[i] > max_temp_head3[i + 1]
                                    ? max_temp_head3[i]
                                    : max_temp_head3[i + 1];
            max_temp_head4[i] = max_temp_head4[i] > max_temp_head4[i + 1]
                                    ? max_temp_head4[i]
                                    : max_temp_head4[i + 1];
            max_temp_head5[i] = max_temp_head5[i] > max_temp_head5[i + 1]
                                    ? max_temp_head5[i]
                                    : max_temp_head5[i + 1];
        }

        max_head0 =
            max_temp_head0[0] > max_head0 ? max_temp_head0[0] : max_head0;
        max_head1 =
            max_temp_head1[0] > max_head1 ? max_temp_head1[0] : max_head1;
        max_head2 =
            max_temp_head2[0] > max_head2 ? max_temp_head2[0] : max_head2;
        max_head3 =
            max_temp_head3[0] > max_head3 ? max_temp_head3[0] : max_head3;
        max_head4 =
            max_temp_head4[0] > max_head4 ? max_temp_head4[0] : max_head4;
        max_head5 =
            max_temp_head5[0] > max_head5 ? max_temp_head5[0] : max_head5;

        for (uint8_t i = 0; i < 197; i++) {
#pragma HLS unroll skip_exit_check
            sub0_vec[i] = in0_vec[i] - max_head0;
            sub1_vec[i] = in1_vec[i] - max_head1;
            sub2_vec[i] = in2_vec[i] - max_head2;
            sub3_vec[i] = in3_vec[i] - max_head3;
            sub4_vec[i] = in4_vec[i] - max_head4;
            sub5_vec[i] = in5_vec[i] - max_head5;
        }

        for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS unroll skip_exit_check
            x_shift_head0[i] =
                sub0_vec[i] + (sub0_vec[i] >> 1) - (sub0_vec[i] >> 4);
            x_shift_head1[i] =
                sub1_vec[i] + (sub1_vec[i] >> 1) - (sub1_vec[i] >> 4);
            x_shift_head2[i] =
                sub2_vec[i] + (sub2_vec[i] >> 1) - (sub2_vec[i] >> 4);
            x_shift_head3[i] =
                sub3_vec[i] + (sub3_vec[i] >> 1) - (sub3_vec[i] >> 4);
            x_shift_head4[i] =
                sub4_vec[i] + (sub4_vec[i] >> 1) - (sub4_vec[i] >> 4);
            x_shift_head5[i] =
                sub5_vec[i] + (sub5_vec[i] >> 1) - (sub5_vec[i] >> 4);
        }

        for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS unroll skip_exit_check
            x_scale_head0[i].q = x_shift_head0[i] / I_0;
            x_scale_head0[i].r = x_shift_head0[i] - x_scale_head0[i].q * I_0;
            x_scale_head1[i].q = x_shift_head1[i] / I_0;
            x_scale_head1[i].r = x_shift_head1[i] - x_scale_head1[i].q * I_0;
            x_scale_head2[i].q = x_shift_head2[i] / I_0;
            x_scale_head2[i].r = x_shift_head2[i] - x_scale_head2[i].q * I_0;
            x_scale_head3[i].q = x_shift_head3[i] / I_0;
            x_scale_head3[i].r = x_shift_head3[i] - x_scale_head3[i].q * I_0;
            x_scale_head4[i].q = x_shift_head4[i] / I_0;
            x_scale_head4[i].r = x_shift_head4[i] - x_scale_head4[i].q * I_0;
            x_scale_head5[i].q = x_shift_head5[i] / I_0;
            x_scale_head5[i].r = x_shift_head5[i] - x_scale_head5[i].q * I_0;

            if (x_scale_head0[i].q > 16) {
                x_scale_head0[i].q = 15;
            }

            if (x_scale_head1[i].q > 16) {
                x_scale_head1[i].q = 15;
            }

            if (x_scale_head2[i].q > 16) {
                x_scale_head2[i].q = 15;
            }

            if (x_scale_head3[i].q > 16) {
                x_scale_head3[i].q = 15;
            }

            if (x_scale_head4[i].q > 16) {
                x_scale_head4[i].q = 15;
            }

            if (x_scale_head5[i].q > 16) {
                x_scale_head5[i].q = 15;
            }
        }

        for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS unroll skip_exit_check
            exp_res_head0[i] = ((x_scale_head0[i].r.to_char() >> 1) - I_0)
                               << (15 - x_scale_head0[i].q.to_uchar());
            exp_res_head1[i] = ((x_scale_head1[i].r.to_char() >> 1) - I_0)
                               << (15 - x_scale_head1[i].q.to_uchar());
            exp_res_head2[i] = ((x_scale_head2[i].r.to_char() >> 1) - I_0)
                               << (15 - x_scale_head2[i].q.to_uchar());
            exp_res_head3[i] = ((x_scale_head3[i].r.to_char() >> 1) - I_0)
                               << (15 - x_scale_head3[i].q.to_uchar());
            exp_res_head4[i] = ((x_scale_head4[i].r.to_char() >> 1) - I_0)
                               << (15 - x_scale_head4[i].q.to_uchar());
            exp_res_head5[i] = ((x_scale_head5[i].r.to_char() >> 1) - I_0)
                               << (15 - x_scale_head5[i].q.to_uchar());
        }

    sum:
        for (uint8_t i = 0; i < 98; i++) {
#pragma HLS unroll skip_exit_check
            sum_temp_head0[i] =
                exp_res_head0[i + 1] + exp_res_head0[i + 1 + 98];
            sum_temp_head1[i] =
                exp_res_head1[i + 1] + exp_res_head1[i + 1 + 98];
            sum_temp_head2[i] =
                exp_res_head2[i + 1] + exp_res_head2[i + 1 + 98];
            sum_temp_head3[i] =
                exp_res_head3[i + 1] + exp_res_head3[i + 1 + 98];
            sum_temp_head4[i] =
                exp_res_head4[i + 1] + exp_res_head4[i + 1 + 98];
            sum_temp_head5[i] =
                exp_res_head5[i + 1] + exp_res_head5[i + 1 + 98];
        }

        for (uint8_t i = 0; i < 49; i++) {
#pragma HLS unroll skip_exit_check
            sum_temp_head0[i] = sum_temp_head0[i] + sum_temp_head0[i + 49];
            sum_temp_head1[i] = sum_temp_head1[i] + sum_temp_head1[i + 49];
            sum_temp_head2[i] = sum_temp_head2[i] + sum_temp_head2[i + 49];
            sum_temp_head3[i] = sum_temp_head3[i] + sum_temp_head3[i + 49];
            sum_temp_head4[i] = sum_temp_head4[i] + sum_temp_head4[i + 49];
            sum_temp_head5[i] = sum_temp_head5[i] + sum_temp_head5[i + 49];
        }

        for (uint8_t i = 0; i < 24; i++) {
#pragma HLS unroll skip_exit_check
            sum_temp_head0[i] = sum_temp_head0[i] + sum_temp_head0[i + 24];
            sum_temp_head1[i] = sum_temp_head1[i] + sum_temp_head1[i + 24];
            sum_temp_head2[i] = sum_temp_head2[i] + sum_temp_head2[i + 24];
            sum_temp_head3[i] = sum_temp_head3[i] + sum_temp_head3[i + 24];
            sum_temp_head4[i] = sum_temp_head4[i] + sum_temp_head4[i + 24];
            sum_temp_head5[i] = sum_temp_head5[i] + sum_temp_head5[i + 24];
        }

        for (uint8_t i = 0; i < 12; i++) {
#pragma HLS unroll skip_exit_check
            sum_temp_head0[i] = sum_temp_head0[i] + sum_temp_head0[i + 12];
            sum_temp_head1[i] = sum_temp_head1[i] + sum_temp_head1[i + 12];
            sum_temp_head2[i] = sum_temp_head2[i] + sum_temp_head2[i + 12];
            sum_temp_head3[i] = sum_temp_head3[i] + sum_temp_head3[i + 12];
            sum_temp_head4[i] = sum_temp_head4[i] + sum_temp_head4[i + 12];
            sum_temp_head5[i] = sum_temp_head5[i] + sum_temp_head5[i + 12];
        }

        for (uint8_t i = 0; i < 6; i++) {
#pragma HLS unroll skip_exit_check
            sum_temp_head0[i] = sum_temp_head0[i] + sum_temp_head0[i + 6];
            sum_temp_head1[i] = sum_temp_head1[i] + sum_temp_head1[i + 6];
            sum_temp_head2[i] = sum_temp_head2[i] + sum_temp_head2[i + 6];
            sum_temp_head3[i] = sum_temp_head3[i] + sum_temp_head3[i + 6];
            sum_temp_head4[i] = sum_temp_head4[i] + sum_temp_head4[i + 6];
            sum_temp_head5[i] = sum_temp_head5[i] + sum_temp_head5[i + 6];
        }

        for (uint8_t i = 0; i < 3; i++) {
#pragma HLS unroll skip_exit_check
            sum_temp_head0[i] = sum_temp_head0[i] + sum_temp_head0[i + 3];
            sum_temp_head1[i] = sum_temp_head1[i] + sum_temp_head1[i + 3];
            sum_temp_head2[i] = sum_temp_head2[i] + sum_temp_head2[i + 3];
            sum_temp_head3[i] = sum_temp_head3[i] + sum_temp_head3[i + 3];
            sum_temp_head4[i] = sum_temp_head4[i] + sum_temp_head4[i + 3];
            sum_temp_head5[i] = sum_temp_head5[i] + sum_temp_head5[i + 3];
        }

        for (uint8_t i = 0; i < 1; i++) {
#pragma HLS unroll skip_exit_check
            sum_temp_head0[i] = sum_temp_head0[i] + sum_temp_head0[i + 1];
            sum_temp_head1[i] = sum_temp_head1[i] + sum_temp_head1[i + 1];
            sum_temp_head2[i] = sum_temp_head2[i] + sum_temp_head2[i + 1];
            sum_temp_head3[i] = sum_temp_head3[i] + sum_temp_head3[i + 1];
            sum_temp_head4[i] = sum_temp_head4[i] + sum_temp_head4[i + 1];
            sum_temp_head5[i] = sum_temp_head5[i] + sum_temp_head5[i + 1];
        }

        sum_head0 = (sum_temp_head0[0] + sum_temp_head0[2]) +
                    (sum_temp_head0[48] + exp_res_head0[0]);
        sum_head1 = (sum_temp_head1[0] + sum_temp_head1[2]) +
                    (sum_temp_head1[48] + exp_res_head1[0]);
        sum_head2 = (sum_temp_head2[0] + sum_temp_head2[2]) +
                    (sum_temp_head2[48] + exp_res_head2[0]);
        sum_head3 = (sum_temp_head3[0] + sum_temp_head3[2]) +
                    (sum_temp_head3[48] + exp_res_head3[0]);
        sum_head4 = (sum_temp_head4[0] + sum_temp_head4[2]) +
                    (sum_temp_head4[48] + exp_res_head4[0]);
        sum_head5 = (sum_temp_head5[0] + sum_temp_head5[2]) +
                    (sum_temp_head5[48] + exp_res_head5[0]);

        const uint32_t factor_scale_head0 = 2147483647u / sum_head0;
        const uint32_t factor_scale_head1 = 2147483647u / sum_head1;
        const uint32_t factor_scale_head2 = 2147483647u / sum_head2;
        const uint32_t factor_scale_head3 = 2147483647u / sum_head3;
        const uint32_t factor_scale_head4 = 2147483647u / sum_head4;
        const uint32_t factor_scale_head5 = 2147483647u / sum_head5;

        for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS unroll skip_exit_check
            out0_vec[i] = (factor_scale_head0 * exp_res_head0[i]) >> 16;
            out1_vec[i] = (factor_scale_head1 * exp_res_head1[i]) >> 16;
            out2_vec[i] = (factor_scale_head2 * exp_res_head2[i]) >> 16;
            out3_vec[i] = (factor_scale_head3 * exp_res_head3[i]) >> 16;
            out4_vec[i] = (factor_scale_head4 * exp_res_head4[i]) >> 16;
            out5_vec[i] = (factor_scale_head5 * exp_res_head5[i]) >> 16;
        }

        out0.write(out0_vec);
        out1.write(out1_vec);
        out2.write(out2_vec);
        out3.write(out3_vec);
        out4.write(out4_vec);
        out5.write(out5_vec);

#ifdef DEBUG
        if (file_shiftmax) {
            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_shiftmax, "%d\n", out0_vec[i]);
            }

            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_shiftmax, "%d\n", out1_vec[i]);
            }

            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_shiftmax, "%d\n", out2_vec[i]);
            }
            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_shiftmax, "%d\n", out3_vec[i]);
            }
            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_shiftmax, "%d\n", out4_vec[i]);
            }
            for (uint8_t i = 0; i < 192; i++) {
                fprintf(file_shiftmax, "%d\n", out5_vec[i]);
            }
        }
#endif
    }
#ifdef DEBUG
    if (file_shiftmax) {
        fclose(file_shiftmax);
    }
#endif
}
}

static void inline int_exp_shift(const int8_t in[SOFTMAX_COL], const int8_t max,
                                 const scale_t scale,
                                 ap_uint<24> out[SOFTMAX_COL]) {
    x_shift_t x_shift[SOFTMAX_COL];
#pragma HLS array_partition variable = x_shift type = complete

    for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS LOOP_TRIPCOUNT min = SOFTMAX_COL max = SOFTMAX_COL
#pragma HLS UNROLL skip_exit_check
        ap_int<9> temp = in[i] - max;
        // x_shift[i] = in[i] + (in[i] >> 1) - (in[i] >> 4);
        x_shift[i] = (ap_int<10>)temp + (ap_int<10>)(temp >> 1) -
                     (ap_int<10>)(temp >> 4);
    }

    exp_int_t x_scale[SOFTMAX_COL];
#pragma HLS array_partition variable = x_scale type = complete

    const int8_t I_0 = (round_fixed((ap_fixed<24, 8>)((ap_fixed<24, 8>)(-1) /
                                                      (ap_fixed<24, 8>)scale)))
                           .to_char();

    for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS LOOP_TRIPCOUNT min = SOFTMAX_COL max = SOFTMAX_COL
#pragma HLS UNROLL skip_exit_check
        x_scale[i].q = x_shift[i] / I_0;
        x_scale[i].r = x_shift[i] - x_scale[i].q * I_0;

        if (x_scale[i].q > 16) {
            x_scale[i].q = 15;
        }
    }

    for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS unroll skip_exit_check
        out[i] = ((x_scale[i].r.to_char() >> 1) - I_0)
                 << (15 - x_scale[i].q.to_uchar());
    }
}

static void shiftmax(const int8_t in[SOFTMAX_COL], const scale_t in_scale,
                     int16_t out[SOFTMAX_COL], scale_t *out_scale) {
    int8_t max = in[0];

    int8_t in_sort[98];
#pragma HLS array_partition variable = in type = complete
#pragma HLS array_partition variable = out type = complete

    for (uint8_t i = 1; i < 99; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 99 max = 99
#pragma HLS UNROLL skip_exit_check
        in_sort[i - 1] = fmax(in[i], in[i + 98]);
    }

    for (uint8_t i = 0; i < 49; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 49 max = 49
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = fmax(in_sort[i], in_sort[i + 49]);
    }

    for (uint8_t i = 0; i < 25; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 25 max = 25
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = fmax(in_sort[i], in_sort[i + 25]);
    }

    for (uint8_t i = 0; i < 13; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 13 max = 13
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = fmax(in_sort[i], in_sort[i + 13]);
    }

    for (uint8_t i = 0; i < 7; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 7 max = 7
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = fmax(in_sort[i], in_sort[i + 7]);
    }

    for (uint8_t i = 0; i < 4; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 4 max = 4
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = fmax(in_sort[i], in_sort[i + 4]);
    }

    for (uint8_t i = 0; i < 2; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 2
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = fmax(in_sort[i], in_sort[i + 2]);
    }

    for (uint8_t i = 0; i < 1; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1
#pragma HLS UNROLL skip_exit_check
        in_sort[i] = fmax(in_sort[i], in_sort[i + 1]);
    }

    max = fmax(in_sort[0], max);

    ap_uint<24> vals[SOFTMAX_COL];
#pragma HLS array_partition variable = vals type = complete
    int_exp_shift(in, max, in_scale, vals);

    // partitioning Array reduce_sum
    ap_uint<25> temp_sum_stage1[99]; // 196 / 2 + 1 = 99
#pragma HLS array_partition variable = temp_sum_stage1 type = complete
    ap_uint<26> temp_sum_stage2[50]; // 98 / 2 + 1 = 50
#pragma HLS array_partition variable = temp_sum_stage2 type = complete
    ap_uint<27> temp_sum_stage3[25]; // 50 / 2 = 25
#pragma HLS array_partition variable = temp_sum_stage3 type = complete
    ap_uint<28> temp_sum_stage4[13]; // 24 / 2 + 1 = 13
#pragma HLS array_partition variable = temp_sum_stage4 type = complete
    ap_uint<29> temp_sum_stage5[7]; // 12 / 2 + 1 = 7
#pragma HLS array_partition variable = temp_sum_stage5 type = complete
    ap_uint<30> temp_sum_stage6[4]; // 6 / 2 + 1 = 4
#pragma HLS array_partition variable = temp_sum_stage6 type = complete
    ap_uint<31> temp_sum_stage7[2]; // 4 / 2 = 2
#pragma HLS array_partition variable = temp_sum_stage7 type = complete

    for (uint8_t i = 0; i < 98; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1
        temp_sum_stage1[i] = vals[i] + vals[i + 98];
    }
    temp_sum_stage1[98] = vals[196];

    for (uint8_t i = 0; i < 49; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1
        temp_sum_stage2[i] = temp_sum_stage1[i] + temp_sum_stage1[i + 49];
    }
    temp_sum_stage2[49] = temp_sum_stage1[98];

    for (uint8_t i = 0; i < 25; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1
        temp_sum_stage3[i] = temp_sum_stage2[i] + temp_sum_stage2[i + 25];
    }

    for (uint8_t i = 0; i < 12; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1
        temp_sum_stage4[i] = temp_sum_stage3[i] + temp_sum_stage3[i + 12];
    }
    temp_sum_stage4[12] = temp_sum_stage3[24];

    for (uint8_t i = 0; i < 6; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1
        temp_sum_stage5[i] = temp_sum_stage4[i] + temp_sum_stage4[i + 6];
    }
    temp_sum_stage5[6] = temp_sum_stage4[12];

    for (uint8_t i = 0; i < 3; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1
        temp_sum_stage6[i] = temp_sum_stage5[i] + temp_sum_stage5[i + 3];
    }
    temp_sum_stage6[3] = temp_sum_stage5[6];

    for (uint8_t i = 0; i < 2; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1
        temp_sum_stage7[i] = temp_sum_stage6[i] + temp_sum_stage6[i + 2];
    }

    uint32_t O = temp_sum_stage7[1] + temp_sum_stage7[0];

    const uint32_t factor_scale = 2147483647u / O;
    *out_scale = ((scale_t)1 >> 15);

    for (uint8_t i = 0; i < SOFTMAX_COL; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = SOFTMAX_COL max = SOFTMAX_COL
        out[i] = (factor_scale * vals[i]) >> 16;
    }
}

void Shiftmax(const int8_t in[SOFTMAX_ROW][SOFTMAX_COL], const scale_t in_scale,
              int16_t out[SOFTMAX_ROW][SOFTMAX_COL], scale_t *out_scale) {
#pragma HLS array_partition variable = in type = block dim = 2 factor = 197
#pragma HLS array_partition variable = out type = block dim = 2 factor = 197

    for (uint8_t i = 0; i < SOFTMAX_ROW; i++) {
#pragma HLS UNROLL skip_exit_check
#pragma HLS LOOP_TRIPCOUNT min = SOFTMAX_ROW max = SOFTMAX_COL
        shiftmax(in[i], in_scale, out[i], out_scale);
    }
}
