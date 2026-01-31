#include "Mat_Mul.h"
//#include <bits/stdint-uintn.h>
#include "ap_fixed.h"
#include "common.h"
#include <cmath>
#include "hls_round_copysign_apfixed.h"
#include "hls_stream.h"
#include "hls_vector.h"

#include <cstdio>

const uint8_t t_dim = DIM;
const uint8_t c_dim = DIM_H;
const uint8_t t_len = LENGTH;

// SYNT PASS
extern "C"
{
    void Matmul_Token_QKV_int(hls::stream<hls::vector<int8_t, 192>> &in,
                              const hls::vector<int8_t, 192> *weight,
                              const hls::vector<qkv_bias_t, 1> *bias,
                              hls::stream<hls::vector<int8_t, 192>> &out_q,
                              hls::stream<hls::vector<int8_t, 192>> &out_k,
                              hls::stream<hls::vector<int8_t, 192>> &out_v,
                              const float in_scale, const float w_scale,
                              const float quant_scale, float *out_scale)
    {
#pragma HLS interface ap_fifo port = in depth = 197
#pragma HLS interface ap_fifo port = out_q depth = 197
#pragma HLS interface ap_fifo port = out_k depth = 197
#pragma HLS interface ap_fifo port = out_v depth = 197
#pragma HLS interface ap_memory port = weight depth = 576
#pragma HLS interface ap_memory port = bias depth = 576

#ifdef DEBUG
        FILE *file_Matmul_Token;
        file_Matmul_Token =
            fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/Matmul_Token.dat", "w");
#endif

        hls::vector<int8_t, 192> Wq_array[192];
#pragma HLS bind_storage variable = Wq_array type = RAM_1P impl = bram

        hls::vector<int8_t, 192> Wk_array[192];
#pragma HLS bind_storage variable = Wk_array type = RAM_1P impl = bram

        hls::vector<int8_t, 192> Wv_array[192];
#pragma HLS bind_storage variable = Wv_array type = RAM_1P impl = bram

        qkv_bias_t Wq_bias[192];
#pragma HLS bind_storage variable = Wq_bias type = RAM_1P impl = auto

        qkv_bias_t Wk_bias[192];
#pragma HLS bind_storage variable = Wk_bias type = RAM_1P impl = auto

        qkv_bias_t Wv_bias[192];
#pragma HLS bind_storage variable = Wv_bias type = RAM_1P impl = auto

    read_q_weights:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(Wq_array + i) = *(weight + i);
        }

    read_k_weights:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(Wk_array + i) = *(weight + i + 192);
        }

    read_v_weights:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(Wv_array + i) = *(weight + i + 384);
        }

    read_q_bias:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(Wq_bias + i) = (*(bias + i + 0))[0];
        }

    read_k_bias:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(Wk_bias + i) = (*(bias + i + 192))[0];
        }

    read_v_bias:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(Wv_bias + i) = (*(bias + i + 384))[0];
        }

        const float o_scale = in_scale * w_scale / quant_scale;
        *out_scale = quant_scale;

        int16_t temp_sum_q[192];
#pragma HLS array_partition variable = temp_sum_q type = complete
        ap_int<17> temp_sum_stage1q[96];
#pragma HLS array_partition variable = temp_sum_stage1q type = complete
        ap_int<18> temp_sum_stage2q[48];
#pragma HLS array_partition variable = temp_sum_stage2q type = complete
        ap_int<19> temp_sum_stage3q[24];
#pragma HLS array_partition variable = temp_sum_stage3q type = complete
        ap_int<20> temp_sum_stage4q[12];
#pragma HLS array_partition variable = temp_sum_stage4q type = complete
        ap_int<21> temp_sum_stage5q[6];
#pragma HLS array_partition variable = temp_sum_stage5q type = complete
        ap_int<22> temp_sum_stage6q[3];
#pragma HLS array_partition variable = temp_sum_stage6q type = complete
        ap_int<24> reduce_sumq;
        hls::vector<int8_t, 192> out_q_vet;

        int16_t temp_sum_k[192];
#pragma HLS array_partition variable = temp_sum_k type = complete
        ap_int<17> temp_sum_stage1k[96];
#pragma HLS array_partition variable = temp_sum_stage1k type = complete
        ap_int<18> temp_sum_stage2k[48];
#pragma HLS array_partition variable = temp_sum_stage2k type = complete
        ap_int<19> temp_sum_stage3k[24];
#pragma HLS array_partition variable = temp_sum_stage3k type = complete
        ap_int<20> temp_sum_stage4k[12];
#pragma HLS array_partition variable = temp_sum_stage4k type = complete
        ap_int<21> temp_sum_stage5k[6];
#pragma HLS array_partition variable = temp_sum_stage5k type = complete
        ap_int<22> temp_sum_stage6k[3];
#pragma HLS array_partition variable = temp_sum_stage6k type = complete
        ap_int<24> reduce_sumk;
        hls::vector<int8_t, 192> out_k_vet;

        int16_t temp_sum_v[192];
#pragma HLS array_partition variable = temp_sum_v type = complete
        ap_int<17> temp_sum_stage1v[96];
#pragma HLS array_partition variable = temp_sum_stage1v type = complete
        ap_int<18> temp_sum_stage2v[48];
#pragma HLS array_partition variable = temp_sum_stage2v type = complete
        ap_int<19> temp_sum_stage3v[24];
#pragma HLS array_partition variable = temp_sum_stage3v type = complete
        ap_int<20> temp_sum_stage4v[12];
#pragma HLS array_partition variable = temp_sum_stage4v type = complete
        ap_int<21> temp_sum_stage5v[6];
#pragma HLS array_partition variable = temp_sum_stage5v type = complete
        ap_int<22> temp_sum_stage6v[3];
#pragma HLS array_partition variable = temp_sum_stage6v type = complete
        ap_int<24> reduce_sumv;
        hls::vector<int8_t, 192> out_v_vet;

    Mar_row_loop:
        for (uint8_t row = 0; row < LENGTH; row++)
        {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

            const hls::vector<int8_t, 192> in_vec = in.read();

        compute_row:
            for (uint8_t col = 0; col < DIM; col++)
            {
#pragma HLS loop_tripcount min = DIM max = DIM

                for (uint8_t j = 0; j < DIM; j++)
                {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                    temp_sum_q[j] = in_vec[j] * Wq_array[col][j];
                    temp_sum_k[j] = in_vec[j] * Wk_array[col][j];
                    temp_sum_v[j] = in_vec[j] * Wv_array[col][j];
                }

            sum:
                for (uint8_t i = 0; i < 96; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage1q[i] = temp_sum_q[i] + temp_sum_q[i + 96];
                    temp_sum_stage1k[i] = temp_sum_k[i] + temp_sum_k[i + 96];
                    temp_sum_stage1v[i] = temp_sum_v[i] + temp_sum_v[i + 96];
                }

                for (uint8_t i = 0; i < 48; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage2q[i] =
                        temp_sum_stage1q[i] + temp_sum_stage1q[i + 48];
                    temp_sum_stage2k[i] =
                        temp_sum_stage1k[i] + temp_sum_stage1k[i + 48];
                    temp_sum_stage2v[i] =
                        temp_sum_stage1v[i] + temp_sum_stage1v[i + 48];
                }

                for (uint8_t i = 0; i < 24; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage3q[i] =
                        temp_sum_stage2q[i] + temp_sum_stage2q[i + 24];
                    temp_sum_stage3k[i] =
                        temp_sum_stage2k[i] + temp_sum_stage2k[i + 24];
                    temp_sum_stage3v[i] =
                        temp_sum_stage2v[i] + temp_sum_stage2v[i + 24];
                }

                for (uint8_t i = 0; i < 12; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage4q[i] =
                        temp_sum_stage3q[i] + temp_sum_stage3q[i + 12];
                    temp_sum_stage4k[i] =
                        temp_sum_stage3k[i] + temp_sum_stage3k[i + 12];
                    temp_sum_stage4v[i] =
                        temp_sum_stage3v[i] + temp_sum_stage3v[i + 12];
                }

                for (uint8_t i = 0; i < 6; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage5q[i] =
                        temp_sum_stage4q[i] + temp_sum_stage4q[i + 6];
                    temp_sum_stage5k[i] =
                        temp_sum_stage4k[i] + temp_sum_stage4k[i + 6];
                    temp_sum_stage5v[i] =
                        temp_sum_stage4v[i] + temp_sum_stage4v[i + 6];
                }

                for (uint8_t i = 0; i < 3; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage6q[i] =
                        temp_sum_stage5q[i] + temp_sum_stage5q[i + 3];
                    temp_sum_stage6k[i] =
                        temp_sum_stage5k[i] + temp_sum_stage5k[i + 3];
                    temp_sum_stage6v[i] =
                        temp_sum_stage5v[i] + temp_sum_stage5v[i + 3];
                }

                reduce_sumq = (temp_sum_stage6q[0] + temp_sum_stage6q[1]) +
                              (temp_sum_stage6q[2] + Wq_bias[col]);
                reduce_sumk = (temp_sum_stage6k[0] + temp_sum_stage6k[1]) +
                              (temp_sum_stage6k[2] + Wk_bias[col]);
                reduce_sumv = (temp_sum_stage6v[0] + temp_sum_stage6v[1]) +
                              (temp_sum_stage6v[2] + Wv_bias[col]);

                out_q_vet[col] = round(reduce_sumq * o_scale);
                out_k_vet[col] = round(reduce_sumk * o_scale);
                out_v_vet[col] = round(reduce_sumv * o_scale);
            }

            out_q.write(out_q_vet);
            out_k.write(out_k_vet);
            out_v.write(out_v_vet);

#ifdef DEBUG
            if (file_Matmul_Token)
            {
                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_Matmul_Token, "%d\n", out_q_vet[i]);
                }

                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_Matmul_Token, "%d\n", out_k_vet[i]);
                }

                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_Matmul_Token, "%d\n", out_v_vet[i]);
                }
            }
#endif
        }

#ifdef DEBUG
        if (file_Matmul_Token)
        {
            fclose(file_Matmul_Token);
        }
#endif
    }

    void Matmul_Q_KT(hls::stream<hls::vector<int8_t, 192>> &in_q,
                     hls::stream<hls::vector<int8_t, 192>> &in_k,
                     hls::stream<hls::vector<int8_t, 197>> &out0,
                     hls::stream<hls::vector<int8_t, 197>> &out1,
                     hls::stream<hls::vector<int8_t, 197>> &out2,
                     hls::stream<hls::vector<int8_t, 197>> &out3,
                     hls::stream<hls::vector<int8_t, 197>> &out4,
                     hls::stream<hls::vector<int8_t, 197>> &out5,
                     const float inq_scale, const float ink_scale,
                     const float quant_scale, float *out_scale)
    {
#pragma HLS interface ap_fifo port = in_q depth = 197
#pragma HLS interface ap_fifo port = in_k depth = 197
#pragma HLS interface ap_fifo port = out0 depth = 197
#pragma HLS interface ap_fifo port = out1 depth = 197
#pragma HLS interface ap_fifo port = out2 depth = 197
#pragma HLS interface ap_fifo port = out3 depth = 197
#pragma HLS interface ap_fifo port = out4 depth = 197
#pragma HLS interface ap_fifo port = out5 depth = 197

#ifdef DEBUG
        FILE *file_Matmul_Q_KT;
        file_Matmul_Q_KT =
            fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/Matmul_Q_KT.dat", "w");
#endif

        hls::vector<int8_t, 192> Mk_array[197];
#pragma HLS bind_storage variable = Mk_array type = RAM_1P impl = bram

    read_k:
        for (uint8_t i = 0; i < 197; i++)
        {
            *(Mk_array + i) = in_k.read();
        }

        const static float o_scale =
            inq_scale * ink_scale * 0.17677669529663687 / quant_scale;
        *out_scale = quant_scale;

        // partitioning reduce sum reg
        int16_t temp_sum_head0[32];
#pragma HLS array_partition variable = temp_sum_head0 type = complete
        ap_int<17> temp_sum_stage0_head0[16];
#pragma HLS array_partition variable = temp_sum_stage0_head0 type = complete
        ap_int<18> temp_sum_stage1_head0[8];
#pragma HLS array_partition variable = temp_sum_stage1_head0 type = complete
        ap_int<19> temp_sum_stage2_head0[4];
#pragma HLS array_partition variable = temp_sum_stage2_head0 type = complete
        ap_int<20> temp_sum_stage3_head0[2];
#pragma HLS array_partition variable = temp_sum_stage3_head0 type = complete
        ap_int<21> sum_head0;

        int16_t temp_sum_head1[32];
#pragma HLS array_partition variable = temp_sum_head1 type = complete
        ap_int<17> temp_sum_stage0_head1[16];
#pragma HLS array_partition variable = temp_sum_stage0_head1 type = complete
        ap_int<18> temp_sum_stage1_head1[8];
#pragma HLS array_partition variable = temp_sum_stage1_head1 type = complete
        ap_int<19> temp_sum_stage2_head1[4];
#pragma HLS array_partition variable = temp_sum_stage2_head1 type = complete
        ap_int<20> temp_sum_stage3_head1[2];
#pragma HLS array_partition variable = temp_sum_stage3_head1 type = complete
        ap_int<21> sum_head1;

        int16_t temp_sum_head2[32];
#pragma HLS array_partition variable = temp_sum_head2 type = complete
        ap_int<17> temp_sum_stage0_head2[16];
#pragma HLS array_partition variable = temp_sum_stage0_head2 type = complete
        ap_int<18> temp_sum_stage1_head2[8];
#pragma HLS array_partition variable = temp_sum_stage1_head2 type = complete
        ap_int<19> temp_sum_stage2_head2[4];
#pragma HLS array_partition variable = temp_sum_stage2_head2 type = complete
        ap_int<20> temp_sum_stage3_head2[2];
#pragma HLS array_partition variable = temp_sum_stage3_head2 type = complete
        ap_int<21> sum_head2;

        int16_t temp_sum_head3[32];
#pragma HLS array_partition variable = temp_sum_head3 type = complete
        ap_int<17> temp_sum_stage0_head3[16];
#pragma HLS array_partition variable = temp_sum_stage0_head3 type = complete
        ap_int<18> temp_sum_stage1_head3[8];
#pragma HLS array_partition variable = temp_sum_stage1_head3 type = complete
        ap_int<19> temp_sum_stage2_head3[4];
#pragma HLS array_partition variable = temp_sum_stage2_head3 type = complete
        ap_int<20> temp_sum_stage3_head3[2];
#pragma HLS array_partition variable = temp_sum_stage3_head3 type = complete
        ap_int<21> sum_head3;

        int16_t temp_sum_head4[32];
#pragma HLS array_partition variable = temp_sum_head4 type = complete
        ap_int<17> temp_sum_stage0_head4[16];
#pragma HLS array_partition variable = temp_sum_stage0_head4 type = complete
        ap_int<18> temp_sum_stage1_head4[8];
#pragma HLS array_partition variable = temp_sum_stage1_head4 type = complete
        ap_int<19> temp_sum_stage2_head4[4];
#pragma HLS array_partition variable = temp_sum_stage2_head4 type = complete
        ap_int<20> temp_sum_stage3_head4[2];
#pragma HLS array_partition variable = temp_sum_stage3_head4 type = complete
        ap_int<21> sum_head4;

        int16_t temp_sum_head5[32];
#pragma HLS array_partition variable = temp_sum_head5 type = complete
        ap_int<17> temp_sum_stage0_head5[16];
#pragma HLS array_partition variable = temp_sum_stage0_head5 type = complete
        ap_int<18> temp_sum_stage1_head5[8];
#pragma HLS array_partition variable = temp_sum_stage1_head5 type = complete
        ap_int<19> temp_sum_stage2_head5[4];
#pragma HLS array_partition variable = temp_sum_stage2_head5 type = complete
        ap_int<20> temp_sum_stage3_head5[2];
#pragma HLS array_partition variable = temp_sum_stage3_head5 type = complete
        ap_int<21> sum_head5;

        hls::vector<int8_t, 197> head0_out;
        hls::vector<int8_t, 197> head1_out;
        hls::vector<int8_t, 197> head2_out;
        hls::vector<int8_t, 197> head3_out;
        hls::vector<int8_t, 197> head4_out;
        hls::vector<int8_t, 197> head5_out;

        for (uint8_t row = 0; row < 197; row++)
        {
            const hls::vector<int8_t, 192> row_data = in_q.read();

            for (uint8_t col = 0; col < 197; col++)
            {
#pragma HLS loop_tripcount min = 197 max = 197

                for (uint8_t i = 0; i < 32; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_head0[i] = row_data[i + 0] * Mk_array[col][i + 0];
                    temp_sum_head1[i] = row_data[i + 32] * Mk_array[col][i + 32];
                    temp_sum_head2[i] = row_data[i + 64] * Mk_array[col][i + 64];
                    temp_sum_head3[i] = row_data[i + 96] * Mk_array[col][i + 96];
                    temp_sum_head4[i] = row_data[i + 128] * Mk_array[col][i + 128];
                    temp_sum_head5[i] = row_data[i + 160] * Mk_array[col][i + 160];
                }

                for (uint8_t i = 0; i < 16; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage0_head0[i] =
                        temp_sum_head0[i + 0] + temp_sum_head0[i + 16];
                    temp_sum_stage0_head1[i] =
                        temp_sum_head1[i + 0] + temp_sum_head1[i + 16];
                    temp_sum_stage0_head2[i] =
                        temp_sum_head2[i + 0] + temp_sum_head2[i + 16];
                    temp_sum_stage0_head3[i] =
                        temp_sum_head3[i + 0] + temp_sum_head3[i + 16];
                    temp_sum_stage0_head4[i] =
                        temp_sum_head4[i + 0] + temp_sum_head4[i + 16];
                    temp_sum_stage0_head5[i] =
                        temp_sum_head5[i + 0] + temp_sum_head5[i + 16];
                }

                for (uint8_t i = 0; i < 8; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage1_head0[i] =
                        temp_sum_stage0_head0[i + 0] + temp_sum_stage0_head0[i + 8];
                    temp_sum_stage1_head1[i] =
                        temp_sum_stage0_head1[i + 0] + temp_sum_stage0_head1[i + 8];
                    temp_sum_stage1_head2[i] =
                        temp_sum_stage0_head2[i + 0] + temp_sum_stage0_head2[i + 8];
                    temp_sum_stage1_head3[i] =
                        temp_sum_stage0_head3[i + 0] + temp_sum_stage0_head3[i + 8];
                    temp_sum_stage1_head4[i] =
                        temp_sum_stage0_head4[i + 0] + temp_sum_stage0_head4[i + 8];
                    temp_sum_stage1_head5[i] =
                        temp_sum_stage0_head5[i + 0] + temp_sum_stage0_head5[i + 8];
                }

                for (uint8_t i = 0; i < 4; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage2_head0[i] =
                        temp_sum_stage1_head0[i + 0] + temp_sum_stage1_head0[i + 4];
                    temp_sum_stage2_head1[i] =
                        temp_sum_stage1_head1[i + 0] + temp_sum_stage1_head1[i + 4];
                    temp_sum_stage2_head2[i] =
                        temp_sum_stage1_head2[i + 0] + temp_sum_stage1_head2[i + 4];
                    temp_sum_stage2_head3[i] =
                        temp_sum_stage1_head3[i + 0] + temp_sum_stage1_head3[i + 4];
                    temp_sum_stage2_head4[i] =
                        temp_sum_stage1_head4[i + 0] + temp_sum_stage1_head4[i + 4];
                    temp_sum_stage2_head5[i] =
                        temp_sum_stage1_head5[i + 0] + temp_sum_stage1_head5[i + 4];
                }

                for (uint8_t i = 0; i < 2; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage3_head0[i] =
                        temp_sum_stage2_head0[i + 0] + temp_sum_stage2_head0[i + 2];
                    temp_sum_stage3_head1[i] =
                        temp_sum_stage2_head1[i + 0] + temp_sum_stage2_head1[i + 2];
                    temp_sum_stage3_head2[i] =
                        temp_sum_stage2_head2[i + 0] + temp_sum_stage2_head2[i + 2];
                    temp_sum_stage3_head3[i] =
                        temp_sum_stage2_head3[i + 0] + temp_sum_stage2_head3[i + 2];
                    temp_sum_stage3_head4[i] =
                        temp_sum_stage2_head4[i + 0] + temp_sum_stage2_head4[i + 2];
                    temp_sum_stage3_head5[i] =
                        temp_sum_stage2_head5[i + 0] + temp_sum_stage2_head5[i + 2];
                }

                sum_head0 = temp_sum_stage3_head0[0] + temp_sum_stage3_head0[1];
                sum_head1 = temp_sum_stage3_head1[0] + temp_sum_stage3_head1[1];
                sum_head2 = temp_sum_stage3_head2[0] + temp_sum_stage3_head2[1];
                sum_head3 = temp_sum_stage3_head3[0] + temp_sum_stage3_head3[1];
                sum_head4 = temp_sum_stage3_head4[0] + temp_sum_stage3_head4[1];
                sum_head5 = temp_sum_stage3_head5[0] + temp_sum_stage3_head5[1];

                head0_out[col] = round(sum_head0 * o_scale);
                head1_out[col] = round(sum_head1 * o_scale);
                head2_out[col] = round(sum_head2 * o_scale);
                head3_out[col] = round(sum_head3 * o_scale);
                head4_out[col] = round(sum_head4 * o_scale);
                head5_out[col] = round(sum_head5 * o_scale);
            }

            out0.write(head0_out);
            out1.write(head1_out);
            out2.write(head2_out);
            out3.write(head3_out);
            out4.write(head4_out);
            out5.write(head5_out);

#ifdef DEBUG
            if (file_Matmul_Q_KT)
            {
                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Matmul_Q_KT, "%d\n", head0_out[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Matmul_Q_KT, "%d\n", head1_out[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Matmul_Q_KT, "%d\n", head2_out[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Matmul_Q_KT, "%d\n", head3_out[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Matmul_Q_KT, "%d\n", head4_out[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Matmul_Q_KT, "%d\n", head5_out[i]);
                }
            }
#endif
        }

#ifdef DEBUG
        if (file_Matmul_Q_KT)
        {
            fclose(file_Matmul_Q_KT);
        }
#endif
    }

    void Mar_Add(hls::stream<hls::vector<int8_t, 197>> &in0,
                 hls::stream<hls::vector<int8_t, 197>> &in1,
                 hls::stream<hls::vector<int8_t, 197>> &in2,
                 hls::stream<hls::vector<int8_t, 197>> &in3,
                 hls::stream<hls::vector<int8_t, 197>> &in4,
                 hls::stream<hls::vector<int8_t, 197>> &in5,
                 const hls::vector<int8_t, 197> *rel_bias_0,
                 const hls::vector<int8_t, 197> *rel_bias_1,
                 const hls::vector<int8_t, 197> *rel_bias_2,
                 const hls::vector<int8_t, 197> *rel_bias_3,
                 const hls::vector<int8_t, 197> *rel_bias_4,
                 const hls::vector<int8_t, 197> *rel_bias_5,
                 hls::stream<hls::vector<int8_t, 197>> &out0,
                 hls::stream<hls::vector<int8_t, 197>> &out1,
                 hls::stream<hls::vector<int8_t, 197>> &out2,
                 hls::stream<hls::vector<int8_t, 197>> &out3,
                 hls::stream<hls::vector<int8_t, 197>> &out4,
                 hls::stream<hls::vector<int8_t, 197>> &out5, float *out_scale)
    {
#pragma HLS interface ap_fifo port = in0 depth = 197
#pragma HLS interface ap_fifo port = in1 depth = 197
#pragma HLS interface ap_fifo port = in2 depth = 197
#pragma HLS interface ap_fifo port = in3 depth = 197
#pragma HLS interface ap_fifo port = in4 depth = 197
#pragma HLS interface ap_fifo port = in5 depth = 197
#pragma HLS interface ap_memory port = rel_bias_0 depth = 197
#pragma HLS interface ap_memory port = rel_bias_1 depth = 197
#pragma HLS interface ap_memory port = rel_bias_2 depth = 197
#pragma HLS interface ap_memory port = rel_bias_3 depth = 197
#pragma HLS interface ap_memory port = rel_bias_4 depth = 197
#pragma HLS interface ap_memory port = rel_bias_5 depth = 197
#pragma HLS interface ap_fifo port = out0 depth = 197
#pragma HLS interface ap_fifo port = out1 depth = 197
#pragma HLS interface ap_fifo port = out2 depth = 197
#pragma HLS interface ap_fifo port = out3 depth = 197
#pragma HLS interface ap_fifo port = out4 depth = 197
#pragma HLS interface ap_fifo port = out5 depth = 197

#ifdef DEBUG
        FILE *file_Mar_Add;
        file_Mar_Add = fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/Mar_Add.dat", "w");
#endif

        ap_int<9> in_head0[LENGTH];
        ap_int<9> in_head1[LENGTH];
        ap_int<9> in_head2[LENGTH];
        ap_int<9> in_head3[LENGTH];
        ap_int<9> in_head4[LENGTH];
        ap_int<9> in_head5[LENGTH];
#pragma HLS array_partition variable = in_head0 type = complete
#pragma HLS array_partition variable = in_head1 type = complete
#pragma HLS array_partition variable = in_head2 type = complete
#pragma HLS array_partition variable = in_head3 type = complete
#pragma HLS array_partition variable = in_head4 type = complete
#pragma HLS array_partition variable = in_head5 type = complete

        int8_t in2_head0[LENGTH];
        int8_t in2_head1[LENGTH];
        int8_t in2_head2[LENGTH];
        int8_t in2_head3[LENGTH];
        int8_t in2_head4[LENGTH];
        int8_t in2_head5[LENGTH];
#pragma HLS array_partition variable = in2_head0 type = complete
#pragma HLS array_partition variable = in2_head1 type = complete
#pragma HLS array_partition variable = in2_head2 type = complete
#pragma HLS array_partition variable = in2_head3 type = complete
#pragma HLS array_partition variable = in2_head4 type = complete
#pragma HLS array_partition variable = in2_head5 type = complete

        ap_int<9> res_head0[LENGTH];
        ap_int<9> res_head1[LENGTH];
        ap_int<9> res_head2[LENGTH];
        ap_int<9> res_head3[LENGTH];
        ap_int<9> res_head4[LENGTH];
        ap_int<9> res_head5[LENGTH];
#pragma HLS array_partition variable = res_head0 type = complete
#pragma HLS array_partition variable = res_head1 type = complete
#pragma HLS array_partition variable = res_head2 type = complete
#pragma HLS array_partition variable = res_head3 type = complete
#pragma HLS array_partition variable = res_head4 type = complete
#pragma HLS array_partition variable = res_head5 type = complete

        const ap_ufixed<8, 1, AP_RND, AP_SAT> scale1 = 1.7382;
        *out_scale = 0.06704280525445938;

        hls::vector<int8_t, 197> out_data0[2];
#pragma HLS bind_storage variable = out_data0 type = RAM_2P impl = bram
        hls::vector<int8_t, 197> out_data1[2];
#pragma HLS bind_storage variable = out_data1 type = RAM_2P impl = bram
        hls::vector<int8_t, 197> out_data2[2];
#pragma HLS bind_storage variable = out_data2 type = RAM_2P impl = bram
        hls::vector<int8_t, 197> out_data3[2];
#pragma HLS bind_storage variable = out_data3 type = RAM_2P impl = bram
        hls::vector<int8_t, 197> out_data4[2];
#pragma HLS bind_storage variable = out_data4 type = RAM_2P impl = bram
        hls::vector<int8_t, 197> out_data5[2];
#pragma HLS bind_storage variable = out_data5 type = RAM_2P impl = bram

        for (uint8_t row = 0; row < LENGTH; row++)
        {
#pragma HLS loop_tripcount min = t_len max = t_len
            out_data0[0] = in0.read();
            out_data1[0] = in1.read();
            out_data2[0] = in2.read();
            out_data3[0] = in3.read();
            out_data4[0] = in4.read();
            out_data5[0] = in5.read();

            for (uint8_t i = 0; i < LENGTH; i++)
            {
#pragma HLS unroll skip_exit_check
                in2_head0[i] = (*(rel_bias_0 + row))[i];
                in2_head1[i] = (*(rel_bias_1 + row))[i];
                in2_head2[i] = (*(rel_bias_2 + row))[i];
                in2_head3[i] = (*(rel_bias_3 + row))[i];
                in2_head4[i] = (*(rel_bias_4 + row))[i];
                in2_head5[i] = (*(rel_bias_5 + row))[i];
            }

            for (uint8_t i = 0; i < LENGTH; i++)
            {
#pragma HLS unroll skip_exit_check
                in_head0[i] = round_fixed(scale1 * (*(out_data0))[i]).to_ap_int();
                in_head1[i] = round_fixed(scale1 * (*(out_data1))[i]).to_ap_int();
                in_head2[i] = round_fixed(scale1 * (*(out_data2))[i]).to_ap_int();
                in_head3[i] = round_fixed(scale1 * (*(out_data3))[i]).to_ap_int();
                in_head4[i] = round_fixed(scale1 * (*(out_data4))[i]).to_ap_int();
                in_head5[i] = round_fixed(scale1 * (*(out_data5))[i]).to_ap_int();
            }

            for (uint8_t i = 0; i < LENGTH; i++)
            {
#pragma HLS unroll skip_exit_check
                res_head0[i] = in_head0[i] + in2_head0[i];
                res_head1[i] = in_head1[i] + in2_head1[i];
                res_head2[i] = in_head2[i] + in2_head2[i];
                res_head3[i] = in_head3[i] + in2_head3[i];
                res_head4[i] = in_head4[i] + in2_head4[i];
                res_head5[i] = in_head5[i] + in2_head5[i];
            }

            for (uint8_t i = 0; i < LENGTH; i++)
            {
#pragma HLS unroll skip_exit_check
                // 0x080 => 0'1000'0000 = 128
                // 0x180 => 1'1000'0000 = -128
                if (res_head0[i] > 127)
                {
                    (*(out_data0 + 1))[i] = 127;
                }
                else if (res_head0[i] < -128)
                {
                    (*(out_data0 + 1))[i] = -128;
                }
                else
                {
                    (*(out_data0 + 1))[i] = res_head0[i];
                };

                if (res_head1[i] > 127)
                {
                    (*(out_data1 + 1))[i] = 127;
                }
                else if (res_head1[i] < -128)
                {
                    (*(out_data1 + 1))[i] = -128;
                }
                else
                {
                    (*(out_data1 + 1))[i] = res_head1[i];
                };

                if (res_head2[i] > 127)
                {
                    (*(out_data2 + 1))[i] = 127;
                }
                else if (res_head2[i] < -128)
                {
                    (*(out_data2 + 1))[i] = -128;
                }
                else
                {
                    (*(out_data2 + 1))[i] = res_head2[i];
                };

                if (res_head3[i] > 127)
                {
                    (*(out_data3 + 1))[i] = 127;
                }
                else if (res_head3[i] < -128)
                {
                    (*(out_data3 + 1))[i] = -128;
                }
                else
                {
                    (*(out_data3 + 1))[i] = res_head3[i];
                };

                if (res_head4[i] > 127)
                {
                    (*(out_data4 + 1))[i] = 127;
                }
                else if (res_head4[i] < -128)
                {
                    (*(out_data4 + 1))[i] = -128;
                }
                else
                {
                    (*(out_data4 + 1))[i] = res_head4[i];
                };

                if (res_head5[i] > 127)
                {
                    (*(out_data5 + 1))[i] = 127;
                }
                else if (res_head5[i] < -128)
                {
                    (*(out_data5 + 1))[i] = -128;
                }
                else
                {
                    (*(out_data5 + 1))[i] = res_head5[i];
                };
            }

            out0.write(*(out_data0 + 1));
            out1.write(*(out_data1 + 1));
            out2.write(*(out_data2 + 1));
            out3.write(*(out_data3 + 1));
            out4.write(*(out_data4 + 1));
            out5.write(*(out_data5 + 1));

#ifdef DEBUG
            if (file_Mar_Add)
            {
                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Mar_Add, "%d\n", (*(out_data0 + 1))[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Mar_Add, "%d\n", (*(out_data1 + 1))[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Mar_Add, "%d\n", (*(out_data2 + 1))[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Mar_Add, "%d\n", (*(out_data3 + 1))[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Mar_Add, "%d\n", (*(out_data4 + 1))[i]);
                }

                for (uint8_t i = 0; i < 197; i++)
                {
                    fprintf(file_Mar_Add, "%d\n", (*(out_data5 + 1))[i]);
                }
            }
#endif
        }
#ifdef DEBUG
        if (file_Mar_Add)
        {
            fclose(file_Mar_Add);
        }
#endif
    }

    void Matmul_V(hls::stream<hls::vector<uint16_t, 197>> &in0,
                  hls::stream<hls::vector<uint16_t, 197>> &in1,
                  hls::stream<hls::vector<uint16_t, 197>> &in2,
                  hls::stream<hls::vector<uint16_t, 197>> &in3,
                  hls::stream<hls::vector<uint16_t, 197>> &in4,
                  hls::stream<hls::vector<uint16_t, 197>> &in5,
                  hls::stream<hls::vector<int16_t, 192>> &out,
                  hls::stream<hls::vector<int8_t, 192>> &in_v,
                  const float inv_scale, const float in_scale,
                  const float quant_scale, float *out_scale)
    {
#pragma HLS interface ap_fifo port = in0 depth = 197
#pragma HLS interface ap_fifo port = in1 depth = 197
#pragma HLS interface ap_fifo port = in2 depth = 197
#pragma HLS interface ap_fifo port = in3 depth = 197
#pragma HLS interface ap_fifo port = in4 depth = 197
#pragma HLS interface ap_fifo port = in5 depth = 197
#pragma HLS interface ap_fifo port = in_v depth = 197
#pragma HLS interface ap_fifo port = out depth = 197

#ifdef DEBUG
        FILE *file_Matmul_V;
        file_Matmul_V = fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/Matmul_V.dat", "w");
#endif

        int8_t v_Mar_head0[197][32];
#pragma HLS bind_storage variable = v_Mar_head0 type = RAM_1P impl = auto

        int8_t v_Mar_head1[197][32];
#pragma HLS bind_storage variable = v_Mar_head1 type = RAM_1P impl = auto

        int8_t v_Mar_head2[197][32];
#pragma HLS bind_storage variable = v_Mar_head2 type = RAM_1P impl = auto

        int8_t v_Mar_head3[197][32];
#pragma HLS bind_storage variable = v_Mar_head3 type = RAM_1P impl = auto

        int8_t v_Mar_head4[197][32];
#pragma HLS bind_storage variable = v_Mar_head4 type = RAM_1P impl = auto

        int8_t v_Mar_head5[197][32];
#pragma HLS bind_storage variable = v_Mar_head5 type = RAM_1P impl = auto

        const float scaling_factor = in_scale * inv_scale / quant_scale;
        *out_scale = quant_scale;

        for (uint8_t i = 0; i < 197; i++)
        {
#pragma HLS loop_tripcount min = 197 max = 197
            const hls::vector<int8_t, 192> vec = in_v.read();

            for (uint8_t j = 0; j < 32; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(v_Mar_head0 + i))[j] = vec[j];
            }

            for (uint8_t j = 0; j < 32; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(v_Mar_head1 + i))[j] = vec[j + 32];
            }

            for (uint8_t j = 0; j < 32; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(v_Mar_head2 + i))[j] = vec[j + 64];
            }

            for (uint8_t j = 0; j < 32; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(v_Mar_head3 + i))[j] = vec[j + 96];
            }

            for (uint8_t j = 0; j < 32; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(v_Mar_head4 + i))[j] = vec[j + 128];
            }

            for (uint8_t j = 0; j < 32; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(v_Mar_head5 + i))[j] = vec[j + 160];
            }
        }

        hls::vector<int32_t, 197> temp_sum_stage0_head0;
        hls::vector<int32_t, 197> temp_sum_stage0_head1;
        hls::vector<int32_t, 197> temp_sum_stage0_head2;
        hls::vector<int32_t, 197> temp_sum_stage0_head3;
        hls::vector<int32_t, 197> temp_sum_stage0_head4;
        hls::vector<int32_t, 197> temp_sum_stage0_head5;

        hls::vector<int16_t, 192> out_vec;

        for (uint8_t row = 0; row < 197; row++)
        {
            hls::vector<uint16_t, 197> in0_vec = in0.read();
            hls::vector<uint16_t, 197> in1_vec = in1.read();
            hls::vector<uint16_t, 197> in2_vec = in2.read();
            hls::vector<uint16_t, 197> in3_vec = in3.read();
            hls::vector<uint16_t, 197> in4_vec = in4.read();
            hls::vector<uint16_t, 197> in5_vec = in5.read();

            for (int col = 0; col < DIM_H; col++)
            {
#pragma HLS loop_tripcount min = c_dim max = c_dim

            Mul:
                for (int j = 0; j < LENGTH; j++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage0_head0[j] = in0_vec[j] * v_Mar_head0[j][col];
                    temp_sum_stage0_head1[j] = in1_vec[j] * v_Mar_head1[j][col];
                    temp_sum_stage0_head2[j] = in2_vec[j] * v_Mar_head2[j][col];
                    temp_sum_stage0_head3[j] = in3_vec[j] * v_Mar_head3[j][col];
                    temp_sum_stage0_head4[j] = in4_vec[j] * v_Mar_head4[j][col];
                    temp_sum_stage0_head5[j] = in5_vec[j] * v_Mar_head5[j][col];
                }

                int32_t sum_head0 = temp_sum_stage0_head0.reduce_add();
                int32_t sum_head1 = temp_sum_stage0_head1.reduce_add();
                int32_t sum_head2 = temp_sum_stage0_head2.reduce_add();
                int32_t sum_head3 = temp_sum_stage0_head3.reduce_add();
                int32_t sum_head4 = temp_sum_stage0_head4.reduce_add();
                int32_t sum_head5 = temp_sum_stage0_head5.reduce_add();

                out_vec[col + 0] = round(sum_head0 * scaling_factor);
                out_vec[col + 32] = round(sum_head1 * scaling_factor);
                out_vec[col + 64] = round(sum_head2 * scaling_factor);
                out_vec[col + 96] = round(sum_head3 * scaling_factor);
                out_vec[col + 129] = round(sum_head4 * scaling_factor);
                out_vec[col + 160] = round(sum_head5 * scaling_factor);
            }

            out.write(out_vec);

#ifdef DEBUG
            if (file_Matmul_V)
            {
                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_Matmul_V, "%d\n", out_vec[i]);
                }
            }
#endif
        }

#ifdef DEBUG
        if (file_Matmul_V)
        {
            fclose(file_Matmul_V);
        }
#endif
    }

    void Matmul_Projection_int(hls::stream<hls::vector<int16_t, 192>> &in,
                               const hls::vector<int8_t, 192> *weight,
                               const hls::vector<qkv_bias_t, 1> *bias,
                               hls::stream<hls::vector<int16_t, 192>> &out,
                               const float in_scale, const float w_scale,
                               const float quant_scale, float *out_scale)
    {
#pragma HLS interface ap_fifo port = in depth = 197
#pragma HLS interface ap_fifo port = out depth = 197
#pragma HLS interface ap_memory port = weight depth = 192
#pragma HLS interface ap_memory port = bias depth = 192

#ifdef DEBUG
        FILE *file_Matmul_Projection;
        file_Matmul_Projection =
            fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/Matmul_Projection.dat", "w");
#endif

        hls::vector<int8_t, 192> Wp_array[192];
#pragma HLS bind_storage variable = Wp_array type = RAM_1P impl = bram

        qkv_bias_t Wp_bias[192];
#pragma HLS bind_storage variable = Wp_bias type = RAM_1P impl = auto

    read_p_weights:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(Wp_array + i) = *(weight + i);
        }

    read_p_bias:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(Wp_bias + i) = (*(bias + i + 0))[0];
        }

        const float o_scale = in_scale * w_scale / quant_scale;
        *out_scale = quant_scale;

        ap_int<24> temp_sum_p[192];
#pragma HLS array_partition variable = temp_sum_p type = complete
        ap_int<25> temp_sum_stage1p[96];
#pragma HLS array_partition variable = temp_sum_stage1p type = complete
        ap_int<26> temp_sum_stage2p[48];
#pragma HLS array_partition variable = temp_sum_stage2p type = complete
        ap_int<27> temp_sum_stage3p[24];
#pragma HLS array_partition variable = temp_sum_stage3p type = complete
        ap_int<28> temp_sum_stage4p[12];
#pragma HLS array_partition variable = temp_sum_stage4p type = complete
        ap_int<29> temp_sum_stage5p[6];
#pragma HLS array_partition variable = temp_sum_stage5p type = complete
        ap_int<30> temp_sum_stage6p[3];
#pragma HLS array_partition variable = temp_sum_stage6p type = complete
        int32_t reduce_sump;

        hls::vector<int16_t, 192> out_p_vet;

    Mar_row_loop:
        for (uint8_t row = 0; row < LENGTH; row++)
        {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

            const hls::vector<int16_t, 192> in_vec = in.read();

        compute_row:
            for (uint8_t col = 0; col < DIM; col++)
            {
#pragma HLS loop_tripcount min = DIM max = DIM

                for (uint8_t j = 0; j < DIM; j++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_p[j] = in_vec[j] * Wp_array[col][j];
                }

            sum:
                for (uint8_t i = 0; i < 96; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage1p[i] = temp_sum_p[i] + temp_sum_p[i + 96];
                }

                for (uint8_t i = 0; i < 48; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage2p[i] =
                        temp_sum_stage1p[i] + temp_sum_stage1p[i + 48];
                }

                for (uint8_t i = 0; i < 24; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage3p[i] =
                        temp_sum_stage2p[i] + temp_sum_stage2p[i + 24];
                }

                for (uint8_t i = 0; i < 12; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage4p[i] =
                        temp_sum_stage3p[i] + temp_sum_stage3p[i + 12];
                }

                for (uint8_t i = 0; i < 6; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage5p[i] =
                        temp_sum_stage4p[i] + temp_sum_stage4p[i + 6];
                }

                for (uint8_t i = 0; i < 3; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage6p[i] =
                        temp_sum_stage5p[i] + temp_sum_stage5p[i + 3];
                }

                reduce_sump = (temp_sum_stage6p[0] + temp_sum_stage6p[1]) +
                              (temp_sum_stage6p[2] + Wp_bias[col]);

                out_p_vet[col] = round(reduce_sump * o_scale);
            }

            out.write(out_p_vet);

#ifdef DEBUG
            if (file_Matmul_Projection)
            {
                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_Matmul_Projection, "%d\n", out_p_vet[i]);
                }
            }
#endif
        }

#ifdef DEBUG
        if (file_Matmul_Projection)
        {
            fclose(file_Matmul_Projection);
        }
#endif
    }

    void MLP1(hls::stream<hls::vector<int8_t, 192>> &in, const float in_scale,
              const hls::vector<int8_t, 192> *weight0,
              const hls::vector<int8_t, 192> *weight1,
              const hls::vector<int8_t, 192> *weight2,
              const hls::vector<int8_t, 192> *weight3, const float w_scale,
              const hls::vector<int32_t, 1> *bias0,
              const hls::vector<int32_t, 1> *bias1,
              const hls::vector<int32_t, 1> *bias2,
              const hls::vector<int32_t, 1> *bias3, const float quant_scale,
              hls::stream<hls::vector<int8_t, 192>> &out0,
              hls::stream<hls::vector<int8_t, 192>> &out1,
              hls::stream<hls::vector<int8_t, 192>> &out2,
              hls::stream<hls::vector<int8_t, 192>> &out3, float *out_scale)
    {
#pragma HLS interface ap_fifo port = in depth = 197
#pragma HLS interface ap_fifo port = weight0 depth = 197
#pragma HLS interface ap_fifo port = weight1 depth = 197
#pragma HLS interface ap_fifo port = weight2 depth = 197
#pragma HLS interface ap_fifo port = weight3 depth = 197
#pragma HLS interface ap_memory port = bias0 depth = 192
#pragma HLS interface ap_memory port = bias1 depth = 192
#pragma HLS interface ap_memory port = bias2 depth = 192
#pragma HLS interface ap_memory port = bias3 depth = 192
#pragma HLS interface ap_memory port = out0 depth = 197
#pragma HLS interface ap_memory port = out1 depth = 197
#pragma HLS interface ap_memory port = out2 depth = 197
#pragma HLS interface ap_memory port = out3 depth = 197

#ifdef DEBUG
        FILE *file_MLP1;
        file_MLP1 = fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/MLP1.dat", "w");
#endif

        hls::vector<int8_t, 192> W0_array[192];
#pragma HLS bind_storage variable = W0_array type = RAM_1P impl = bram

        hls::vector<int8_t, 192> W1_array[192];
#pragma HLS bind_storage variable = W1_array type = RAM_1P impl = bram

        hls::vector<int8_t, 192> W2_array[192];
#pragma HLS bind_storage variable = W2_array type = RAM_1P impl = bram

        hls::vector<int8_t, 192> W3_array[192];
#pragma HLS bind_storage variable = W3_array type = RAM_1P impl = bram

        int32_t W0_bias[192];
#pragma HLS bind_storage variable = W0_bias type = RAM_1P impl = auto

        int32_t W1_bias[192];
#pragma HLS bind_storage variable = W1_bias type = RAM_1P impl = auto

        int32_t W2_bias[192];
#pragma HLS bind_storage variable = W2_bias type = RAM_1P impl = auto

        int32_t W3_bias[192];
#pragma HLS bind_storage variable = W3_bias type = RAM_1P impl = auto

    read_weights:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W0_array + i) = *(weight0 + i);
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W1_array + i) = *(weight1 + i);
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W2_array + i) = *(weight2 + i);
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W3_array + i) = *(weight3 + i);
        }

    read_bias:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W0_bias + i) = (*(bias0 + i))[0];
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W1_bias + i) = (*(bias1 + i))[0];
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W2_bias + i) = (*(bias2 + i))[0];
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W3_bias + i) = (*(bias3 + i))[0];
        }

        const float o_scale = in_scale * w_scale / quant_scale;
        *out_scale = quant_scale;

        int16_t temp_sum_part0[192];
#pragma HLS array_partition variable = temp_sum_part0 type = complete
        ap_int<17> temp_sum_stage1_part0[96];
#pragma HLS array_partition variable = temp_sum_stage1_part0 type = complete
        ap_int<18> temp_sum_stage2_part0[48];
#pragma HLS array_partition variable = temp_sum_stage2_part0 type = complete
        ap_int<19> temp_sum_stage3_part0[24];
#pragma HLS array_partition variable = temp_sum_stage3_part0 type = complete
        ap_int<20> temp_sum_stage4_part0[12];
#pragma HLS array_partition variable = temp_sum_stage4_part0 type = complete
        ap_int<21> temp_sum_stage5_part0[6];
#pragma HLS array_partition variable = temp_sum_stage5_part0 type = complete
        ap_int<22> temp_sum_stage6_part0[3];
#pragma HLS array_partition variable = temp_sum_stage6_part0 type = complete
        ap_int<24> reduce_sum_part0;
        hls::vector<int8_t, 192> out_0_vet;

        int16_t temp_sum_part1[192];
#pragma HLS array_partition variable = temp_sum_part1 type = complete
        ap_int<17> temp_sum_stage1_part1[96];
#pragma HLS array_partition variable = temp_sum_stage1_part1 type = complete
        ap_int<18> temp_sum_stage2_part1[48];
#pragma HLS array_partition variable = temp_sum_stage2_part1 type = complete
        ap_int<19> temp_sum_stage3_part1[24];
#pragma HLS array_partition variable = temp_sum_stage3_part1 type = complete
        ap_int<20> temp_sum_stage4_part1[12];
#pragma HLS array_partition variable = temp_sum_stage4_part1 type = complete
        ap_int<21> temp_sum_stage5_part1[6];
#pragma HLS array_partition variable = temp_sum_stage5_part1 type = complete
        ap_int<22> temp_sum_stage6_part1[3];
#pragma HLS array_partition variable = temp_sum_stage6_part1 type = complete
        ap_int<24> reduce_sum_part1;
        hls::vector<int8_t, 192> out_1_vet;

        int16_t temp_sum_part2[192];
#pragma HLS array_partition variable = temp_sum_part2 type = complete
        ap_int<17> temp_sum_stage1_part2[96];
#pragma HLS array_partition variable = temp_sum_stage1_part2 type = complete
        ap_int<18> temp_sum_stage2_part2[48];
#pragma HLS array_partition variable = temp_sum_stage2_part2 type = complete
        ap_int<19> temp_sum_stage3_part2[24];
#pragma HLS array_partition variable = temp_sum_stage3_part2 type = complete
        ap_int<20> temp_sum_stage4_part2[12];
#pragma HLS array_partition variable = temp_sum_stage4_part2 type = complete
        ap_int<21> temp_sum_stage5_part2[6];
#pragma HLS array_partition variable = temp_sum_stage5_part2 type = complete
        ap_int<22> temp_sum_stage6_part2[3];
#pragma HLS array_partition variable = temp_sum_stage6_part2 type = complete
        ap_int<24> reduce_sum_part2;
        hls::vector<int8_t, 192> out_2_vet;

        int16_t temp_sum_part3[192];
#pragma HLS array_partition variable = temp_sum_part3 type = complete
        ap_int<17> temp_sum_stage1_part3[96];
#pragma HLS array_partition variable = temp_sum_stage1_part3 type = complete
        ap_int<18> temp_sum_stage2_part3[48];
#pragma HLS array_partition variable = temp_sum_stage2_part3 type = complete
        ap_int<19> temp_sum_stage3_part3[24];
#pragma HLS array_partition variable = temp_sum_stage3_part3 type = complete
        ap_int<20> temp_sum_stage4_part3[12];
#pragma HLS array_partition variable = temp_sum_stage4_part3 type = complete
        ap_int<21> temp_sum_stage5_part3[6];
#pragma HLS array_partition variable = temp_sum_stage5_part3 type = complete
        ap_int<22> temp_sum_stage6_part3[3];
#pragma HLS array_partition variable = temp_sum_stage6_part3 type = complete
        ap_int<24> reduce_sum_part3;
        hls::vector<int8_t, 192> out_3_vet;

    Mar_row_loop:
        for (uint8_t row = 0; row < LENGTH; row++)
        {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

            const hls::vector<int8_t, 192> in_vec = in.read();

        compute_row:
            for (uint8_t col = 0; col < DIM; col++)
            {
#pragma HLS loop_tripcount min = DIM max = DIM

                for (uint8_t j = 0; j < DIM; j++)
                {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                    temp_sum_part0[j] = in_vec[j] * W0_array[col][j];
                    temp_sum_part1[j] = in_vec[j] * W1_array[col][j];
                    temp_sum_part2[j] = in_vec[j] * W2_array[col][j];
                    temp_sum_part3[j] = in_vec[j] * W3_array[col][j];
                }

            sum:
                for (uint8_t i = 0; i < 96; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage1_part0[i] =
                        temp_sum_part0[i] + temp_sum_part0[i + 96];
                    temp_sum_stage1_part1[i] =
                        temp_sum_part1[i] + temp_sum_part1[i + 96];
                    temp_sum_stage1_part2[i] =
                        temp_sum_part2[i] + temp_sum_part2[i + 96];
                    temp_sum_stage1_part3[i] =
                        temp_sum_part3[i] + temp_sum_part3[i + 96];
                }

                for (uint8_t i = 0; i < 48; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage2_part0[i] =
                        temp_sum_stage1_part0[i] + temp_sum_stage1_part0[i + 48];
                    temp_sum_stage2_part1[i] =
                        temp_sum_stage1_part1[i] + temp_sum_stage1_part1[i + 48];
                    temp_sum_stage2_part2[i] =
                        temp_sum_stage1_part2[i] + temp_sum_stage1_part2[i + 48];
                    temp_sum_stage2_part3[i] =
                        temp_sum_stage1_part3[i] + temp_sum_stage1_part3[i + 48];
                }

                for (uint8_t i = 0; i < 24; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage3_part0[i] =
                        temp_sum_stage2_part0[i] + temp_sum_stage2_part0[i + 24];
                    temp_sum_stage3_part1[i] =
                        temp_sum_stage2_part1[i] + temp_sum_stage2_part1[i + 24];
                    temp_sum_stage3_part2[i] =
                        temp_sum_stage2_part2[i] + temp_sum_stage2_part2[i + 24];
                    temp_sum_stage3_part3[i] =
                        temp_sum_stage2_part3[i] + temp_sum_stage2_part3[i + 24];
                }

                for (uint8_t i = 0; i < 12; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage4_part0[i] =
                        temp_sum_stage3_part0[i] + temp_sum_stage3_part0[i + 12];
                    temp_sum_stage4_part1[i] =
                        temp_sum_stage3_part1[i] + temp_sum_stage3_part1[i + 12];
                    temp_sum_stage4_part2[i] =
                        temp_sum_stage3_part2[i] + temp_sum_stage3_part2[i + 12];
                    temp_sum_stage4_part3[i] =
                        temp_sum_stage3_part3[i] + temp_sum_stage3_part3[i + 12];
                }

                for (uint8_t i = 0; i < 6; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage5_part0[i] =
                        temp_sum_stage4_part0[i] + temp_sum_stage4_part0[i + 6];
                    temp_sum_stage5_part1[i] =
                        temp_sum_stage4_part1[i] + temp_sum_stage4_part1[i + 6];
                    temp_sum_stage5_part2[i] =
                        temp_sum_stage4_part2[i] + temp_sum_stage4_part2[i + 6];
                    temp_sum_stage5_part3[i] =
                        temp_sum_stage4_part3[i] + temp_sum_stage4_part3[i + 6];
                }

                for (uint8_t i = 0; i < 3; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage6_part0[i] =
                        temp_sum_stage5_part0[i] + temp_sum_stage5_part0[i + 3];
                    temp_sum_stage6_part1[i] =
                        temp_sum_stage5_part1[i] + temp_sum_stage5_part1[i + 3];
                    temp_sum_stage6_part2[i] =
                        temp_sum_stage5_part2[i] + temp_sum_stage5_part2[i + 3];
                    temp_sum_stage6_part3[i] =
                        temp_sum_stage5_part3[i] + temp_sum_stage5_part3[i + 3];
                }

                reduce_sum_part0 =
                    (temp_sum_stage6_part0[0] + temp_sum_stage6_part0[1]) +
                    (temp_sum_stage6_part0[2] + W0_bias[col]);
                reduce_sum_part1 =
                    (temp_sum_stage6_part1[0] + temp_sum_stage6_part1[1]) +
                    (temp_sum_stage6_part1[2] + W1_bias[col]);
                reduce_sum_part2 =
                    (temp_sum_stage6_part2[0] + temp_sum_stage6_part2[1]) +
                    (temp_sum_stage6_part2[2] + W2_bias[col]);
                reduce_sum_part3 =
                    (temp_sum_stage6_part3[0] + temp_sum_stage6_part3[1]) +
                    (temp_sum_stage6_part3[2] + W3_bias[col]);

                out_0_vet[col] = round(reduce_sum_part0 * o_scale);
                out_1_vet[col] = round(reduce_sum_part1 * o_scale);
                out_2_vet[col] = round(reduce_sum_part2 * o_scale);
                out_3_vet[col] = round(reduce_sum_part3 * o_scale);
            }

            out0.write(out_0_vet);
            out1.write(out_1_vet);
            out2.write(out_2_vet);
            out3.write(out_3_vet);

#ifdef DEBUG
            if (file_MLP1)
            {
                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_MLP1, "%d\n", out_0_vet[i]);
                }

                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_MLP1, "%d\n", out_1_vet[i]);
                }

                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_MLP1, "%d\n", out_2_vet[i]);
                }

                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_MLP1, "%d\n", out_3_vet[i]);
                }
            }
#endif
        }

#ifdef DEBUG
        if (file_MLP1)
        {
            fclose(file_MLP1);
        }
#endif
    }

    void MLP2(hls::stream<hls::vector<int16_t, 192>> &in, const scale_t in_scale,
              hls::vector<int8_t, 192> *weight0, hls::vector<int8_t, 192> *weight1,
              hls::vector<int8_t, 192> *weight2, hls::vector<int8_t, 192> *weight3,
              const scale_t w_scale, hls::vector<int32_t, 96> *&bias0,
              hls::vector<int32_t, 96> *&bias1, hls::vector<int32_t, 96> *&bias2,
              hls::vector<int32_t, 96> *&bias3, const scale_t quant_scale,
              hls::stream<hls::vector<int8_t, 192>> &out, scale_t *out_scale)
    {
#pragma HLS interface ap_fifo port = in depth = 197
#pragma HLS interface ap_fifo port = weight0 depth = 197
#pragma HLS interface ap_fifo port = weight1 depth = 197
#pragma HLS interface ap_fifo port = weight2 depth = 197
#pragma HLS interface ap_fifo port = weight3 depth = 197
#pragma HLS interface ap_memory port = bias0 depth = 384
#pragma HLS interface ap_memory port = bias1 depth = 384
#pragma HLS interface ap_memory port = bias2 depth = 384
#pragma HLS interface ap_memory port = bias3 depth = 384
#pragma HLS interface ap_memory port = out depth = 197

#ifdef DEBUG
        FILE *file_MLP2;
        file_MLP2 = fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/MLP2.dat", "w");
#endif

        hls::vector<int8_t, 192> W0_array[192];
#pragma HLS bind_storage variable = W0_array type = RAM_1P impl = bram

        hls::vector<int8_t, 192> W1_array[192];
#pragma HLS bind_storage variable = W1_array type = RAM_1P impl = bram

        hls::vector<int8_t, 192> W2_array[192];
#pragma HLS bind_storage variable = W2_array type = RAM_1P impl = bram

        hls::vector<int8_t, 192> W3_array[192];
#pragma HLS bind_storage variable = W3_array type = RAM_1P impl = bram

        int32_t W0_bias[192];
#pragma HLS bind_storage variable = W0_bias type = RAM_1P impl = auto

        int32_t W1_bias[192];
#pragma HLS bind_storage variable = W1_bias type = RAM_1P impl = auto

        int32_t W2_bias[192];
#pragma HLS bind_storage variable = W2_bias type = RAM_1P impl = auto

        int32_t W3_bias[192];
#pragma HLS bind_storage variable = W3_bias type = RAM_1P impl = auto

    read_weights:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W0_array + i) = *(weight0 + i);
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W1_array + i) = *(weight1 + i);
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W2_array + i) = *(weight2 + i);
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W3_array + i) = *(weight3 + i);
        }

    read_bias:
        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W0_bias + i) = (*(bias0 + i))[0];
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W1_bias + i) = (*(bias1 + i))[0];
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W2_bias + i) = (*(bias2 + i))[0];
        }

        for (uint8_t i = 0; i < 192; i++)
        {
#pragma HLS loop_tripcount min = 192 max = 192
            *(W3_bias + i) = (*(bias3 + i))[0];
        }

        const float o_scale = in_scale * w_scale / quant_scale;
        *out_scale = quant_scale;

        ap_int<24> temp_sum_part0[192];
#pragma HLS array_partition variable = temp_sum_part0 type = complete
        ap_int<25> temp_sum_stage1_part0[96];
#pragma HLS array_partition variable = temp_sum_stage1_part0 type = complete
        ap_int<26> temp_sum_stage2_part0[48];
#pragma HLS array_partition variable = temp_sum_stage2_part0 type = complete
        ap_int<27> temp_sum_stage3_part0[24];
#pragma HLS array_partition variable = temp_sum_stage3_part0 type = complete
        ap_int<28> temp_sum_stage4_part0[12];
#pragma HLS array_partition variable = temp_sum_stage4_part0 type = complete
        ap_int<29> temp_sum_stage5_part0[6];
#pragma HLS array_partition variable = temp_sum_stage5_part0 type = complete
        ap_int<30> temp_sum_stage6_part0[3];
#pragma HLS array_partition variable = temp_sum_stage6_part0 type = complete
        ap_int<31> reduce_sum_part0;

        ap_int<24> temp_sum_part1[192];
#pragma HLS array_partition variable = temp_sum_part1 type = complete
        ap_int<25> temp_sum_stage1_part1[96];
#pragma HLS array_partition variable = temp_sum_stage1_part1 type = complete
        ap_int<26> temp_sum_stage2_part1[48];
#pragma HLS array_partition variable = temp_sum_stage2_part1 type = complete
        ap_int<27> temp_sum_stage3_part1[24];
#pragma HLS array_partition variable = temp_sum_stage3_part1 type = complete
        ap_int<28> temp_sum_stage4_part1[12];
#pragma HLS array_partition variable = temp_sum_stage4_part1 type = complete
        ap_int<29> temp_sum_stage5_part1[6];
#pragma HLS array_partition variable = temp_sum_stage5_part1 type = complete
        ap_int<30> temp_sum_stage6_part1[3];
#pragma HLS array_partition variable = temp_sum_stage6_part1 type = complete
        ap_int<31> reduce_sum_part1;

        ap_int<24> temp_sum_part2[192];
#pragma HLS array_partition variable = temp_sum_part2 type = complete
        ap_int<25> temp_sum_stage1_part2[96];
#pragma HLS array_partition variable = temp_sum_stage1_part2 type = complete
        ap_int<26> temp_sum_stage2_part2[48];
#pragma HLS array_partition variable = temp_sum_stage2_part2 type = complete
        ap_int<27> temp_sum_stage3_part2[24];
#pragma HLS array_partition variable = temp_sum_stage3_part2 type = complete
        ap_int<28> temp_sum_stage4_part2[12];
#pragma HLS array_partition variable = temp_sum_stage4_part2 type = complete
        ap_int<29> temp_sum_stage5_part2[6];
#pragma HLS array_partition variable = temp_sum_stage5_part2 type = complete
        ap_int<30> temp_sum_stage6_part2[3];
#pragma HLS array_partition variable = temp_sum_stage6_part2 type = complete
        ap_int<31> reduce_sum_part2;

        ap_int<24> temp_sum_part3[192];
#pragma HLS array_partition variable = temp_sum_part3 type = complete
        ap_int<25> temp_sum_stage1_part3[96];
#pragma HLS array_partition variable = temp_sum_stage1_part3 type = complete
        ap_int<26> temp_sum_stage2_part3[48];
#pragma HLS array_partition variable = temp_sum_stage2_part3 type = complete
        ap_int<27> temp_sum_stage3_part3[24];
#pragma HLS array_partition variable = temp_sum_stage3_part3 type = complete
        ap_int<28> temp_sum_stage4_part3[12];
#pragma HLS array_partition variable = temp_sum_stage4_part3 type = complete
        ap_int<29> temp_sum_stage5_part3[6];
#pragma HLS array_partition variable = temp_sum_stage5_part3 type = complete
        ap_int<30> temp_sum_stage6_part3[3];
#pragma HLS array_partition variable = temp_sum_stage6_part3 type = complete
        ap_int<31> reduce_sum_part3;

        hls::vector<int8_t, 192> out_vet;

    Mar_row_loop:
        for (uint8_t row = 0; row < LENGTH; row++)
        {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

            const hls::vector<int16_t, 192> in_vec = in.read();

        compute_row:
            for (uint8_t col = 0; col < DIM; col++)
            {
#pragma HLS loop_tripcount min = DIM max = DIM

                for (uint8_t j = 0; j < DIM; j++)
                {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                    temp_sum_part0[j] = in_vec[j] * W0_array[col][j];
                    temp_sum_part1[j] = in_vec[j] * W1_array[col][j];
                    temp_sum_part2[j] = in_vec[j] * W2_array[col][j];
                    temp_sum_part3[j] = in_vec[j] * W3_array[col][j];
                }

                for (uint8_t i = 0; i < 96; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage1_part0[i] =
                        temp_sum_part0[i] + temp_sum_part0[i + 96];
                    temp_sum_stage1_part1[i] =
                        temp_sum_part1[i] + temp_sum_part1[i + 96];
                    temp_sum_stage1_part2[i] =
                        temp_sum_part2[i] + temp_sum_part2[i + 96];
                    temp_sum_stage1_part3[i] =
                        temp_sum_part3[i] + temp_sum_part3[i + 96];
                }

                for (uint8_t i = 0; i < 48; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage2_part0[i] =
                        temp_sum_stage1_part0[i] + temp_sum_stage1_part0[i + 48];
                    temp_sum_stage2_part1[i] =
                        temp_sum_stage1_part1[i] + temp_sum_stage1_part1[i + 48];
                    temp_sum_stage2_part2[i] =
                        temp_sum_stage1_part2[i] + temp_sum_stage1_part2[i + 48];
                    temp_sum_stage2_part3[i] =
                        temp_sum_stage1_part3[i] + temp_sum_stage1_part3[i + 96];
                }

                for (uint8_t i = 0; i < 24; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage3_part0[i] =
                        temp_sum_stage2_part0[i] + temp_sum_stage2_part0[i + 24];
                    temp_sum_stage3_part1[i] =
                        temp_sum_stage2_part1[i] + temp_sum_stage2_part1[i + 24];
                    temp_sum_stage3_part2[i] =
                        temp_sum_stage2_part2[i] + temp_sum_stage2_part2[i + 24];
                    temp_sum_stage3_part3[i] =
                        temp_sum_stage2_part3[i] + temp_sum_stage2_part3[i + 24];
                }

                for (uint8_t i = 0; i < 12; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage4_part0[i] =
                        temp_sum_stage3_part0[i] + temp_sum_stage3_part0[i + 12];
                    temp_sum_stage4_part1[i] =
                        temp_sum_stage3_part1[i] + temp_sum_stage3_part1[i + 12];
                    temp_sum_stage4_part2[i] =
                        temp_sum_stage3_part2[i] + temp_sum_stage3_part2[i + 12];
                    temp_sum_stage4_part3[i] =
                        temp_sum_stage3_part3[i] + temp_sum_stage3_part3[i + 12];
                }

                for (uint8_t i = 0; i < 6; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage5_part0[i] =
                        temp_sum_stage4_part0[i] + temp_sum_stage4_part0[i + 6];
                    temp_sum_stage5_part1[i] =
                        temp_sum_stage4_part1[i] + temp_sum_stage4_part1[i + 6];
                    temp_sum_stage5_part2[i] =
                        temp_sum_stage4_part2[i] + temp_sum_stage4_part2[i + 6];
                    temp_sum_stage5_part3[i] =
                        temp_sum_stage4_part3[i] + temp_sum_stage4_part3[i + 12];
                }

                for (uint8_t i = 0; i < 3; i++)
                {
#pragma HLS unroll skip_exit_check
                    temp_sum_stage6_part0[i] =
                        temp_sum_stage5_part0[i] + temp_sum_stage5_part0[i + 3];
                    temp_sum_stage6_part1[i] =
                        temp_sum_stage5_part1[i] + temp_sum_stage5_part1[i + 3];
                    temp_sum_stage6_part2[i] =
                        temp_sum_stage5_part2[i] + temp_sum_stage5_part2[i + 3];
                    temp_sum_stage6_part3[i] =
                        temp_sum_stage5_part3[i] + temp_sum_stage5_part3[i + 3];
                }

                ap_int<33> sum_total = (reduce_sum_part0 + reduce_sum_part1) +
                                       (reduce_sum_part2 + reduce_sum_part3);
                out_vet[col] = round(sum_total * o_scale);
            }

            out.write(out_vet);

#ifdef DEBUG
            if (file_MLP2)
            {
                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_MLP2, "%d\n", out_vet[i]);
                }
            }
#endif
        }

#ifdef DEBUG
        if (file_MLP2)
        {
            fclose(file_MLP2);
        }
#endif
    }
}

void Matmul_Token_QKV_int(const int8_t in1[LENGTH][DIM], const scale_t in_scale,
                          const int8_t weight[DIM][DIM], const scale_t w_scale,
                          const qkv_bias_t bias[DIM], const scale_t quant_scale,
                          int8_t out[LENGTH][DIM], scale_t *out_scale)
{
#pragma HLS array_partition variable = in1 type = block dim = 2 factor = t_dim
#pragma HLS array_partition variable = weight type = block dim = 1 factor = \
    t_dim
#pragma HLS array_partition variable = out type = block dim = 1 factor = t_len
    // #pragma HLS DATAFLOW

    // Local buffers to hold input data,
    // A: vector, W: matrix
    int8_t A[DIM];
    int8_t W[DIM][DIM];
    int16_t temp_sum[DIM];

    qkv_bias_t B[DIM];
    ap_int<24> O;

    data_t quant_values;

    // partitioning Array W
#pragma HLS array_partition variable = A type = complete
#pragma HLS array_partition variable = W type = complete
#pragma HLS array_partition variable = B type = complete
#pragma HLS array_partition variable = temp_sum type = complete

    // Read data from global memory and write into local buffer for in1
read_W:
    for (uint8_t i = 0; i < DIM; i++)
    {
#pragma HLS loop_tripcount min = t_dim max = t_dim
        for (uint8_t j = 0; j < DIM; j++)
        {
#pragma HLS unroll skip_exit_check
            W[j][i] = weight[i][j];
        }
    }

    const scale_t o_scale = in_scale * w_scale / quant_scale;
    *out_scale = quant_scale;

#ifdef DEBUG
    Log("scale1: %f", in_scale.to_float());
    Log("scale2: %f", w_scale.to_float());
    Log("out_scale: %f", o_scale.to_float());
    Log("quant_scale: %f", quant_scale.to_float());
#endif

read_B:
    for (uint8_t i = 0; i < DIM; i++)
    {
#pragma HLS loop_tripcount min = t_dim max = t_dim
#pragma HLS unroll skip_exit_check
        B[i] = bias[i];
    }

    // partitioning reduce sum reg
    ap_int<17> temp_sum_stage1[96];
#pragma HLS array_partition variable = temp_sum_stage1 type = complete
    ap_int<18> temp_sum_stage2[48];
#pragma HLS array_partition variable = temp_sum_stage2 type = complete
    ap_int<19> temp_sum_stage3[24];
#pragma HLS array_partition variable = temp_sum_stage3 type = complete
    ap_int<20> temp_sum_stage4[12];
#pragma HLS array_partition variable = temp_sum_stage4 type = complete
    ap_int<21> temp_sum_stage5[6];
#pragma HLS array_partition variable = temp_sum_stage5 type = complete
    ap_int<22> temp_sum_stage6[3];
#pragma HLS array_partition variable = temp_sum_stage6 type = complete

    // Calculate matrix multiplication using local data buffer based on input
    // size, and write results into local buffer for out
Len_Loop:
    for (uint8_t row = 0; row < LENGTH; row++)
    {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

    ReadA_Loop:
        for (uint8_t j = 0; j < DIM; j++)
        {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
            A[j] = in1[row][j];
        }

    Mul_DIM_Times:
        for (uint8_t col = 0; col < DIM; col++)
        {
#pragma HLS loop_tripcount min = DIM max = DIM

        Mul:
            for (uint8_t j = 0; j < DIM; j++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum[j] = A[j] * W[j][col];
            }

        Sum:
            for (uint8_t i = 0; i < 96; i++)
            {
#pragma HLS unroll skip_exit_check
                temp_sum_stage1[i] = temp_sum[i] + temp_sum[i + 96];
            }

            for (uint8_t i = 0; i < 48; i++)
            {
#pragma HLS unroll skip_exit_check
                temp_sum_stage2[i] =
                    temp_sum_stage1[i] + temp_sum_stage1[i + 48];
            }

            for (uint8_t i = 0; i < 24; i++)
            {
#pragma HLS unroll skip_exit_check
                temp_sum_stage3[i] =
                    temp_sum_stage2[i] + temp_sum_stage2[i + 24];
            }

            for (uint8_t i = 0; i < 12; i++)
            {
#pragma HLS unroll skip_exit_check
                temp_sum_stage4[i] =
                    temp_sum_stage3[i] + temp_sum_stage3[i + 12];
            }

            for (uint8_t i = 0; i < 6; i++)
            {
#pragma HLS unroll skip_exit_check
                temp_sum_stage5[i] =
                    temp_sum_stage4[i] + temp_sum_stage4[i + 6];
            }

            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check
                temp_sum_stage6[i] =
                    temp_sum_stage5[i] + temp_sum_stage5[i + 3];
            }

            O = ((ap_int<24>)temp_sum_stage6[0] +
                 (ap_int<24>)temp_sum_stage6[1]) +
                ((ap_int<24>)temp_sum_stage6[2] + (ap_int<24>)B[col]);

            // Log("O: %d", O.to_int());
            quant_values = O * o_scale;
            // Log("quant_values: %f", quant_values.to_float());
        // Write results from local buffer to global memory for out
        writeC:
            out[row][col] =
                (round_fixed<16, 8>((ap_fixed<16, 8>)(quant_values))).to_char();
        }
    }
}

// SYSN PASS
void Matmul_Q_KT_int(const int8_t in1[LENGTH][DIM_H], const scale_t in1_scale,
                     const int8_t in2[DIM_H][LENGTH], const scale_t in2_scale,
                     const scale_t quant_scale, int8_t out[LENGTH][LENGTH],
                     scale_t *out_scale)
{
#pragma HLS array_partition variable = in1 type = block dim = 2 factor = DIM_H
#pragma HLS array_partition variable = in2 type = block dim = 1 factor = DIM_H
#pragma HLS array_partition variable = out type = block dim = 2 factor = LENGTH
    // #pragma HLS DATAFLOW
    // in1 -> 64 [191, 0] Reg

    // Local buffers to hold input data,
    // A: vector, B: vector
    int8_t A[DIM_H];
    int8_t W[DIM_H][LENGTH];
    int16_t temp_sum[DIM_H];

    // partitioning Array W and O
#pragma HLS array_partition variable = A type = complete
#pragma HLS array_partition variable = W type = block dim = 1 factor = c_dim
#pragma HLS array_partition variable = temp_sum type = complete

    // partitioning reduce sum reg
    ap_int<17> temp_sum_stage1[16];
#pragma HLS array_partition variable = temp_sum_stage1 type = complete
    ap_int<18> temp_sum_stage2[8];
#pragma HLS array_partition variable = temp_sum_stage2 type = complete
    ap_int<19> temp_sum_stage3[4];
#pragma HLS array_partition variable = temp_sum_stage3 type = complete
    ap_int<20> temp_sum_stage4[2];
#pragma HLS array_partition variable = temp_sum_stage4 type = complete

    ap_int<21> O;
    data_t quant_values;

    const static scale_t dim_scale = 0.176777;
    const scale_t scale = in1_scale * in2_scale * dim_scale / quant_scale;

#ifdef DEBUG
    Log("scale1: %f", in1_scale.to_float());
    Log("scale2: %f", in2_scale.to_float());
    Log("out_scale: %f", scale.to_float());
    Log("quant_scale: %f", quant_scale.to_float());
#endif

    *out_scale = quant_values;

// Read data from global memory and write into local buffer for in2
read_W:
    for (uint8_t i = 0; i < LENGTH; i++)
    {
#pragma HLS loop_tripcount min = t_len max = t_len
        for (uint8_t j = 0; j < DIM_H; j++)
        {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
            W[j][i] = in2[j][i];
        }
    }

// Calculate matrix multiplication using local data buffer based on input
// size, and write results into local buffer for out
Len_Loop:
    for (int row = 0; row < LENGTH; row++)
    {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

    ReadA_Loop:
        for (uint8_t j = 0; j < DIM_H; j++)
        {
#pragma HLS loop_tripcount min = 1 max = 1
#pragma HLS unroll skip_exit_check
            A[j] = in1[row][j];
        }

    Mul_DIM_H_Times:
        for (int col = 0; col < LENGTH; col++)
        {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

        Mul:
            for (int j = 0; j < DIM_H; j++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum[j] = A[j] * W[j][col];
            }

        Sum:
            for (uint8_t i = 0; i < 16; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage1[i] = temp_sum[i] + temp_sum[i + 16];
            }

            for (uint8_t i = 0; i < 8; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage2[i] =
                    temp_sum_stage1[i] + temp_sum_stage1[i + 8];
            }

            for (uint8_t i = 0; i < 4; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage3[i] =
                    temp_sum_stage2[i] + temp_sum_stage2[i + 4];
            }

            for (uint8_t i = 0; i < 2; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage4[i] =
                    temp_sum_stage3[i] + temp_sum_stage3[i + 2];
            }

            O = temp_sum_stage4[1] + temp_sum_stage4[0];

            quant_values = O * scale;

            // Write results from local buffer to global memory for out
        writeC:
            out[row][col] =
                (round_fixed<16, 8>((ap_fixed<16, 8>)(quant_values))).to_char();
        }
    }
}

void Matmul_V_int(const int16_t in1[LENGTH][LENGTH], const scale_t in1_scale,
                  const int8_t in2[LENGTH][DIM_H], const scale_t in2_scale,
                  const scale_t quant_scale, int16_t out[LENGTH][DIM_H],
                  scale_t *out_scale)
{
#pragma HLS array_partition variable = in1 type = block dim = 2 factor = t_len
#pragma HLS array_partition variable = in2 type = block dim = 1 factor = t_len
#pragma HLS array_partition variable = out type = block dim = 2 factor = c_dim
    // #pragma HLS DATAFLOW

    // Local buffers to hold input data,
    // A: vector, W: matrix
    int16_t A[LENGTH];
    int8_t W[LENGTH][DIM_H];
    ap_int<24> temp_sum[LENGTH];

    int32_t O;
    ap_fixed<24, 16, AP_RND, AP_SAT> quant_values;

    // partitioning Array W and O
#pragma HLS array_partition variable = A type = complete
#pragma HLS array_partition variable = W type = block dim = 1 factor = t_len
#pragma HLS array_partition variable = temp_sum type = complete

    // partitioning Array reduce_sum
    ap_int<25> temp_sum_stage1[99]; // 196 / 2 + 1 = 99
#pragma HLS array_partition variable = temp_sum_stage1 type = complete
    ap_int<26> temp_sum_stage2[50]; // 98 / 2 + 1 = 50
#pragma HLS array_partition variable = temp_sum_stage2 type = complete
    ap_int<27> temp_sum_stage3[25]; // 50 / 2 = 25
#pragma HLS array_partition variable = temp_sum_stage3 type = complete
    ap_int<28> temp_sum_stage4[13]; // 24 / 2 + 1 = 13
#pragma HLS array_partition variable = temp_sum_stage4 type = complete
    ap_int<29> temp_sum_stage5[7]; // 12 / 2 + 1 = 7
#pragma HLS array_partition variable = temp_sum_stage5 type = complete
    ap_int<30> temp_sum_stage6[4]; // 6 / 2 + 1 = 4
#pragma HLS array_partition variable = temp_sum_stage6 type = complete
    ap_int<31> temp_sum_stage7[2]; // 4 / 2 = 2
#pragma HLS array_partition variable = temp_sum_stage7 type = complete

    const scale_t scale = in1_scale * in2_scale / quant_scale;
    *out_scale = quant_scale;

// Read data from global memory and write into local buffer for in2
read_W:
    for (uint8_t i = 0; i < LENGTH; i++)
    {
#pragma HLS loop_tripcount min = t_len max = t_len
        for (uint8_t j = 0; j < DIM_H; j++)
        {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
            W[i][j] = in2[i][j];
        }
    }

// Calculate matrix multiplication using local data buffer based on input
// size, and write results into local buffer for out
Len_Loop:
    for (int row = 0; row < LENGTH; row++)
    {
#pragma HLS loop_tripcount min = t_len max = t_len
    ReadA_Loop:
        for (uint8_t j = 0; j < LENGTH; j++)
        {
#pragma HLS unroll skip_exit_check
            A[j] = in1[row][j];
        }

    Mul_DIM_H_Times:
        for (int col = 0; col < DIM_H; col++)
        {
#pragma HLS loop_tripcount min = c_dim max = c_dim

        Mul:
            for (int j = 0; j < LENGTH; j++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum[j] = A[j] * W[j][col];
            }

        Sum:
            for (uint8_t i = 0; i < 98; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage1[i] = temp_sum[i] + temp_sum[i + 98];
            }
            temp_sum_stage1[98] = temp_sum[196];

            for (uint8_t i = 0; i < 49; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage2[i] =
                    temp_sum_stage1[i] + temp_sum_stage1[i + 49];
            }
            temp_sum_stage2[49] = temp_sum_stage1[98];

            for (uint8_t i = 0; i < 25; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage3[i] =
                    temp_sum_stage2[i] + temp_sum_stage2[i + 25];
            }

            for (uint8_t i = 0; i < 12; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage4[i] =
                    temp_sum_stage3[i] + temp_sum_stage3[i + 12];
            }
            temp_sum_stage4[12] = temp_sum_stage3[24];

            for (uint8_t i = 0; i < 6; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage5[i] =
                    temp_sum_stage4[i] + temp_sum_stage4[i + 6];
            }
            temp_sum_stage5[6] = temp_sum_stage4[12];

            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage6[i] =
                    temp_sum_stage5[i] + temp_sum_stage5[i + 3];
            }
            temp_sum_stage6[3] = temp_sum_stage5[6];

            for (uint8_t i = 0; i < 2; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage7[i] =
                    temp_sum_stage6[i] + temp_sum_stage6[i + 2];
            }

            O = temp_sum_stage7[1] + temp_sum_stage7[0];
            quant_values = O * scale;

        // Write results from local buffer to global memory for out
        writeC:
            out[row][col] =
                (round_fixed<24, 16>((ap_fixed<24, 16>)(quant_values)))
                    .to_int();
        }
    }
}

// in1: 197, 197. in2: 197, 197
// out: 197, 197
// SYNT PASS
void M_Add(const int8_t in1[LENGTH][LENGTH], const int8_t in2[LENGTH][LENGTH],
           int8_t out[LENGTH][LENGTH], scale_t *out_scale)
{
#pragma HLS array_partition variable = in1 type = block dim = 2 factor = t_len
#pragma HLS array_partition variable = in2 type = block dim = 2 factor = t_len
#pragma HLS array_partition variable = out type = block dim = 2 factor = t_len
    // #pragma HLS DATAFLOW

    ap_int<9> temp1[LENGTH];
    ap_fixed<16, 9, AP_RND, AP_SAT> fix_round_temp[LENGTH];
    ap_int<9> temp2[LENGTH];
    ap_int<9> res[LENGTH];
    int8_t clip[LENGTH];

    const data_t scale1 = 1.7382;
    *out_scale = 0.06704280525445938;

#pragma HLS array_partition variable = temp1 type = complete
#pragma HLS array_partition variable = temp2 type = complete
#pragma HLS array_partition variable = res type = complete

    for (uint8_t i = 0; i < LENGTH; i++)
    {
#pragma HLS loop_tripcount min = t_len max = t_len

    Readin1:
        for (uint8_t j = 0; j < LENGTH; j++)
        {
#pragma HLS loop_tripcount min = 1 max = 1
#pragma HLS unroll skip_exit_check
            fix_round_temp[j] = ((data_t)in1[i][j] * scale1);
            temp1[j] =
                (round_fixed((ap_fixed<16, 9>)fix_round_temp[j])).to_ap_int();
        }

    Readin2:
        for (uint8_t j = 0; j < LENGTH; j++)
        {
#pragma HLS loop_tripcount min = 1 max = 1
#pragma HLS unroll skip_exit_check
            temp2[j] = in2[i][j];
        }

        for (uint8_t j = 0; j < LENGTH; j++)
        {
#pragma HLS loop_tripcount min = 1 max = 1
#pragma HLS unroll skip_exit_check
            res[j] = temp1[j] + temp2[j];
        }

        for (uint8_t j = 0; j < LENGTH; j++)
        {
#pragma HLS loop_tripcount min = 1 max = 1
#pragma HLS unroll skip_exit_check
            if (res[j] <= 127 && res[j] >= -128)
            {
                clip[j] = res[j].to_char();
            }
            else if (res[j] >= 128)
            {
                clip[j] = 127;
            }
            else
            {
                clip[j] = -128;
            }
        }

        for (uint8_t j = 0; j < LENGTH; j++)
        {
#pragma HLS loop_tripcount min = 1 max = 1
#pragma HLS unroll skip_exit_check
            out[i][j] = clip[j];
        }
    }
}

void Matmul_Projection_int(const int16_t in1[LENGTH][DIM],
                           const scale_t in_scale,
                           const int8_t weight[DIM][DIM], const scale_t w_scale,
                           const qkv_bias_t bias[DIM],
                           const scale_t quant_scale, int16_t out[LENGTH][DIM],
                           scale_t *out_scale)
{
#pragma HLS array_partition variable = in1 type = block dim = 2 factor = t_dim
#pragma HLS array_partition variable = weight type = block dim = 1 factor = \
    t_dim
#pragma HLS array_partition variable = out type = block dim = 1 factor = t_len
    // #pragma HLS DATAFLOW

    // Local buffers to hold input data,
    // A: vector, W: matrix
    int16_t A[DIM];
    int8_t W[DIM][DIM];
    ap_int<24> temp_sum[DIM];

    qkv_bias_t B[DIM];
    int32_t O;

    ap_fixed<24, 16, AP_RND, AP_SAT> quant_values;

    // partitioning Array W
#pragma HLS array_partition variable = A type = complete
#pragma HLS array_partition variable = W type = complete
#pragma HLS array_partition variable = B type = complete
#pragma HLS array_partition variable = temp_sum type = complete

    // Read data from global memory and write into local buffer for in1
read_W:
    for (uint8_t i = 0; i < DIM; i++)
    {
#pragma HLS loop_tripcount min = t_dim max = t_dim
        for (uint8_t j = 0; j < DIM; j++)
        {
#pragma HLS unroll skip_exit_check
            W[j][i] = weight[i][j];
        }
    }

    const scale_t o_scale = in_scale * w_scale / quant_scale;
    *out_scale = quant_scale;

#ifdef DEBUG
    Log("scale1: %f", in_scale.to_float());
    Log("scale2: %f", w_scale.to_float());
    Log("out_scale: %f", o_scale.to_float());
    Log("quant_scale: %f", quant_scale.to_float());
#endif

read_B:
    for (uint8_t i = 0; i < DIM; i++)
    {
#pragma HLS loop_tripcount min = t_dim max = t_dim
#pragma HLS unroll skip_exit_check
        B[i] = bias[i];
    }

    // partitioning reduce sum reg
    ap_int<25> temp_sum_stage1[96];
#pragma HLS array_partition variable = temp_sum_stage1 type = complete
    ap_int<26> temp_sum_stage2[48];
#pragma HLS array_partition variable = temp_sum_stage2 type = complete
    ap_int<27> temp_sum_stage3[24];
#pragma HLS array_partition variable = temp_sum_stage3 type = complete
    ap_int<28> temp_sum_stage4[12];
#pragma HLS array_partition variable = temp_sum_stage4 type = complete
    ap_int<29> temp_sum_stage5[6];
#pragma HLS array_partition variable = temp_sum_stage5 type = complete
    ap_int<30> temp_sum_stage6[3];
#pragma HLS array_partition variable = temp_sum_stage6 type = complete

    // Calculate matrix multiplication using local data buffer based on input
    // size, and write results into local buffer for out
Len_Loop:
    for (uint8_t row = 0; row < LENGTH; row++)
    {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

    ReadA_Loop:
        for (uint8_t j = 0; j < DIM; j++)
        {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
            A[j] = in1[row][j];
        }

    Mul_DIM_Times:
        for (uint8_t col = 0; col < DIM; col++)
        {
#pragma HLS loop_tripcount min = DIM max = DIM

        Mul:
            for (uint8_t j = 0; j < DIM; j++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum[j] = A[j] * W[j][col];
            }

        Sum:
            for (uint8_t i = 0; i < 96; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage1[i] = temp_sum[i] + temp_sum[i + 96];
            }

            for (uint8_t i = 0; i < 48; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage2[i] =
                    temp_sum_stage1[i] + temp_sum_stage1[i + 48];
            }

            for (uint8_t i = 0; i < 24; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage3[i] =
                    temp_sum_stage2[i] + temp_sum_stage2[i + 24];
            }

            for (uint8_t i = 0; i < 12; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage4[i] =
                    temp_sum_stage3[i] + temp_sum_stage3[i + 12];
            }

            for (uint8_t i = 0; i < 6; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage5[i] =
                    temp_sum_stage4[i] + temp_sum_stage4[i + 6];
            }

            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage6[i] =
                    temp_sum_stage5[i] + temp_sum_stage5[i + 3];
            }

            O = ((int32_t)temp_sum_stage6[0] + (int32_t)temp_sum_stage6[1]) +
                ((int32_t)temp_sum_stage6[2] + (int32_t)B[col]);

            // Log("O: %d", O.to_int());
            quant_values = O * o_scale;
            // Log("quant_values: %f", quant_values.to_float());
        // Write results from local buffer to global memory for out
        writeC:
            out[row][col] =
                (round_fixed<24, 16>((ap_fixed<24, 16>)(quant_values)))
                    .to_int();
        }
    }
}

void MLP1(const int8_t in1[LENGTH][DIM], const scale_t in_scale,
          const int8_t weight[MLP_LEN][DIM], const scale_t w_scale,
          const qkv_bias_t bias[MLP_LEN], const scale_t quant_scale,
          int8_t out[LENGTH][MLP_LEN], scale_t *out_scale)
{
#pragma HLS array_partition variable = in1 type = block dim = 2 factor = t_dim
#pragma HLS array_partition variable = weight type = block dim = 1 factor = \
    t_dim
#pragma HLS array_partition variable = out type = block dim = 1 factor = t_len
    // #pragma HLS DATAFLOW

    // Local buffers to hold input data,
    // A: vector, W: matrix
    int8_t A[DIM];
    int8_t W[DIM][MLP_LEN];
    int16_t temp_sum[DIM];

    qkv_bias_t B[MLP_LEN];
    int32_t O;

    ap_fixed<24, 8, AP_RND, AP_SAT> quant_values;

    // partitioning Array W
#pragma HLS array_partition variable = A type = complete
#pragma HLS array_partition variable = W type = complete
#pragma HLS array_partition variable = B type = complete
#pragma HLS array_partition variable = temp_sum type = complete

    // Read data from global memory and write into local buffer for in1
read_W:
    for (uint16_t i = 0; i < MLP_LEN; i++)
    {
#pragma HLS loop_tripcount min = MLP_LEN max = MLP_LEN
        for (uint8_t j = 0; j < DIM; j++)
        {
#pragma HLS unroll skip_exit_check
            W[j][i] = weight[i][j];
        }
    }

    const scale_t o_scale = in_scale * w_scale / quant_scale;
    *out_scale = quant_scale;

#ifdef DEBUG
    Log("scale1: %f", in_scale.to_float());
    Log("scale2: %f", w_scale.to_float());
    Log("out_scale: %f", o_scale.to_float());
    Log("quant_scale: %f", quant_scale.to_float());
#endif

read_B:
    for (uint16_t i = 0; i < MLP_LEN; i++)
    {
#pragma HLS loop_tripcount min = t_dim max = t_dim
#pragma HLS unroll skip_exit_check
        B[i] = bias[i];
    }

    // partitioning reduce sum reg
    ap_int<17> temp_sum_stage1[96];
#pragma HLS array_partition variable = temp_sum_stage1 type = complete
    ap_int<18> temp_sum_stage2[48];
#pragma HLS array_partition variable = temp_sum_stage2 type = complete
    ap_int<19> temp_sum_stage3[24];
#pragma HLS array_partition variable = temp_sum_stage3 type = complete
    ap_int<20> temp_sum_stage4[12];
#pragma HLS array_partition variable = temp_sum_stage4 type = complete
    ap_int<21> temp_sum_stage5[6];
#pragma HLS array_partition variable = temp_sum_stage5 type = complete
    ap_int<22> temp_sum_stage6[3];
#pragma HLS array_partition variable = temp_sum_stage6 type = complete

    // Calculate matrix multiplication using local data buffer based on input
    // size, and write results into local buffer for out
Len_Loop:
    for (uint8_t row = 0; row < LENGTH; row++)
    {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

    ReadA_Loop:
        for (uint8_t j = 0; j < DIM; j++)
        {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
            A[j] = in1[row][j];
        }

    Mul_DIM_Times:
        for (uint16_t col = 0; col < MLP_LEN; col++)
        {
#pragma HLS loop_tripcount min = MLP_LEN max = MLP_LEN

        Mul:
            for (uint8_t j = 0; j < DIM; j++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum[j] = A[j] * W[j][col];
            }

        Sum:
            for (uint8_t i = 0; i < 96; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage1[i] = temp_sum[i] + temp_sum[i + 96];
            }

            for (uint8_t i = 0; i < 48; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage2[i] =
                    temp_sum_stage1[i] + temp_sum_stage1[i + 48];
            }

            for (uint8_t i = 0; i < 24; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage3[i] =
                    temp_sum_stage2[i] + temp_sum_stage2[i + 24];
            }

            for (uint8_t i = 0; i < 12; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage4[i] =
                    temp_sum_stage3[i] + temp_sum_stage3[i + 12];
            }

            for (uint8_t i = 0; i < 6; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage5[i] =
                    temp_sum_stage4[i] + temp_sum_stage4[i + 6];
            }

            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage6[i] =
                    temp_sum_stage5[i] + temp_sum_stage5[i + 3];
            }

            O = (temp_sum_stage6[0] + temp_sum_stage6[1]) +
                (temp_sum_stage6[2] + B[col]);

            // Log("O: %d", O.to_int());
            quant_values = O * o_scale;
            // Log("quant_values: %f", quant_values.to_float());
        // Write results from local buffer to global memory for out
        writeC:
            out[row][col] =
                (round_fixed((ap_fixed<24, 8>)(quant_values))).to_char();
        }
    }
}

void MLP2(const int8_t in1[LENGTH][MLP_LEN], const scale_t in_scale,
          const int8_t weight[DIM][MLP_LEN], const scale_t w_scale,
          const qkv_bias_t bias[DIM], const scale_t quant_scale,
          int16_t out[LENGTH][DIM], scale_t *out_scale)
{
#pragma HLS array_partition variable = in1 type = block dim = 2 factor = t_dim
#pragma HLS array_partition variable = weight type = block dim = 1 factor = \
    t_dim
#pragma HLS array_partition variable = out type = block dim = 1 factor = t_len
    // #pragma HLS DATAFLOW

    // Local buffers to hold input data,
    // A: vector, W: matrix
    int8_t A[MLP_LEN];
    int8_t W[MLP_LEN][DIM];
    int16_t temp_sum[MLP_LEN];

    qkv_bias_t B[DIM];
    ap_int<25> O;

    ap_fixed<24, 16, AP_RND, AP_SAT> quant_values;

    // partitioning Array W
#pragma HLS array_partition variable = A type = complete
#pragma HLS array_partition variable = W type = complete
#pragma HLS array_partition variable = B type = complete
#pragma HLS array_partition variable = temp_sum type = complete

    // Read data from global memory and write into local buffer for in1
read_W:
    for (uint8_t i = 0; i < DIM; i++)
    {
#pragma HLS loop_tripcount min = t_dim max = t_dim
        for (uint16_t j = 0; j < MLP_LEN; j++)
        {
#pragma HLS unroll skip_exit_check
            W[j][i] = weight[i][j];
        }
    }

    const fix24_8I_t o_scale = in_scale * w_scale / quant_scale;
    *out_scale = quant_scale;

#ifdef DEBUG
    Log("scale1: %f", in_scale.to_float());
    Log("scale2: %f", w_scale.to_float());
    Log("out_scale: %f", o_scale.to_float());
    Log("quant_scale: %f", quant_scale.to_float());
#endif

read_B:
    for (uint8_t i = 0; i < DIM; i++)
    {
#pragma HLS loop_tripcount min = t_dim max = t_dim
#pragma HLS unroll skip_exit_check
        B[i] = bias[i];
    }

    // partitioning reduce sum reg
    ap_int<17> temp_sum_stage1[384];
#pragma HLS array_partition variable = temp_sum_stage1 type = complete
    ap_int<18> temp_sum_stage2[192];
#pragma HLS array_partition variable = temp_sum_stage2 type = complete
    ap_int<19> temp_sum_stage3[96];
#pragma HLS array_partition variable = temp_sum_stage3 type = complete
    ap_int<20> temp_sum_stage4[48];
#pragma HLS array_partition variable = temp_sum_stage4 type = complete
    ap_int<21> temp_sum_stage5[24];
#pragma HLS array_partition variable = temp_sum_stage5 type = complete
    ap_int<22> temp_sum_stage6[12];
#pragma HLS array_partition variable = temp_sum_stage6 type = complete
    ap_int<23> temp_sum_stage7[6];
#pragma HLS array_partition variable = temp_sum_stage7 type = complete
    ap_int<24> temp_sum_stage8[3];
#pragma HLS array_partition variable = temp_sum_stage8 type = complete

    // Calculate matrix multiplication using local data buffer based on input
    // size, and write results into local buffer for out
Len_Loop:
    for (uint8_t row = 0; row < LENGTH; row++)
    {
#pragma HLS loop_tripcount min = LENGTH max = LENGTH

    ReadA_Loop:
        for (uint16_t j = 0; j < MLP_LEN; j++)
        {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
            A[j] = in1[row][j];
        }

    Mul_DIM_Times:
        for (uint8_t col = 0; col < DIM; col++)
        {
#pragma HLS loop_tripcount min = DIM max = DIM

        Mul:
            for (uint16_t j = 0; j < MLP_LEN; j++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum[j] = A[j] * W[j][col];
            }

        Sum:
            for (uint16_t i = 0; i < 384; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage1[i] = temp_sum[i] + temp_sum[i + 384];
            }

            for (uint8_t i = 0; i < 192; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage2[i] =
                    temp_sum_stage1[i] + temp_sum_stage1[i + 192];
            }

            for (uint8_t i = 0; i < 96; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage3[i] =
                    temp_sum_stage2[i] + temp_sum_stage2[i + 96];
            }

            for (uint8_t i = 0; i < 48; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage4[i] =
                    temp_sum_stage3[i] + temp_sum_stage3[i + 48];
            }

            for (uint8_t i = 0; i < 24; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage5[i] =
                    temp_sum_stage4[i] + temp_sum_stage4[i + 24];
            }

            for (uint8_t i = 0; i < 12; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage6[i] =
                    temp_sum_stage5[i] + temp_sum_stage5[i + 12];
            }

            for (uint8_t i = 0; i < 6; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage7[i] =
                    temp_sum_stage6[i] + temp_sum_stage6[i + 6];
            }

            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check
#pragma HLS loop_tripcount min = 1 max = 1
                temp_sum_stage8[i] =
                    temp_sum_stage7[i] + temp_sum_stage7[i + 3];
            }

            O = (temp_sum_stage8[0] + temp_sum_stage8[1]) +
                (temp_sum_stage8[2] + B[col]);

            // Log("O: %d", O.to_int());
            quant_values = O * o_scale;
        // Write results from local buffer to global memory for out
        writeC:
            out[row][col] =
                (round_fixed((ap_fixed<24, 16>)(quant_values))).range(23, 8);
        }
    }
}
