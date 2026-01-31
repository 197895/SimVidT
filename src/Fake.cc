#include "LN.h"
#include <bits/stdint-intn.h>
#include "common.h"
#include "hls_stream.h"
#include "hls_vector.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

#define PARALLEL 48
#define FACTOR 4

#define REDUCE_STAGE1_CNT 24
#define REDUCE_STAGE2_CNT 12
#define REDUCE_STAGE3_CNT 6
#define REDUCE_STAGE4_CNT 3

extern "C"
{

    void I_LN(hls::stream<hls::vector<int16_t, 192>> &in,
              hls::stream<hls::vector<int8_t, 192>> &out,
              hls::stream<hls::vector<int16_t, 192>> &short_cut,
              const hls::vector<float, 96> *weights,
              const hls::vector<int32_t, 96> *bias, const float quant_values)
    {
#pragma HLS interface ap_fifo port = in depth = 197
#pragma HLS interface ap_fifo port = out depth = 197
#pragma HLS interface ap_fifo port = short_cut depth = 197
#pragma HLS interface ap_memory port = bias depth = 2
#pragma HLS interface ap_memory port = weights depth = 2

// #pragma HLS dataflow
#ifdef DEBUG
        FILE *file_LN;
        file_LN = fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/LAYERNORMAL.dat", "w");
#endif
        // 问题：为什么要96？ 32*96=3072 max 4096
        static hls::vector<int32_t, 96> bias_vec[2];
#pragma HLS bind_storage variable = bias_vec type = RAM_2P impl = auto
        // #pragma HLS array_partition variable = bias_vec type = complete

    read_bias:
        for (uint8_t i = 0; i < 2; i++)
        {
#pragma HLS loop_tripcount min = 2 max = 2
            for (uint8_t j = 0; j < 96; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(bias_vec + i))[j] = (*(bias + i))[j];
            }
        }

        static hls::vector<float, 96> weight_vec[2];
#pragma HLS bind_storage variable = weight_vec type = RAM_2P impl = auto
        // #pragma HLS array_partition variable = weight_vec type = complete

    read_weight:
        for (uint8_t i = 0; i < 2; i++)
        {
#pragma HLS loop_tripcount min = 2 max = 2
            for (uint8_t j = 0; j < 96; j++)
            {
#pragma HLS unroll skip_exit_check
                // 问题：为什么要现除？是会在编译的时候自动转换吗 不同block的权重不一样
                (*(weight_vec + i))[j] = (*(weights + i))[j] / quant_values;
            }
        }

        // 解读：缓存sum，辅助求均值
        ap_int<24> reduce_reg[96];
#pragma HLS array_partition variable = reduce_reg type = complete
        // 解读：平方项，X^2
        ap_uint<40> reduce_sqr[192];
#pragma HLS array_partition variable = reduce_reg type = complete

        hls::vector<ap_int<17>, 192> arg_vet;

    loop_LN:
        for (uint8_t row = 0; row < 197; row++)
        {
#pragma HLS loop_tripcount min = 197 max = 197

            const hls::vector<int16_t, 192> in_vec = in.read();
            short_cut.write(in_vec);
            // reg partition

        reduce_sum:
            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check

                for (uint8_t j = 0; j < 32; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        in_vec[i * 64 + j] + in_vec[i * 64 + j + 32];
                }

                for (uint8_t j = 0; j < 16; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 16];
                }

                for (uint8_t j = 0; j < 8; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 8];
                }

                for (uint8_t j = 0; j < 4; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 4];
                }

                for (uint8_t j = 0; j < 2; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 2];
                }

                for (uint8_t j = 0; j < 1; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 1];
                }
            }

            ap_int<24> sum = reduce_reg[0] + reduce_reg[32] + reduce_reg[64];
            // Log("%d", sum.to_int());
            // 解读：1/192=0.005208333333333333
            const int16_t avg = sum * (scale_t)0.005208333333333333;
            // Log("%d", avg);

            for (uint8_t i = 0; i < 192; i++)
            {
#pragma HLS unroll skip_exit_check
                arg_vet[i] = in_vec[i] - avg;
            }

        reduce_sqr_sum:
            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check
                for (uint8_t j = 0; j < 64; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        arg_vet[i * 64 + j] * arg_vet[i * 64 + j];
                }

                for (uint8_t j = 0; j < 32; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 32];
                }

                for (uint8_t j = 0; j < 16; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 16];
                }

                for (uint8_t j = 0; j < 8; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 8];
                }

                for (uint8_t j = 0; j < 4; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 4];
                }

                for (uint8_t j = 0; j < 2; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 2];
                }

                for (uint8_t j = 0; j < 1; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 1];
                }
            }

            ap_uint<40> sqr_sum = reduce_sqr[0] + reduce_sqr[64] + reduce_sqr[128];
            ap_uint<20> std = sqrtf(sqr_sum);
            uint32_t factor = 2147483647u / std;

            hls::vector<int8_t, 192> out_vec;
            // 问题：大概知道factor的作用是避免除法，具体不太清楚
            for (uint8_t i = 0; i < 2; i++)
            {
#pragma HLS loop_tripcount min = 2 max = 2
                for (uint8_t j = 0; j < 96; j++)
                {
#pragma HLS unroll skip_exit_check
                    int32_t temp = ((arg_vet[i * 96 + j] * factor) >> 1) +
                                   (*(bias_vec + i))[j];
                    (out_vec)[i * 96 + j] = round(temp * (*(weight_vec + i))[j]);
                }
            }

            out.write(out_vec);

#ifdef DEBUG
            if (file_LN)
            {
                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_LN, "%d\n", out_vec[i]);
                }
            }
#endif
        }

#ifdef DEBUG
        if (file_LN)
        {
            fclose(file_LN);
        }
#endif
    };

// void mytest(hls::stream<hls::vector<int16_t, 256>>&a,hls::stream<hls::vector<int16_t, 256>>&b,hls::stream<hls::vector<int16_t, 256>>&c){

//     hls::vector<int16_t, 256> a_buffer;
//     hls::vector<int16_t, 256> b_buffer;
//     hls::vector<int16_t, 256> temp;
//     #pragma HLS bind_storage variable=a_buffer type=ram_2p impl=bram
//     #pragma HLS bind_storage variable=b_buffer type=ram_2p impl=bram
//     #pragma HLS bind_storage variable=temp type=ram_2p impl=bram
//     a_buffer=a.read();
//     b_buffer=b.read();
//     for (int i=0;i<256;i++){
// #pragma HLS unroll skip_exit_check
//         temp[i]=a_buffer[i]*a_buffer[i];
//     }
//     c.write(temp);
// }
#define SIZE 16

    // 假设a是输入，b是输出，我们在模块内部创建一个BRAM来存中间结果
    void mytest(const int a[SIZE], int b[SIZE])
    {
#pragma HLS INTERFACE mode = ap_memory port = a
#pragma HLS INTERFACE mode = ap_memory port = b

        int temp_ram[SIZE];

// 在这里，我们告诉HLS，内部的数组'temp_ram'要用BRAM来实现
#pragma HLS BIND_STORAGE variable = temp_ram type = ram_2p impl = bram

        // 读a，写入内部BRAM
        for (int i = 0; i < SIZE; i++)
        {
#pragma HLS PIPELINE
            temp_ram[i] = a[i] * a[i];
        }

        // 从内部BRAM读出，写入输出b
        for (int i = 0; i < SIZE; i++)
        {
#pragma HLS PIPELINE
            b[i] = temp_ram[i];
        }
    }
    void QInt_LN_1764_768(hls::stream<hls::vector<int8_t, 384>> &in,
        hls::stream<hls::vector<int8_t, 384>> &out,
        hls::stream<hls::vector<int8_t, 384>> &short_cut,
        const hls::vector<float, 128> *weights,
        const hls::vector<ap_uint<1>, 768> &a_sign,
        const hls::vector<int32_t, 128> *bias,
        const float out_scale,
        const hls::vector<uint4_t, 768> &in_scale_mask,
        const float in_scale_base){
#pragma HLS interface ap_fifo port = in depth = 3528
#pragma HLS interface ap_fifo port = out depth = 3528
#pragma HLS interface ap_fifo port = short_cut depth = 3528
#pragma HLS interface ap_memory port = bias depth = 6
#pragma HLS interface ap_memory port = weights depth = 6
#pragma HLS interface ap_memory port = a_sign depth = 1
#pragma HLS interface ap_memory port = in_scale_mask depth = 1
            QInt_LN_n_768(in, out, short_cut, weights, a_sign, bias, out_scale, in_scale_mask, in_scale_base, 1764);
    }
    void QInt_LN_n_768(hls::stream<hls::vector<int8_t, 384>> &in,
                          hls::stream<hls::vector<int8_t, 384>> &out,
                          hls::stream<hls::vector<int8_t, 384>> &short_cut,
                          const hls::vector<float, 128> *weights,
                          const hls::vector<ap_uint<1>, 768> &a_sign,
                          const hls::vector<int32_t, 128> *bias,
                          const float out_scale,
                          const hls::vector<uint4_t, 768> &in_scale_mask,
                          const float in_scale_base,
                        uint16_t num_tokens)
    // refer to FQ-VIT
    // weight: abs(in_scale_base/out_scale*weights)
    // a_sign: A_sign
    // in_scale: in_scale1
    // in_scale_mask: in_scale_mask
    {
        #pragma HLS interface ap_fifo port = in depth = 3528
        #pragma HLS interface ap_fifo port = out depth = 3528
        #pragma HLS interface ap_fifo port = short_cut depth = 3528
        #pragma HLS interface ap_memory port = bias depth = 6
        #pragma HLS interface ap_memory port = weights depth = 6
        #pragma HLS interface ap_memory port = a_sign depth = 1
        #pragma HLS interface ap_memory port = in_scale_mask depth = 1
// #pragma HLS dataflow
#ifdef DEBUG
        FILE *file_LN;
        file_LN = fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/LAYERNORMAL.dat", "w");
#endif

        static hls::vector<int32_t, 128> bias_vec[6];
        static hls::vector<float, 128> weight_vec[6];
        static hls::vector<uint4_t, 768> in_scale_mask_vec;
        static hls::vector<bool, 768> a_sign_vec;
        // #pragma HLS bind_storage variable = bias_vec type = RAM_2P impl = bram
        // #pragma HLS bind_storage variable = weight_vec type = RAM_2P impl = bram
        // #pragma HLS bind_storage variable = in_scale_mask_vec type = RAM_2P impl = bram
#pragma HLS array_partition variable = bias_vec type = complete
#pragma HLS array_partition variable = weight_vec type = complete

    read_bias:
        for (uint8_t i = 0; i < 6; i++)
        {
#pragma HLS loop_tripcount min = 6 max = 6
            for (uint8_t j = 0; j < 128; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(bias_vec + i))[j] = (*(bias + i))[j];
            }
        }

        // #pragma HLS array_partition variable = weight_vec type = complete

    read_weight:
        for (uint8_t i = 0; i < 6; i++)
        {
#pragma HLS loop_tripcount min = 6 max = 6
            for (uint8_t j = 0; j < 128; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(weight_vec + i))[j] = (*(weights + i))[j];
            }
        }

    read_in_scale_mask:

        for (uint16_t j = 0; j < 768; j++)
        {
#pragma HLS unroll skip_exit_check
            in_scale_mask_vec[j] = in_scale_mask[j];
        }
    read_sign:
        for (uint16_t i = 0; i < 768; i++)
        {
            a_sign_vec[i] = a_sign[i];
        }
        // 解读：缓存sum，辅助求均值
        ap_int<24> reduce_reg[384];
#pragma HLS array_partition variable = reduce_reg type = complete
        // 解读：平方项，X^2
        ap_uint<40> reduce_sqr[768];
#pragma HLS array_partition variable = reduce_sqr type = complete
        // 为什么要用vector？假如不会生成bram的话，那用数组是不是效果一样？
        hls::vector<ap_int<9>, 256> arg_vet[3];

    loop_LN:
        for (uint16_t row = 0; row < 1764; row++)
        {
#pragma HLS loop_tripcount min = 1764 max = 1764
#pragma HLS PIPELINE II = 2
        load_token:
            int8_t in_vec[768];
#pragma HLS array_partition variable = in_vec type = complete
            for (uint8_t i = 0; i < 2; i++)
            {
#pragma HLS PIPELINE
                hls::vector<int8_t, 384> temp;
                temp = in.read();
                for (uint16_t j = 0; j < 384; j++)
                {
#pragma HLS unroll skip_exit_check
                    in_vec[i * 384 + j] = temp[j];
                }
                short_cut.write(temp);
            }
        shift_mask:
            for (uint16_t i = 0; i < 768; i++)
            {
#pragma HLS unroll skip_exit_check
                in_vec[i] = in_vec[i] < in_scale_mask_vec[i];
            }
        reduce_sum:
            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check

                for (uint16_t j = 0; j < 128; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 128 + j] =
                        in_vec[i * 256 + j] + in_vec[i * 256 + j + 128];
                }

                for (uint8_t j = 0; j < 64; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 128 + j] =
                        reduce_reg[i * 128 + j] + reduce_reg[i * 128 + j + 64];
                }

                for (uint8_t j = 0; j < 32; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 128 + j] =
                        reduce_reg[i * 128 + j] + reduce_reg[i * 128 + j + 32];
                }
                for (uint8_t j = 0; j < 16; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 128 + j] =
                        reduce_reg[i * 128 + j] + reduce_reg[i * 128 + j + 16];
                }
                for (uint8_t j = 0; j < 8; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 128 + j] =
                        reduce_reg[i * 128 + j] + reduce_reg[i * 128 + j + 8];
                }
                for (uint8_t j = 0; j < 4; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 128 + j] =
                        reduce_reg[i * 128 + j] + reduce_reg[i * 128 + j + 4];
                }

                for (uint8_t j = 0; j < 2; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 128 + j] =
                        reduce_reg[i * 128 + j] + reduce_reg[i * 128 + j + 2];
                }

                for (uint8_t j = 0; j < 1; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 128 + j] =
                        reduce_reg[i * 128 + j] + reduce_reg[i * 128 + j + 1];
                }
            }

            ap_int<24> sum = reduce_reg[0] + reduce_reg[128] + reduce_reg[256];
            //   Log("%d", sum.to_int());
            // 解读：1/768=0.001302083333333
            const int16_t avg = sum * (scale_t)0.001302083333333;
            // Log("%d", avg);

            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check
                for (uint16_t j = 0; j < 256; j++)
                {
#pragma HLS unroll skip_exit_check
                    arg_vet[i][j] = in_vec[i * 256 + j] - avg;
                }
            }

        reduce_sqr_sum:
            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check
                for (uint16_t j = 0; j < 256; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 256 + j] =
                        arg_vet[i][j] * arg_vet[i][j];
                }

                for (uint8_t j = 0; j < 128; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 256 + j] =
                        reduce_sqr[i * 256 + j] + reduce_sqr[i * 256 + j + 128];
                }

                for (uint8_t j = 0; j < 64; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 256 + j] =
                        reduce_sqr[i * 256 + j] + reduce_sqr[i * 256 + j + 64];
                }
                for (uint8_t j = 0; j < 32; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 256 + j] =
                        reduce_sqr[i * 256 + j] + reduce_sqr[i * 256 + j + 32];
                }
                for (uint8_t j = 0; j < 16; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 256 + j] =
                        reduce_sqr[i * 256 + j] + reduce_sqr[i * 256 + j + 16];
                }
                for (uint8_t j = 0; j < 8; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 256 + j] =
                        reduce_sqr[i * 256 + j] + reduce_sqr[i * 256 + j + 8];
                }

                for (uint8_t j = 0; j < 4; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 256 + j] =
                        reduce_sqr[i * 256 + j] + reduce_sqr[i * 256 + j + 4];
                }

                for (uint8_t j = 0; j < 2; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 256 + j] =
                        reduce_sqr[i * 256 + j] + reduce_sqr[i * 256 + j + 2];
                }

                for (uint8_t j = 0; j < 1; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 256 + j] =
                        reduce_sqr[i * 256 + j] + reduce_sqr[i * 256 + j + 1];
                }
            }

            ap_uint<40> sqr_sum = reduce_sqr[0] + reduce_sqr[256] + reduce_sqr[512];
            ap_uint<20> std = sqrtf(sqr_sum);
        compute_output:
            float weight_scale = avg / (std * out_scale);
            hls::vector<int8_t, 384> out_vec;
            // out_vec=weight_scale;
            // out.write(out_vec);
            for (uint8_t i1 = 0; i1 < 2; i1++)
            {
#pragma HLS loop_tripcount min = 2 max = 2
                for (uint8_t i2 = 0; i2 < 3; i2++)
                {
                    uint8_t i = i1 * 3 + i2;
#pragma HLS unroll skip_exit_check
                    for (uint16_t j = 0; j < 128; j++)
                    {
#pragma HLS unroll skip_exit_check
                        // 参考FQ-VIT
                        // A=weight/std,weight=(weights)/out_scale,bias_int32=bias/out_scale
                        // weight_scale*weight=(mean_x_q / std_x_q).unsqueeze(-1) *self.weight.reshape(1, 1, -1)) / out_scale
                        //
                        fix24_8I_t A = (*(weight_vec + i))[j] * in_scale_base / std;
                        ap_uint<5> N = ap_fixed_log2<fix24_8I_t>(A);
                        ap_uint<8> M = A << N;
                        int32_t B = ((bias_vec[i][j] << N) -
                                         (int32_t)round((*(weight_vec + i))[j] * weight_scale)
                                     << N);
                        out_vec[i2 * 128 + j] = (a_sign_vec[i * 128 + j] * M * in_vec[i1 * 384 + j] + B) >> N;
                    }
                }
                out.write(out_vec);
            }
            // uint32_t factor = 2147483647u / std;
            //             // 问题：大概知道factor的作用是避免除法，具体不太清楚
            //             for (uint8_t i = 0; i < 2; i++)
            //             {
            // #pragma HLS loop_tripcount min = 2 max = 2
            //                 for (uint8_t j = 0; j < 96; j++)
            //                 {
            // #pragma HLS unroll skip_exit_check
            //                     int32_t temp = ((arg_vet[i * 96 + j] * factor) >> 1) +
            //                                    (*(bias_vec + i))[j];
            //                     (out_vec)[i * 96 + j] = round(temp * (*(weight_vec + i))[j]);
            //                 }
            //             }

            // out.write(out_vec);

#ifdef DEBUG
            if (file_LN)
            {
                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_LN, "%d\n", out_vec[i]);
                }
            }
#endif
        }

#ifdef DEBUG
        if (file_LN)
        {
            fclose(file_LN);
        }
#endif
    };

    void I_LN64(hls::stream<hls::vector<int16_t, 192>> &in,
                hls::stream<hls::vector<int8_t, 192>> &out,
                hls::stream<hls::vector<int16_t, 192>> &short_cut,
                const hls::vector<float, 48> *weights,
                const hls::vector<int64_t, 48> *bias, const float quant_values,
                float *out_scale)
    {
#pragma HLS interface ap_fifo port = in depth = 197
#pragma HLS interface ap_fifo port = out depth = 197
#pragma HLS interface ap_fifo port = short_cut depth = 197
#pragma HLS interface ap_memory port = weights depth = 2
#pragma HLS interface ap_memory port = bias depth = 4

// #pragma HLS dataflow
#ifdef DEBUG
        FILE *file_LN;
        file_LN = fopen("/Data/Vit_Tiny/hls_Vit_Tiny/data/LAYERNORMAL64.dat", "w");
#endif

        static hls::vector<int64_t, 48> bias_vec[4];
#pragma HLS bind_storage variable = bias_vec type = RAM_2P impl = auto

        *out_scale = quant_values;

    read_bias:
        for (uint8_t i = 0; i < 4; i++)
        {
#pragma HLS loop_tripcount min = 4 max = 4
            for (uint8_t j = 0; j < 48; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(bias_vec + i))[j] = (*(bias + i))[j];
            }
        }

        static hls::vector<float, 96> weight_vec[2];
#pragma HLS bind_storage variable = weight_vec type = RAM_2P impl = auto
        // #pragma HLS array_partition variable = weight_vec type = complete

    read_weight:
        for (uint8_t i = 0; i < 4; i++)
        {
#pragma HLS loop_tripcount min = 4 max = 4
            for (uint8_t j = 0; j < 48; j++)
            {
#pragma HLS unroll skip_exit_check
                (*(weight_vec + i))[j] = (*(weights + i))[j] / quant_values;
            }
        }

        ap_int<24> reduce_reg[96];
#pragma HLS array_partition variable = reduce_reg type = complete

        ap_uint<40> reduce_sqr[192];
#pragma HLS array_partition variable = reduce_reg type = complete

        hls::vector<ap_int<17>, 192> arg_vet;

    loop_LN:
        for (uint8_t row = 0; row < 197; row++)
        {
#pragma HLS loop_tripcount min = 197 max = 197

            const hls::vector<int16_t, 192> in_vec = in.read();
            short_cut.write(in_vec);
            // reg partition

        reduce_sum:
            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check

                for (uint8_t j = 0; j < 32; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        in_vec[i * 64 + j] + in_vec[i * 64 + j + 32];
                }

                for (uint8_t j = 0; j < 16; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 16];
                }

                for (uint8_t j = 0; j < 8; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 8];
                }

                for (uint8_t j = 0; j < 4; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 4];
                }

                for (uint8_t j = 0; j < 2; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 2];
                }

                for (uint8_t j = 0; j < 1; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_reg[i * 32 + j] =
                        reduce_reg[i * 32 + j] + reduce_reg[i * 32 + j + 1];
                }
            }

            ap_int<24> sum = reduce_reg[0] + reduce_reg[32] + reduce_reg[64];
            // Log("%d", sum.to_int());

            const int16_t avg = sum * (scale_t)0.005208333333333333;
            // Log("%d", avg);

            for (uint8_t i = 0; i < 192; i++)
            {
#pragma HLS unroll skip_exit_check
                arg_vet[i] = in_vec[i] - avg;
            }

        reduce_sqr_sum:
            for (uint8_t i = 0; i < 3; i++)
            {
#pragma HLS unroll skip_exit_check
                for (uint8_t j = 0; j < 64; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        arg_vet[i * 64 + j] * arg_vet[i * 64 + j];
                }

                for (uint8_t j = 0; j < 32; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 32];
                }

                for (uint8_t j = 0; j < 16; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 16];
                }

                for (uint8_t j = 0; j < 8; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 8];
                }

                for (uint8_t j = 0; j < 4; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 4];
                }

                for (uint8_t j = 0; j < 2; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 2];
                }

                for (uint8_t j = 0; j < 1; j++)
                {
#pragma HLS unroll skip_exit_check
                    reduce_sqr[i * 64 + j] =
                        reduce_sqr[i * 64 + j] + reduce_sqr[i * 64 + j + 1];
                }
            }

            ap_uint<40> sqr_sum = reduce_sqr[0] + reduce_sqr[64] + reduce_sqr[128];
            ap_uint<20> std = sqrtf(sqr_sum);
            uint32_t factor = 2147483647u / std;

            hls::vector<int8_t, 192> out_vec;

            for (uint8_t i = 0; i < 4; i++)
            {
#pragma HLS loop_tripcount min = 2 max = 2
                for (uint8_t j = 0; j < 48; j++)
                {
#pragma HLS unroll skip_exit_check
                    ap_int<40> temp = ((arg_vet[i * 48 + j] * factor) >> 1) +
                                      (*(bias_vec + i))[j];
                    (out_vec)[i * 48 + j] = round(temp * (*(weight_vec + i))[j]);
                }
            }

            out.write(out_vec);

#ifdef DEBUG
            if (file_LN)
            {
                for (uint8_t i = 0; i < 192; i++)
                {
                    fprintf(file_LN, "%d\n", out_vec[i]);
                }
            }
#endif
        }

#ifdef DEBUG
        if (file_LN)
        {
            fclose(file_LN);
        }
#endif
    };
}

/*
static inline void I_LN(const int16_t in[192], int8_t out[192],
                        const float in_scale[192], const int32_t bias[192]) {
#pragma HLS ARRAY_PARTITION variable = in type = complete
#pragma HLS ARRAY_PARTITION variable = out type = complete
#pragma HLS ARRAY_PARTITION variable = in_scale type = complete
#pragma HLS ARRAY_PARTITION variable = bias type = complete

    int32_t sum = 0;
#pragma HLS BIND_OP variable = sum op = add impl = dsp latency = -1

    for (uint8_t i = 0; i < 192; i++) {
#pragma HLS loop_tripcount min = 192 max = 192
        sum = sum + *(in + i);
    }

    const int16_t avg_val = sum * (scale_t)0.0052083333333333;
#pragma HLS BIND_OP variable = avg_val op = mul impl = dsp latency = -1

    uint32_t sqr_sum = 0;

    for (uint8_t i = 0; i < 192; i++) {
        int16_t val = *(in + i) - avg_val;
        sqr_sum = sqr_sum + val * val;
#pragma HLS BIND_OP variable = sqr_sum op = add impl = dsp latency = -1
#pragma HLS BIND_OP variable = val op = mul impl = dsp latency = -1
    }

    uint64_t tmp = 65536UL; // 1 << 16
    for (int i = 0; i < 10; i++) {
        tmp = (tmp + (sqr_sum / tmp)) / 2;
    }
    std = tmp;
    factor = 2147483647 / std;

    for (uint8_t i = 0; i < 192; i++) {
#pragma HLS loop_tripcount min = 1 max = 1
#pragma HLS UNROLL skip_exit_check
        const float scale = *(in_scale + i);
        const int32_t bia = *(bias + i);

        ap_int<17> val = *(in + i) - avg_val;
        int32_t temp = bia + ((val * factor) >> 1);
        *(out + i) = round(temp * scale);
    }
}

static inline void I_LN64(const int16_t in[192], int8_t out[192],
                          const float in_scale[192], const int64_t bias[192]) {
    int32_t sum = 0;

    for (uint8_t i = 0; i < 192; i++) {
        sum = sum + *(in + i);
    }

    const int16_t avg_val = sum * (scale_t)(0.0052083333333333);
    int64_t sqr_sum = 0;
    uint32_t std = 0;

    for (uint8_t i = 0; i < 192; i++) {
        int32_t val = *(in + i) - avg_val;
        sqr_sum = sqr_sum + val * val;
    }

    uint64_t tmp = 65536UL; // 1 << 16
    for (int i = 0; i < 10; i++) {
        tmp = (tmp + (sqr_sum / tmp)) / 2;
    }
    std = tmp;

    int64_t factor = 2147483647 / std;

    for (uint8_t i = 0; i < 192; i++) {
        const float scale = *(in_scale + i);
        const int32_t bia = *(bias + i);

        int32_t val = *(in + i) - avg_val;
        int32_t temp = bia + ((val * factor) >> 1);
        *(out + i) = round(temp * scale);
    }
}

void I_LayerNormal(const int16_t in[197][192], int8_t out[197][192],
                   const float in_scale[192], const float quant_scale,
                   const int32_t bias[192], float *out_scale) {
#pragma HLS ARRAY_PARTITION variable = in type = block dim = 2 factor = 192
#pragma HLS ARRAY_PARTITION variable = out type = block dim = 2 factor = 192
#pragma HLS ARRAY_PARTITION variable = in_scale type = complete
#pragma HLS ARRAY_PARTITION variable = bias type = complete

    int32_t bias_buffer[192];
    float scale_buffer[192];
#pragma HLS ARRAY_PARTITION variable = bias_buffer type = complete
#pragma HLS ARRAY_PARTITION variable = scale_buffer type = complete

    const float quan_scale = quant_scale;

    for (uint8_t i = 0; i < 192; i++) {
#pragma HLS loop_tripcount min = 192 max = 192
#pragma HLS UNROLL skip_exit_check
        scale_buffer[i] = *(in_scale + i) / quan_scale;
    }

    for (uint8_t i = 0; i < 192; i++) {
#pragma HLS loop_tripcount min = 192 max = 192
#pragma HLS UNROLL skip_exit_check
        bias_buffer[i] = *(bias + i);
    }

    for (uint8_t i = 0; i < 197; i++) {
        I_LN(in[i], out[i], scale_buffer, bias_buffer);
    }

    *out_scale = quan_scale;

#ifdef DEBUG
    Log("I_LayerNormal.in_quant_scale: %f", quant_scale.to_float());
#endif

#ifdef DEBUG
    FILE *file_LN;
    file_LN = fopen("LAYERNORMAL.dat", "w");

    if (file_LN) {
        for (uint8_t i = 0; i < 197; i++) {
            for (uint8_t j = 0; j < 192; j++) {
                fprintf(file_LN, "%10d", out[i][j]);
            }

            fprintf(file_LN, "\n");
        }
    }

    fclose(file_LN);
#endif
}

void I_LayerNormal64(const int16_t in[197][192], int8_t out[197][192],
                     const float in_scale[192], const float quant_scale,
                     const int64_t bias[192], float *out_scale) {
    int64_t bias_buffer[192];
    float scale_buffer[192];
    const float quan_scale = quant_scale;

    for (uint8_t i = 0; i < 192; i++) {
        scale_buffer[i] = *(in_scale + i) / quan_scale;
    }

    for (uint8_t i = 0; i < 192; i++) {
        bias_buffer[i] = *(bias + i);
    }

    for (uint8_t i = 0; i < 197; i++) {
        I_LN64(in[i], out[i], scale_buffer, bias_buffer);
    }

    *out_scale = quan_scale;

#ifdef DEBUG
    FILE *file_LN;
    file_LN = fopen("LAYERNORMAL.dat", "w");

    if (file_LN) {
        for (uint8_t i = 0; i < 197; i++) {
            for (uint8_t j = 0; j < 192; j++) {
                fprintf(file_LN, "%10d", out[i][j]);
            }

            fprintf(file_LN, "\n");
        }
    }

    fclose(file_LN);
#endif
}
*/
