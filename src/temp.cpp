// =======================================================================
//          COMPLETE HLS SOURCE FILE USING ARRAY OF STREAMS
// =======================================================================

#include "common.h" // Assuming this contains type definitions like parallel_t, TOKEN_DIM, etc.
void LN_pass1(
    hls::stream<parallel_t> in1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> in2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> out1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> out2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> out3[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> out4[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<ap_fixed<32, 10>> common_factor_A_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<ap_fixed<32, 10>> common_factor_B_stream[ATTN_PARALLEL_TOKEN_NUM],
    const float out_scale,
    const ap_uint<4> in_scale_mask[TOKEN_DIM],
    const float in_scale_base)
{
#pragma HLS INTERFACE ap_fifo port = in1

#pragma HLS INTERFACE s_axilite port = return bundle = control

#pragma HLS ARRAY_PARTITION variable = in_scale_mask complete dim = 1

    // 主循环，处理 N_NUM 个 token，以 ATTN_PARALLEL_TOKEN_NUM 为步长
process_token_groups_loop:
    for (int i = 0; i < N_NUM; i += ATTN_PARALLEL_TOKEN_NUM)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM / ATTN_PARALLEL_TOKEN_NUM max = N_NUM / ATTN_PARALLEL_TOKEN_NUM

    // 并行处理 ATTN_PARALLEL_TOKEN_NUM 个 token
    process_parallel_tokens:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            // 边界检查
            if (i + token_idx >= N_NUM)
                continue;

            // 用于处理单个token的内部数组
            int8_t in_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
            int16_t x_q_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = x_q_array complete dim = 1

            // 1. 从输入流中读取一个完整的token
            parallel_t in_vec1 = in1[token_idx].read();
            parallel_t in_vec2 = in2[token_idx].read();
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                in_array[p] = in_vec1[p];
                in_array[p + PARALLEL_DIM] = in_vec2[p];
            }

            // 2. 应用 in_scale_mask
            for (int j = 0; j < TOKEN_DIM; j++)
            {
#pragma HLS UNROLL
                x_q_array[j] = in_array[j] << in_scale_mask[j];
            }

            // 3. 计算 sum(x_q) 和 sum(x_q^2)
            int32_t sum_x_q = 0;
            int64_t sum_sq_x_q = 0;
            for (int j = 0; j < TOKEN_DIM; j++)
            {
#pragma HLS UNROLL
                int16_t val = x_q_array[j];
                sum_x_q += val;
                sum_sq_x_q += (int64_t)val * val;
            }

            // 4. 计算均值和标准差相关的因子
            float mean_x_q = (float)sum_x_q / TOKEN_DIM * in_scale_base;
            float var_val = (float)(TOKEN_DIM * sum_sq_x_q - (int64_t)sum_x_q * sum_x_q);
            const float epsilon = 1e-5f;
            float std_x_q = (in_scale_base / TOKEN_DIM) * hls::sqrt(var_val > 0 ? var_val : 0) + epsilon;

            // 5. 计算并写出公共因子
            float inv_std_x_q = 1.0f / std_x_q;
            ap_fixed<32, 10> common_factor_A = in_scale_base * inv_std_x_q / out_scale;
            ap_fixed<32, 10> common_factor_B = mean_x_q * inv_std_x_q / out_scale;

            common_factor_A_stream[token_idx].write(common_factor_A);
            common_factor_B_stream[token_idx].write(common_factor_B);

            // 6. 将 x_q_array 拆分并写入到4个输出流中
            hls::vector<int16_t, TOKEN_DIM / 4> out_vec1, out_vec2, out_vec3, out_vec4;
            for (int j = 0; j < TOKEN_DIM / 4; j++)
            {
#pragma HLS UNROLL
                out_vec1[j] = x_q_array[j];
                out_vec2[j] = x_q_array[j + TOKEN_DIM / 4];
                out_vec3[j] = x_q_array[j + 2 * TOKEN_DIM / 4];
                out_vec4[j] = x_q_array[j + 3 * TOKEN_DIM / 4];
            }
            out1[token_idx].write(out_vec1);
            out2[token_idx].write(out_vec2);
            out3[token_idx].write(out_vec3);
            out4[token_idx].write(out_vec4);
        }
    }
}

static void get_MN(ap_fixed<32, 10> x_abs, ap_int<9> &M, ap_uint<5> &N)
{
#pragma HLS INLINE
    const int bit = 8;
    int log2_x = ap_fixed_log2(x_abs);
    int n_int = bit - 1 - log2_x;

    if (n_int < 0)
        n_int = 0;
    if (n_int > 31)
        n_int = 31;
    N = (ap_uint<5>)n_int;

    int m_int = x_abs << N;

    if (m_int < 0)
        m_int = 0;
    if (m_int > 255)
        m_int = 255;
    M = (ap_int<9>)m_int;
}

void LN_pass2(
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> in1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> in2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> in3[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> in4[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<ap_fixed<32, 10>> common_factor_A_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<ap_fixed<32, 10>> common_factor_B_stream[ATTN_PARALLEL_TOKEN_NUM],
    const ap_fixed<32, 10> weight[TOKEN_DIM],
    const ap_fixed<32, 10> bias[TOKEN_DIM],
    const ap_uint<1> a_sign[TOKEN_DIM])
{

// 主循环，处理 N_NUM 个 token 组
process_token_groups_loop:
    for (int i = 0; i < N_NUM; i += ATTN_PARALLEL_TOKEN_NUM)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM / ATTN_PARALLEL_TOKEN_NUM max = N_NUM / ATTN_PARALLEL_TOKEN_NUM

        // 步骤 1: 预先读取并缓存所有并行 token 的公共因子和中间数据
        ap_fixed<32, 10> common_factor_A[ATTN_PARALLEL_TOKEN_NUM];
        ap_fixed<32, 10> common_factor_B[ATTN_PARALLEL_TOKEN_NUM];
        int16_t x_q_cache[ATTN_PARALLEL_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = common_factor_A complete dim = 1
#pragma HLS ARRAY_PARTITION variable = common_factor_B complete dim = 1
#pragma HLS ARRAY_PARTITION variable = x_q_cache complete dim = 1
#pragma HLS ARRAY_PARTITION variable = x_q_cache cyclic factor = 16 dim = 2 // Example partition

    // 读取和重构数据 (这个部分不能被流水线化)
    load_and_reconstruct:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            if (i + token_idx >= N_NUM)
                continue;

            common_factor_A[token_idx] = common_factor_A_stream[token_idx].read();
            common_factor_B[token_idx] = common_factor_B_stream[token_idx].read();

            hls::vector<int16_t, TOKEN_DIM / 4> in_vec1 = in1[token_idx].read();
            hls::vector<int16_t, TOKEN_DIM / 4> in_vec2 = in2[token_idx].read();
            hls::vector<int16_t, TOKEN_DIM / 4> in_vec3 = in3[token_idx].read();
            hls::vector<int16_t, TOKEN_DIM / 4> in_vec4 = in4[token_idx].read();

            for (int j = 0; j < TOKEN_DIM / 4; j++)
            {
#pragma HLS UNROLL
                x_q_cache[token_idx][j] = in_vec1[j];
                x_q_cache[token_idx][j + TOKEN_DIM / 4] = in_vec2[j];
                x_q_cache[token_idx][j + 2 * TOKEN_DIM / 4] = in_vec3[j];
                x_q_cache[token_idx][j + 3 * TOKEN_DIM / 4] = in_vec4[j];
            }
        }

        // 步骤 2: 主流水线，遍历所有维度
        int8_t out_array[ATTN_PARALLEL_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = out_array cyclic factor = 16 dim = 2 // Match partitioning of x_q_cache

    channel_loop: // 这是主流水线
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS PIPELINE II = 1

        // 内部循环展开，并行处理所有 token 的第 j 个维度
        process_tokens_in_parallel:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL
                if (i + token_idx >= N_NUM)
                    continue;

                ap_fixed<32, 10> A_j = common_factor_A[token_idx] * weight[j];
                ap_int<9> M;
                ap_uint<5> N;
                get_MN(hls::abs(A_j), M, N);
                ap_fixed<32, 10> B_1 = bias[j];
                ap_fixed<32, 10> B_2 = common_factor_B[token_idx] * weight[j];

                int B_int = (B_1 - B_2).to_int() << N;
                ap_int<9> M_signed = (a_sign[j] == 1) ? M : (ap_int<9>)(-M);

                int numerator = M_signed * x_q_cache[token_idx][j] + B_int;
                int x_q_out_temp = (numerator) >> N;
                out_array[token_idx][j] = clip_to_int8(x_q_out_temp);
            }
        }

        // 步骤 3: 打包并写出结果
    write_output:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            if (i + token_idx >= N_NUM)
                continue;

            parallel_t out_vec1, out_vec2;
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                out_vec1[p] = out_array[token_idx][p];
                out_vec2[p] = out_array[token_idx][p + PARALLEL_DIM];
            }
            out1[token_idx].write(out_vec1);
            out2[token_idx].write(out_vec2);
        }
    }
}

void qkv_proj_pass1_v3(
    ap_int<72> weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    hls::stream<parallel_t> input_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[PARALLEL_TOKEN_NUM],
    hls::stream<int> out_stream[PARALLEL_TOKEN_NUM])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
    ap_int<8> in_array[PARALLEL_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 2

    for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)
    load_input:
        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            parallel_t input_vec1 = input_stream1[token].read();
            parallel_t input_vec2 = input_stream2[token].read();
            for (int k = 0; k < PARALLEL_DIM; k++)
            {
#pragma HLS UNROLL
                in_array[token][k] = input_vec1[k];
                in_array[token][PARALLEL_DIM + k] = input_vec2[k];
            }
        }

    linear_main_loop:

        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
#pragma HLS PIPELINE II = 2
            ap_int<8> weight_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1

        load_weight:
            for (int k = 0; k < ceildiv(TOKEN_DIM, 9); k++)
            {
#pragma HLS UNROLL
                ap_int<72> storage_temp[1];
                storage_temp[0] = weight[j][k];
                int8_t array_temp[9];
#pragma HLS ARRAY_PARTITION variable = array_temp complete dim = 1
                storage2vector<72, 1, 9>(storage_temp, array_temp);
                for (int e = 0; e < 9; e++)
                {
#pragma HLS UNROLL
                    if (k * 9 + e >= TOKEN_DIM)
                        break;
                    weight_array[k * 9 + e] = array_temp[e];
                }
            }
            hls::vector<int, PARALLEL_TOKEN_NUM> token_sum_total;
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 1
            for (int t = 0; t < PARALLEL_TOKEN_NUM; t++)
            {
#pragma HLS UNROLL
                token_sum_total[t] = 0;
            }

            ap_int<8> weight_array_half[2][TOKEN_DIM / 2];
            ap_int<8> in_array_half[2][PARALLEL_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = weight_array_half complete dim = 1
#pragma HLS ARRAY_PARTITION variable = weight_array_half complete dim = 2
#pragma HLS ARRAY_PARTITION variable = in_array_half complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_array_half complete dim = 2
#pragma HLS ARRAY_PARTITION variable = in_array_half complete dim = 3
            for (int w = 0; w < TOKEN_DIM / 2; w++)
            {
#pragma HLS UNROLL
                weight_array_half[0][w] = weight_array[w];
                weight_array_half[1][w] = weight_array[w + TOKEN_DIM / 2];
            }
            for (int p = 0; p < PARALLEL_TOKEN_NUM; p++)
            {
#pragma HLS UNROLL
                for (int w = 0; w < TOKEN_DIM / 2; w++)
                {
#pragma HLS UNROLL
                    in_array_half[0][p][w] = in_array[p][w];
                    in_array_half[1][p][w] = in_array[p][w + TOKEN_DIM / 2];
                }
            }
            for (int part = 0; part < 2; part++)
            {
#pragma HLS PIPELINE II = 1
                for (int token_group = 0; token_group < PARALLEL_TOKEN_NUM / 2; token_group++)
                {
#pragma HLS UNROLL
                compute_linear:
                    int result1, result2;
                    dual_dot_product_int8<TOKEN_DIM / 2>(
                        in_array_half[part][token_group], in_array_half[part][token_group + 1],
                        weight_array_half[part],
                        result1, result2);
                    token_sum_total[token_group * 2] += result1;
                    token_sum_total[token_group * 2 + 1] += result2;
                    if (part == 1)
                    {
                        out_stream[token_group * 2].write(token_sum_total[token_group * 2]);
                        out_stream[token_group * 2 + 1].write(token_sum_total[token_group * 2 + 1]);
                    }
                }
            }
        }
    }
}

void qkv_proj_pass2_v3(
    hls::stream<int> in_stream[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream2[PARALLEL_TOKEN_NUM],
    ap_fixed<32, 10> overall_scale)
{
    for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)

        int requant_val[PARALLEL_TOKEN_NUM];
        int8_t result[PARALLEL_TOKEN_NUM];
        int out_array[PARALLEL_TOKEN_NUM][TOKEN_DIM];
        int in_val[PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = requant_val complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_val complete dim = 1

        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS PIPELINE II = 1

            for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
            {
#pragma HLS UNROLL
                if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                    break;
                in_val[token] = in_stream[token].read();
#pragma HLS BIND_OP variable = requant_val op = mul impl = dsp latency = 3
                requant_val[token] = in_val[token] * overall_scale;
                result[token] = clip_to_int8(requant_val[token]);
                out_array[token][j] = result[token];
            }
        }

        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                break;
            parallel_t out_vec1;
            parallel_t out_vec2;
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                out_vec1[p] = out_array[token][p];
                out_vec2[p] = out_array[token][PARALLEL_DIM + p];
            }
            out_stream1[token].write(out_vec1);
            out_stream2[token].write(out_vec2);
        }
    }
}

void mlp1_v3(
    ap_int<72> weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    hls::stream<parallel_t> in_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> in_stream2[PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int, 4>> out_stream[PARALLEL_TOKEN_NUM])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 3

    ap_int<8> in_array[PARALLEL_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 2
    ap_int<8> weight_array[4][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 2
    int8_t output_array[PARALLEL_TOKEN_NUM][4 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = output_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = output_array complete dim = 2

    for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)

        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                break;
            parallel_t in_vec1 = in_stream1[token].read();
            parallel_t in_vec2 = in_stream2[token].read();
        load_input:

            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                in_array[token][p] = in_vec1[p];
                in_array[token][p + PARALLEL_DIM] = in_vec2[p];
            }
        }

    linear_main_loop:
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
#pragma HLS PIPELINE II = 2

        load_weight:
            for (int t = 0; t < 4; t++)
            {
#pragma HLS UNROLL
                for (int k = 0; k < ceildiv(TOKEN_DIM, 9); k++)
                {
#pragma HLS UNROLL

                    ap_int<72> storage_temp[1];
                    storage_temp[0] = weight[j][t][k];
                    int8_t array_temp[9];
#pragma HLS ARRAY_PARTITION variable = array_temp complete dim = 1
                    storage2vector<72, 1, 9>(storage_temp, array_temp);
                    for (int e = 0; e < 9; e++)
                    {
#pragma HLS UNROLL
                        if (k * 9 + e >= TOKEN_DIM)
                            break;
                        weight_array[t][k * 9 + e] = array_temp[e];
                    }
                }
            }

            // 为分块计算准备数据结构
            ap_int<8> weight_array_half[2][4][TOKEN_DIM / 2];
#pragma HLS ARRAY_PARTITION variable = weight_array_half complete dim = 1
#pragma HLS ARRAY_PARTITION variable = weight_array_half complete dim = 2
#pragma HLS ARRAY_PARTITION variable = weight_array_half complete dim = 3

            ap_int<8> in_array_half[2][PARALLEL_TOKEN_NUM][TOKEN_DIM / 2];
#pragma HLS ARRAY_PARTITION variable = in_array_half complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_array_half complete dim = 2
#pragma HLS ARRAY_PARTITION variable = in_array_half complete dim = 3

            // 将加载好的权重填充到 weight_array_half
            for (int t = 0; t < 4; t++)
            {
#pragma HLS UNROLL
                for (int w = 0; w < TOKEN_DIM / 2; w++)
                {
#pragma HLS UNROLL
                    weight_array_half[0][t][w] = weight_array[t][w];
                    weight_array_half[1][t][w] = weight_array[t][w + TOKEN_DIM / 2];
                }
            }

            // 将输入数据填充到 in_array_half
            for (int p = 0; p < PARALLEL_TOKEN_NUM; p++)
            {
#pragma HLS UNROLL
                for (int w = 0; w < TOKEN_DIM / 2; w++)
                {
#pragma HLS UNROLL
                    in_array_half[0][p][w] = in_array[p][w];
                    in_array_half[1][p][w] = in_array[p][w + TOKEN_DIM / 2];
                }
            }
            // 初始化累加器
            hls::vector<int, 4> token_sum[PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = token_sum complete dim = 1
            for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
            {
#pragma HLS UNROLL
                for (int v = 0; v < 4; v++)
                {
#pragma HLS UNROLL
                    token_sum[token][v] = 0;
                }
            }

            // 使用 part 循环执行两次 TOKEN_DIM/2 的计算
            for (int part = 0; part < 2; part++)
            {
#pragma HLS PIPELINE II = 1
            compute_linear:
                for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
                {
#pragma HLS UNROLL
                    if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                        break;

                    int token_sum_cache_part[4]; // 存储部分结果
#pragma HLS ARRAY_PARTITION variable = token_sum_cache_part complete dim = 1
                    // 使用 <TOKEN_DIM/2> 和 _half 数组进行计算
                    dual_dot_product_int8<TOKEN_DIM / 2>(
                        weight_array_half[part][0], weight_array_half[part][1],
                        in_array_half[part][token],
                        token_sum_cache_part[0], token_sum_cache_part[1]);
                    dual_dot_product_int8<TOKEN_DIM / 2>(
                        weight_array_half[part][2], weight_array_half[part][3],
                        in_array_half[part][token],
                        token_sum_cache_part[2], token_sum_cache_part[3]);

                    // 累加结果
                    for (int k = 0; k < 4; k++)
                    {
#pragma HLS UNROLL
                        token_sum[token][k] += token_sum_cache_part[k];
                    }
                }
            }

        // 将累加完成后的最终结果写入 stream
        stream_output:
            for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
            {
#pragma HLS UNROLL
                if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                    break;
                out_stream[token].write(token_sum[token]);
            }
        }
    }
}


/**
 * @brief 从输入流中加载一个批次的 token 数据到本地缓冲区。
 */
static void load_input_batch(
    hls::stream<parallel_t> in_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> in_stream2[PARALLEL_TOKEN_NUM],
    ap_int<8> input_buffer[PARALLEL_TOKEN_NUM][TOKEN_DIM],
    const int batch_idx)
{
#pragma HLS INLINE // 内联此函数，不产生函数调用开销
    for (int token_idx = 0; token_idx < PARALLEL_TOKEN_NUM; token_idx++)
    {
#pragma HLS UNROLL
        if (batch_idx * PARALLEL_TOKEN_NUM + token_idx >= N_NUM) continue;

        parallel_t in_vec1 = in_stream1[token_idx].read();
        parallel_t in_vec2 = in_stream2[token_idx].read();

        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            input_buffer[token_idx][p] = in_vec1[p];
            input_buffer[token_idx][p + PARALLEL_DIM] = in_vec2[p];
        }
    }
}

/**
 * @brief 为指定的输出神经元加载并解包（反序列化）权重。
 */
static void mlp1_load_and_unpack_weights(
    int out_neuron_idx,
    ap_int<72> global_weights[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    ap_int<8> neuron_weights_out[4][TOKEN_DIM])
{
#pragma HLS INLINE // 内联此函数
    
    // 权重以72位（9个8位整数）为单位打包存储
    const int PACK_FACTOR = 9;
    ap_int<72> packed_weights_temp;
    int8_t unpacked_weights_temp[PACK_FACTOR];
#pragma HLS ARRAY_PARTITION variable = unpacked_weights_temp complete dim = 1

    for (int out_group = 0; out_group < 4; out_group++)
    {
#pragma HLS UNROLL
        for (int pack_idx = 0; pack_idx < ceildiv(TOKEN_DIM, PACK_FACTOR); pack_idx++)
        {
#pragma HLS UNROLL
            packed_weights_temp = global_weights[out_neuron_idx][out_group][pack_idx];
            storage2vector<72, 1, PACK_FACTOR>(&packed_weights_temp, unpacked_weights_temp);

            for (int sub_idx = 0; sub_idx < PACK_FACTOR; sub_idx++)
            {
#pragma HLS UNROLL
                int weight_idx = pack_idx * PACK_FACTOR + sub_idx;
                if (weight_idx < TOKEN_DIM)
                {
                    neuron_weights_out[out_group][weight_idx] = unpacked_weights_temp[sub_idx];
                }
            }
        }
    }
}

/**
 * @brief 对一个批次的数据，执行与单个神经元相关的点积计算，并将结果累加。
 *        计算被分为两半以优化时序。
 */
static void mlp1_compute_and_accumulate(
    ap_int<8> neuron_weights[4][TOKEN_DIM],
    ap_int<8> input_buffer[PARALLEL_TOKEN_NUM][TOKEN_DIM],
    hls::vector<int, 4> accumulators[PARALLEL_TOKEN_NUM],
    const int batch_idx)
{
#pragma HLS INLINE // 内联此函数

    // 将权重和输入数据手动划分为两半，用于分步计算
    const int HALF_DIM = TOKEN_DIM / 2;
    ap_int<8> weights_half[2][4][HALF_DIM];
#pragma HLS ARRAY_PARTITION variable = weights_half complete dim = 0
    ap_int<8> inputs_half[2][PARALLEL_TOKEN_NUM][HALF_DIM];
#pragma HLS ARRAY_PARTITION variable = inputs_half complete dim = 0

    // 填充划分后的数组
    for (int group = 0; group < 4; group++) {
#pragma HLS UNROLL
        for (int w_idx = 0; w_idx < HALF_DIM; w_idx++) {
#pragma HLS UNROLL
            weights_half[0][group][w_idx] = neuron_weights[group][w_idx];
            weights_half[1][group][w_idx] = neuron_weights[group][w_idx + HALF_DIM];
        }
    }
    for (int token_idx = 0; token_idx < PARALLEL_TOKEN_NUM; token_idx++) {
#pragma HLS UNROLL
        for (int i_idx = 0; i_idx < HALF_DIM; i_idx++) {
#pragma HLS UNROLL
            inputs_half[0][token_idx][i_idx] = input_buffer[token_idx][i_idx];
            inputs_half[1][token_idx][i_idx] = input_buffer[token_idx][i_idx + HALF_DIM];
        }
    }
    
    // 初始化当前神经元的累加器
    for (int token_idx = 0; token_idx < PARALLEL_TOKEN_NUM; token_idx++) {
#pragma HLS UNROLL
        accumulators[token_idx] = 0;
    }

    // 分两部分执行计算
    for (int part = 0; part < 2; part++) {
#pragma HLS PIPELINE II=1
        for (int token_idx = 0; token_idx < PARALLEL_TOKEN_NUM; token_idx++) {
#pragma HLS UNROLL
            if (batch_idx * PARALLEL_TOKEN_NUM + token_idx >= N_NUM) continue;

            int partial_sum_cache[4];
#pragma HLS ARRAY_PARTITION variable=partial_sum_cache complete dim=1

            dual_dot_product_int8<HALF_DIM>(
                weights_half[part][0], weights_half[part][1],
                inputs_half[part][token_idx],
                partial_sum_cache[0], partial_sum_cache[1]);
            
            dual_dot_product_int8<HALF_DIM>(
                weights_half[part][2], weights_half[part][3],
                inputs_half[part][token_idx],
                partial_sum_cache[2], partial_sum_cache[3]);
            
            // 累加部分和
            for (int k = 0; k < 4; k++) {
#pragma HLS UNROLL
                accumulators[token_idx][k] += partial_sum_cache[k];
            }
        }
    }
}

/**
 * @brief 将计算完成的最终结果写入输出流。
 */
static void mlp1_stream_out_results(
    hls::vector<int, 4> accumulators[PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int, 4>> out_stream[PARALLEL_TOKEN_NUM],
    const int batch_idx)
{
#pragma HLS INLINE // 内联此函数
    for (int token_idx = 0; token_idx < PARALLEL_TOKEN_NUM; token_idx++)
    {
#pragma HLS UNROLL
        if (batch_idx * PARALLEL_TOKEN_NUM + token_idx < N_NUM)
        {
            out_stream[token_idx].write(accumulators[token_idx]);
        }
    }
}


// =================================================================================
//      主函数 MLPv4
// =================================================================================
void mlp1_v4(
    ap_int<72> weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    hls::stream<parallel_t> in_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> in_stream2[PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int, 4>> out_stream[PARALLEL_TOKEN_NUM])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 3

    // 用于处理一个批次数据的本地缓冲区
    ap_int<8> input_buffer[PARALLEL_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = input_buffer complete dim = 1
#pragma HLS ARRAY_PARTITION variable = input_buffer complete dim = 2

    ap_int<8> neuron_weights[4][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = neuron_weights complete dim = 1
#pragma HLS ARRAY_PARTITION variable = neuron_weights complete dim = 2
    
    // 累加器，存储一个神经元与一个批次所有token的计算结果
    hls::vector<int, 4> accumulators[PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = accumulators complete dim = 1

    // 以 PARALLEL_TOKEN_NUM 为批次大小，处理所有 Token
batch_loop:
    for (int batch_idx = 0; batch_idx < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); batch_idx++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)

        // 步骤 1: 加载一批输入数据
        load_input_batch(in_stream1, in_stream2, input_buffer, batch_idx);

        // 步骤 2: 遍历所有输出神经元，为当前批次的数据计算结果
    output_neuron_loop:
        for (int out_neuron_idx = 0; out_neuron_idx < TOKEN_DIM; out_neuron_idx++)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
#pragma HLS PIPELINE II = 2

            // 步骤 2.1: 为当前神经元加载权重
            mlp1_load_and_unpack_weights(out_neuron_idx, weight, neuron_weights);

            // 步骤 2.2: 执行计算和累加
            mlp1_compute_and_accumulate(neuron_weights, input_buffer, accumulators, batch_idx);
            
            // 步骤 2.3: 将最终结果写入输出流
            mlp1_stream_out_results(accumulators, out_stream, batch_idx);
        }
    }
}

/**
 * @brief 核心QGELU函数，使用明确的ap_fixed类型，无typedef。
 */
static inline ap_fixed<32, 10> gelu_core(ap_fixed<32, 10> x)
{
#pragma HLS BIND_STORAGE variable = GELU_DELTA_TABLE type = ROM_1P impl = LUTRAM
#pragma HLS ARRAY_PARTITION variable = GELU_DELTA_TABLE complete
    ap_fixed<32, 10> relu = (x < 0) ? ap_fixed<32, 10>(0) : x;
    ap_fixed<32, 10> x_abs = (x < 0) ? ap_fixed<32, 10>(-x) : x;

    if (x_abs >= GELU_DELTA_TABLE_MAX)
    {
        return relu;
    }

    ap_fixed<32, 10> index_exact = x_abs << 5;
    ap_uint<8> index = index_exact;
    ap_ufixed<22, 0> t = index_exact - index;

    ap_ufixed<22, 0> a = GELU_DELTA_TABLE[index];
    ap_ufixed<22, 0> b = GELU_DELTA_TABLE[index + 1];

    ap_ufixed<22, 0> gelu_delta = a + t * (b - a);

    return relu - gelu_delta;
}

/**
 * @brief 顶层流处理函数，使用明确的类型定义，无typedef和头文件。
 *
 * @param in_stream      输入流向量(4个并行流，数据类型为int)
 * @param out_stream     输出流向量(8个并行流，数据类型为 hls::vector<int8_t, PARALLEL_DIM>)
 * @param scale_gelu_output 用于将最终的ap_fixed<32,10>结果量化为int8的缩放因子
 */
void gelu(
    hls::stream<hls::vector<int, 4>> in_stream[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream2[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream3[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream4[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream5[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream6[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream7[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream8[PARALLEL_TOKEN_NUM],
    const ap_fixed<32, 10> scale_gelu_output,
    const ap_fixed<32, 10> scale_gelu_input

)
{

    const int OUTPUT_BEAT_SIZE = 8 * PARALLEL_DIM;

    int8_t line_buffer[PARALLEL_TOKEN_NUM][OUTPUT_BEAT_SIZE];
#pragma HLS ARRAY_PARTITION variable = line_buffer complete dim = 1
#pragma HLS ARRAY_PARTITION variable = line_buffer complete dim = 2

token_loop:
    for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); i++)
    {

    dim_outer_loop:
        for (int j = 0; j < TOKEN_DIM; j += 1)
        {
#pragma HLS PIPELINE II = 1
            for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
            {
#pragma HLS UNROLL
                if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                    break;
            fill_buffer_loop:
                int in_val_int[4];
                int8_t out_val_i8[4];
#pragma HLS ARRAY_PARTITION variable = in_val_int complete
#pragma HLS ARRAY_PARTITION variable = out_val_i8 complete

                hls::vector<int, 4> in_val_vec = in_stream[token].read();
                in_val_int[0] = in_val_vec[0];
                in_val_int[1] = in_val_vec[1];
                in_val_int[2] = in_val_vec[2];
                in_val_int[3] = in_val_vec[3];

                for (int lane = 0; lane < 4; lane++)
                {
#pragma HLS UNROLL
                    ap_fixed<32, 10> in_val_fm = in_val_int[lane] * scale_gelu_input;
                    ap_fixed<32, 10> out_val_fm = gelu_core(in_val_fm);
                    ap_fixed<32, 10> scaled_val = out_val_fm * scale_gelu_output;
                    ap_int<16> rounded_val = scaled_val.to_ap_int();
                    out_val_i8[lane] = clip_to_int8(rounded_val);
                }

                for (int lane = 0; lane < 4; lane++)
                {
#pragma HLS UNROLL
                    line_buffer[token][j * 4 + lane] = out_val_i8[lane];
                }
            }
        }

    write_output_loop:
        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                break;
            hls::vector<int8_t, PARALLEL_DIM> out_vec1;
            hls::vector<int8_t, PARALLEL_DIM> out_vec2;
            hls::vector<int8_t, PARALLEL_DIM> out_vec3;
            hls::vector<int8_t, PARALLEL_DIM> out_vec4;
            hls::vector<int8_t, PARALLEL_DIM> out_vec5;
            hls::vector<int8_t, PARALLEL_DIM> out_vec6;
            hls::vector<int8_t, PARALLEL_DIM> out_vec7;
            hls::vector<int8_t, PARALLEL_DIM> out_vec8;
            for (int vec_idx = 0; vec_idx < PARALLEL_DIM; ++vec_idx)
            {
#pragma HLS UNROLL
                out_vec1[vec_idx] = line_buffer[token][vec_idx];
                out_vec2[vec_idx] = line_buffer[token][vec_idx + PARALLEL_DIM];
                out_vec3[vec_idx] = line_buffer[token][vec_idx + 2 * PARALLEL_DIM];
                out_vec4[vec_idx] = line_buffer[token][vec_idx + 3 * PARALLEL_DIM];
                out_vec5[vec_idx] = line_buffer[token][vec_idx + 4 * PARALLEL_DIM];
                out_vec6[vec_idx] = line_buffer[token][vec_idx + 5 * PARALLEL_DIM];
                out_vec7[vec_idx] = line_buffer[token][vec_idx + 6 * PARALLEL_DIM];
                out_vec8[vec_idx] = line_buffer[token][vec_idx + 7 * PARALLEL_DIM];
            }
            out_stream1[token].write(out_vec1);
            out_stream2[token].write(out_vec2);
            out_stream3[token].write(out_vec3);
            out_stream4[token].write(out_vec4);
            out_stream5[token].write(out_vec5);
            out_stream6[token].write(out_vec6);
            out_stream7[token].write(out_vec7);
            out_stream8[token].write(out_vec8);
        }
    }
}


/**
 * @brief (MLP2 Pass1) 从8个输入流数组中加载并拼接成一个批次的宽输入向量。
 */
static void mlp2_pass1_load_input_batch(
    hls::stream<parallel_t> s1[PARALLEL_TOKEN_NUM], hls::stream<parallel_t> s2[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> s3[PARALLEL_TOKEN_NUM], hls::stream<parallel_t> s4[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> s5[PARALLEL_TOKEN_NUM], hls::stream<parallel_t> s6[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> s7[PARALLEL_TOKEN_NUM], hls::stream<parallel_t> s8[PARALLEL_TOKEN_NUM],
    ap_int<8> input_buffer[PARALLEL_TOKEN_NUM][4 * TOKEN_DIM])
{
#pragma HLS INLINE
    for (int token_idx = 0; token_idx < PARALLEL_TOKEN_NUM; token_idx++) {
#pragma HLS UNROLL
        parallel_t in_vecs[8];
#pragma HLS ARRAY_PARTITION variable=in_vecs complete
        in_vecs[0] = s1[token_idx].read(); in_vecs[1] = s2[token_idx].read();
        in_vecs[2] = s3[token_idx].read(); in_vecs[3] = s4[token_idx].read();
        in_vecs[4] = s5[token_idx].read(); in_vecs[5] = s6[token_idx].read();
        in_vecs[6] = s7[token_idx].read(); in_vecs[7] = s8[token_idx].read();

        for (int part = 0; part < 8; part++) {
#pragma HLS UNROLL
            for (int k = 0; k < PARALLEL_DIM; k++) {
#pragma HLS UNROLL
                input_buffer[token_idx][part * PARALLEL_DIM + k] = in_vecs[part][k];
            }
        }
    }
}

/**
 * @brief (MLP2 Pass1) 为指定的输出神经元加载并解包其完整的权重向量。
 */
static void mlp2_pass1_load_neuron_weights(
    int out_neuron_idx,
    ap_int<72> global_weights[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    ap_int<8> neuron_weights_out[4 * TOKEN_DIM])
{
#pragma HLS INLINE
    const int PACK_FACTOR = 9;
    ap_int<72> packed_weights_temp;
    int8_t unpacked_weights_temp[PACK_FACTOR];
#pragma HLS ARRAY_PARTITION variable=unpacked_weights_temp complete dim=1

    for (int group = 0; group < 4; group++) {
#pragma HLS UNROLL
        for (int pack_idx = 0; pack_idx < ceildiv(TOKEN_DIM, PACK_FACTOR); pack_idx++) {
#pragma HLS UNROLL
            packed_weights_temp = global_weights[out_neuron_idx][group][pack_idx];
            storage2vector<72, 1, PACK_FACTOR>(&packed_weights_temp, unpacked_weights_temp);

            for (int sub_idx = 0; sub_idx < PACK_FACTOR; sub_idx++) {
#pragma HLS UNROLL
                int weight_idx = pack_idx * PACK_FACTOR + sub_idx;
                if (weight_idx < TOKEN_DIM) {
                    neuron_weights_out[group * TOKEN_DIM + weight_idx] = unpacked_weights_temp[sub_idx];
                }
            }
        }
    }
}

/**
 * @brief (MLP2 Pass1) 对一个批次的数据，计算与单个神经元相关的输出值。
 */
static void mlp2_pass1_compute_neuron_output(
    const ap_int<8> neuron_weights[4 * TOKEN_DIM],
    const ap_int<8> input_buffer[PARALLEL_TOKEN_NUM][4 * TOKEN_DIM],
    int accumulators[PARALLEL_TOKEN_NUM])
{
#pragma HLS INLINE
    for (int t = 0; t < PARALLEL_TOKEN_NUM; t++) {
#pragma HLS UNROLL
        accumulators[t] = 0;
    }

    for (int part = 0; part < 2; part++) {
#pragma HLS PIPELINE II = 1
        const int PART_DIM = 2 * TOKEN_DIM;
        ap_int<8> weight_part[PART_DIM];
#pragma HLS ARRAY_PARTITION variable=weight_part complete

        for (int idx = 0; idx < PART_DIM; idx++) {
#pragma HLS UNROLL
            weight_part[idx] = neuron_weights[part * PART_DIM + idx];
        }

        for (int token_group = 0; token_group < PARALLEL_TOKEN_NUM / 2; token_group++) {
#pragma HLS UNROLL
            ap_int<8> in1_part[PART_DIM], in2_part[PART_DIM];
#pragma HLS ARRAY_PARTITION variable=in1_part complete
#pragma HLS ARRAY_PARTITION variable=in2_part complete
            int token_idx1 = token_group * 2, token_idx2 = token_group * 2 + 1;

            for (int idx = 0; idx < PART_DIM; idx++) {
#pragma HLS UNROLL
                in1_part[idx] = input_buffer[token_idx1][part * PART_DIM + idx];
                in2_part[idx] = input_buffer[token_idx2][part * PART_DIM + idx];
            }

            int sum1, sum2;
            dual_dot_product_int8<PART_DIM>(in1_part, in2_part, weight_part, sum1, sum2);
            accumulators[token_idx1] += sum1;
            accumulators[token_idx2] += sum2;
        }
    }
}

/**
 * @brief (MLP2 Pass1) 将单个神经元的计算结果流式输出。
 */
static void mlp2_pass1_stream_neuron_output(
    const int accumulators[PARALLEL_TOKEN_NUM],
    hls::stream<int> out_stream[PARALLEL_TOKEN_NUM],
    const int batch_idx)
{
#pragma HLS INLINE
    for (int token_idx = 0; token_idx < PARALLEL_TOKEN_NUM; token_idx++) {
#pragma HLS UNROLL
        if (batch_idx * PARALLEL_TOKEN_NUM + token_idx < N_NUM) {
            out_stream[token_idx].write(accumulators[token_idx]);
        }
    }
}

// =================================================================================
//      主函数 MLPv2 Pass1
// =================================================================================
void mlp2_pass1_v4(
    ap_int<72> weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    hls::stream<parallel_t> input_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream3[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream4[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream5[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream6[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream7[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream8[PARALLEL_TOKEN_NUM],
    hls::stream<int> out_stream[PARALLEL_TOKEN_NUM])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 3

    ap_int<8> input_buffer[PARALLEL_TOKEN_NUM][4 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = input_buffer complete dim = 1
#pragma HLS ARRAY_PARTITION variable = input_buffer complete dim = 2

    ap_int<8> neuron_weights[4 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = neuron_weights complete dim = 1

    int accumulators[PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = accumulators complete

batch_loop:
    for (int batch_idx = 0; batch_idx < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); batch_idx++) {
#pragma HLS LOOP_TRIPCOUNT min=ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max=ceildiv(N_NUM, PARALLEL_TOKEN_NUM)

        mlp2_pass1_load_input_batch(
            input_stream1, input_stream2, input_stream3, input_stream4,
            input_stream5, input_stream6, input_stream7, input_stream8,
            input_buffer);

    output_neuron_loop:
        for (int out_neuron_idx = 0; out_neuron_idx < TOKEN_DIM; out_neuron_idx++) {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
#pragma HLS PIPELINE II = 2

            mlp2_pass1_load_neuron_weights(out_neuron_idx, weight, neuron_weights);
            
            mlp2_pass1_compute_neuron_output(neuron_weights, input_buffer, accumulators);
            
            mlp2_pass1_stream_neuron_output(accumulators, out_stream, batch_idx);
        }
    }
}


void mlp2_pass1_v3(
    ap_int<72> weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    hls::stream<parallel_t> input_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream3[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream4[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream5[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream6[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream7[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream8[PARALLEL_TOKEN_NUM],
    hls::stream<int> out_stream[PARALLEL_TOKEN_NUM])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 3

    ap_int<8> in_array[PARALLEL_TOKEN_NUM][4 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 2
    ap_int<8> weight_array[4 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1

    for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)

    load_input:
        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL

            parallel_t input_vec1 = input_stream1[token].read();
            parallel_t input_vec2 = input_stream2[token].read();
            parallel_t input_vec3 = input_stream3[token].read();
            parallel_t input_vec4 = input_stream4[token].read();
            parallel_t input_vec5 = input_stream5[token].read();
            parallel_t input_vec6 = input_stream6[token].read();
            parallel_t input_vec7 = input_stream7[token].read();
            parallel_t input_vec8 = input_stream8[token].read();
            for (int k = 0; k < PARALLEL_DIM; k++)
            {
#pragma HLS UNROLL
                in_array[token][k] = input_vec1[k];
                in_array[token][k + PARALLEL_DIM] = input_vec2[k];
                in_array[token][k + 2 * PARALLEL_DIM] = input_vec3[k];
                in_array[token][k + 3 * PARALLEL_DIM] = input_vec4[k];
                in_array[token][k + 4 * PARALLEL_DIM] = input_vec5[k];
                in_array[token][k + 5 * PARALLEL_DIM] = input_vec6[k];
                in_array[token][k + 6 * PARALLEL_DIM] = input_vec7[k];
                in_array[token][k + 7 * PARALLEL_DIM] = input_vec8[k];
            }
        }
    linear_main_loop:
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
#pragma HLS PIPELINE II = 2

        load_weight:
            for (int t = 0; t < 4; t++)
            {
#pragma HLS UNROLL
                for (int k = 0; k < ceildiv(TOKEN_DIM, 9); k++)
                {
#pragma HLS UNROLL
                    ap_int<72> storage_temp[1];
                    storage_temp[0] = weight[j][t][k];
                    int8_t array_temp[9];
#pragma HLS ARRAY_PARTITION variable = array_temp complete dim = 1
                    storage2vector<72, 1, 9>(storage_temp, array_temp);
                    for (int e = 0; e < 9; e++)
                    {
#pragma HLS UNROLL
                        if (k * 9 + e >= TOKEN_DIM)
                            break;
                        weight_array[t * TOKEN_DIM + k * 9 + e] = array_temp[e];
                    }
                }
            }

            int token_sum_total[PARALLEL_TOKEN_NUM]; // 改为普通数组，避免 hls::vector 限制
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete

            // 初始化累加器
            for (int t = 0; t < PARALLEL_TOKEN_NUM; t++)
            {
#pragma HLS UNROLL
                token_sum_total[t] = 0;
            }

        compute_linear:
            for (int part = 0; part < 2; part++)
            { // 分两次：part=0 (前2*TOKEN_DIM), part=1 (后2*TOKEN_DIM)
#pragma HLS PIPELINE II = 1
                ap_int<8> weight_part[2 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = weight_part complete

                // 提取当前 part 的权重
                for (int idx = 0; idx < 2 * TOKEN_DIM; idx++)
                {
#pragma HLS UNROLL
                    weight_part[idx] = weight_array[part * (2 * TOKEN_DIM) + idx];
                }

                // 对每对 token 计算 dual dot product
                for (int token_group = 0; token_group < PARALLEL_TOKEN_NUM / 2; token_group++)
                {
#pragma HLS UNROLL
                    ap_int<8> in1_part[2 * TOKEN_DIM];
                    ap_int<8> in2_part[2 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in1_part complete
#pragma HLS ARRAY_PARTITION variable = in2_part complete

                    // 提取输入的对应部分
                    for (int idx = 0; idx < 2 * TOKEN_DIM; idx++)
                    {
#pragma HLS UNROLL
                        in1_part[idx] = in_array[token_group][part * (2 * TOKEN_DIM) + idx];
                        in2_part[idx] = in_array[token_group + 1][part * (2 * TOKEN_DIM) + idx];
                    }

                    int sum1, sum2;
                    dual_dot_product_int8<2 * TOKEN_DIM>(
                        in1_part, in2_part,
                        weight_part,
                        sum1, sum2);

                    // 累加到总和
                    token_sum_total[token_group * 2] += sum1;
                    token_sum_total[token_group * 2 + 1] += sum2;
                }
            }
        stream_output:
            for (int t = 0; t < PARALLEL_TOKEN_NUM; t++)
            {
#pragma HLS UNROLL
                if (i * PARALLEL_TOKEN_NUM + t >= N_NUM)
                    break;
                out_stream[t].write(token_sum_total[t]);
            }
        }
    }
}

void mlp2_pass2_v3(hls::stream<int> in_stream[PARALLEL_TOKEN_NUM],
                   hls::stream<parallel_t> out_stream1[PARALLEL_TOKEN_NUM],
                   hls::stream<parallel_t> out_stream2[PARALLEL_TOKEN_NUM],
                   ap_fixed<32, 10> overall_scale)
{

    for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)

        int8_t result[PARALLEL_TOKEN_NUM];
        int in_val[PARALLEL_TOKEN_NUM];
        int requant_val[PARALLEL_TOKEN_NUM];
        int out_array[PARALLEL_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = result complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_val complete dim = 1
#pragma HLS ARRAY_PARTITION variable = requant_val complete dim = 1
#pragma HLS BIND_OP variable = requant_val op = mul impl = dsp latency = 1

        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS PIPELINE II = 1
            for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
            {
#pragma HLS UNROLL
                if (i * PARALLEL_TOKEN_NUM + token > N_NUM)
                    break;
                in_val[token] = in_stream[token].read();
                requant_val[token] = in_val[token] * overall_scale;
                result[token] = clip_to_int8(requant_val[token]);
                out_array[token][j] = result[token];
            }
        }

        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            if (i * PARALLEL_TOKEN_NUM + token > N_NUM)
                break;
            parallel_t out_vec1;
            parallel_t out_vec2;
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                out_vec1[p] = out_array[token][p];
                out_vec2[p] = out_array[token][PARALLEL_DIM + p];
            }
            out_stream1[token].write(out_vec1);
            out_stream2[token].write(out_vec2);
        }
    }
}
void add_shortcut_v3(
    hls::stream<parallel_t> a1_stream[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> a2_stream[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> b1_stream[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> b2_stream[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out1_stream[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out2_stream[PARALLEL_TOKEN_NUM],
    ap_fixed<32, 10> a_overall_scale,
    ap_fixed<32, 10> b_overall_scale)
{
    int8_t a_cache_array[PARALLEL_TOKEN_NUM][TOKEN_DIM];
    int8_t b_cache_array[PARALLEL_TOKEN_NUM][TOKEN_DIM];
    int8_t result[PARALLEL_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = result complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result complete dim = 2
#pragma HLS ARRAY_PARTITION variable = a_cache_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = a_cache_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = b_cache_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = b_cache_array complete dim = 2
    for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)

    load_input:
        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                break;
            parallel_t a1 = a1_stream[token].read();
            parallel_t a2 = a2_stream[token].read();
            parallel_t b1 = b1_stream[token].read();
            parallel_t b2 = b2_stream[token].read();
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                a_cache_array[token][p] = a1[p];
                b_cache_array[token][p] = b1[p];
                a_cache_array[token][p + PARALLEL_DIM] = a2[p];
                b_cache_array[token][p + PARALLEL_DIM] = b2[p];
            }
        }

        for (int i = 0; i < TOKEN_DIM; i++)
        {
#pragma HLS PIPELINE II = 1
            for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
            {
                if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                    break;
                int requant_val =
                    a_cache_array[token][i] * a_overall_scale +
                    b_cache_array[token][i] * b_overall_scale;
                result[token][i] = clip_to_int8(requant_val);
            }
        }

        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            if (i * PARALLEL_TOKEN_NUM + token >= N_NUM)
                break;
            parallel_t out_vec1, out_vec2;
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                out_vec1[p] = result[token][p];
                out_vec2[p] = result[token][p + PARALLEL_DIM];
            }
            out1_stream[token].write(out_vec1);
            out2_stream[token].write(out_vec2);
        }
    }
}

void Q_Kt_nxn_pass1_v3(
    // Q, K 输入流
    hls::stream<parallel_t> q_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> q_stream2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> k_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> k_stream2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int, NUM_HEADS>> out_stream[ATTN_PARALLEL_TOKEN_NUM])
{
    // DATAFLOW pragma应放在调用此函数的更高层级函数中。

    // --- K矩阵的片上缓存 (URAM) ---
    static storage_uram_t k_matrix_cache[N_NUM][2];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 3
    // =================================================================================
    // 阶段 1: 填充K矩阵缓存 (逻辑不变)
    // =================================================================================
load_k_matrix_cache:
    for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)
#pragma HLS PIPELINE II = 1
        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            parallel_t temp_vec1 = k_stream1[token].read();
            parallel_t temp_vec2 = k_stream2[token].read();
            storage_uram_t temp_storage1;
            storage_uram_t temp_storage2;
            vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec1, temp_storage1);
            vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec2, temp_storage2);
            k_matrix_cache[i + token][0] = temp_storage1;
            k_matrix_cache[i + token][1] = temp_storage2;
        }
    }

    // =================================================================================
    // 阶段 2: 流式处理Q，并与缓存的K计算
    // =================================================================================
query_loop:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // --- 步骤 2.1: 流式读取一个Q向量到本地缓存 ---
        ap_int<8> q_token[ATTN_PARALLEL_TOKEN_NUM][NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 2
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 3
    load_q:
        for (int token = 0; token < ATTN_PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            parallel_t q_vec1 = q_stream1[token].read();
            parallel_t q_vec2 = q_stream2[token].read();
            ap_int<8> q_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 1
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                q_array[p] = q_vec1[p];
                q_array[p + PARALLEL_DIM] = q_vec2[p];
            }
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; d++)
                {
#pragma HLS UNROLL
                    q_token[token][h][d] = q_array[h * HEAD_DIM + d];
                }
            }
        }

    key_loop:
        for (int j = 0; j < N_NUM; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
#pragma HLS PIPELINE II = 1
            // 2.3.1: 初始化当前(Q,K)对的累加器
            int32_t dot_prod_total[NUM_HEADS];
#pragma HLS ARRAY_PARTITION variable = dot_prod_total complete dim = 1

        init_accumulators:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                dot_prod_total[h] = 0;
            }

            ap_int<8> k_token[NUM_HEADS][HEAD_DIM];
            ap_int<8> k_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_token complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_token complete dim = 2
        load_k:

            storage_uram_t k_chunk_uram1 = k_matrix_cache[j][0];
            storage_uram_t k_chunk_uram2 = k_matrix_cache[j][1];
            parallel_t k_chunk1;
            parallel_t k_chunk2;
            storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_chunk_uram1, k_chunk1);
            storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_chunk_uram2, k_chunk2);
            for (int t = 0; t < PARALLEL_DIM; t++)
            {
#pragma HLS UNROLL
                k_array[t] = k_chunk1[t];
                k_array[t + PARALLEL_DIM] = k_chunk2[t];
            }
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; d++)
                {
#pragma HLS UNROLL
                    k_token[h][d] = k_array[h * HEAD_DIM + d];
                }
            }
        compute_dot_product:
            for (int token_group = 0; token_group < ATTN_PARALLEL_TOKEN_NUM / 2; token_group++)
            {
#pragma HLS UNROLL
                hls::vector<int, NUM_HEADS> token_sum_total[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 1
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 2

            compute_linear:
                if (i * ATTN_PARALLEL_TOKEN_NUM + token_group * 2 >= N_NUM)
                {
                    break;
                }
                else if (i * ATTN_PARALLEL_TOKEN_NUM + token_group * 2 + 1 >= N_NUM)
                {
                    for (int h = 0; h < NUM_HEADS; h++)
                    {
#pragma HLS UNROLL
                        ap_int<8> q_array_zero[HEAD_DIM];
                        int token_sum_zero;
#pragma HLS ARRAY_PARTITION variable = q_array_zero complete dim = 1
                        for (int z = 0; z < HEAD_DIM; z++)
                        {
#pragma HLS UNROLL
                            q_array_zero[z] = 0;
                        }
                        int temp_sum;
                        dual_dot_product_int8<HEAD_DIM>(
                            q_token[token_group][h], q_array_zero,
                            k_token[h],
                            temp_sum, token_sum_zero);
                        token_sum_total[token_group * 2][h] = temp_sum;
                    }
                }
                else
                {
                    int temp_sum1, temp_sum2;
                    for (int h = 0; h < NUM_HEADS; h++)
                    {
#pragma HLS UNROLL
                        dual_dot_product_int8<HEAD_DIM>(
                            q_token[token_group][h], q_token[token_group + 1][h],
                            k_token[h],
                            temp_sum1, temp_sum2);
                        token_sum_total[token_group * 2][h] = temp_sum1;
                        token_sum_total[token_group * 2 + 1][h] = temp_sum2;
                    }
                }

                for (int t = 0; t < ATTN_PARALLEL_TOKEN_NUM; t++)
                {
#pragma HLS UNROLL
                    if (i * ATTN_PARALLEL_TOKEN_NUM + t >= N_NUM)
                        break;
                    out_stream[t].write(token_sum_total[t]);
                }
            }
        }
    }
}
void Q_Kt_nxn_pass2_v3(
    float q_scale, float k_scale, float out_scale, float attn_scale,
    hls::stream<hls::vector<int, NUM_HEADS>> in_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> out_stream[ATTN_PARALLEL_TOKEN_NUM])
{
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 10> overall_scale_fixed = overall_scale;
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)
    key_loop:
        for (int j = 0; j < N_NUM; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
#pragma HLS PIPELINE II = 1
            for (int token = 0; token < ATTN_PARALLEL_TOKEN_NUM; token++)
            {
#pragma HLS UNROLL
                if (i * ATTN_PARALLEL_TOKEN_NUM + token >= N_NUM)
                    break;
                hls::vector<int, NUM_HEADS> qkt_vec_in = in_stream[token].read();
                hls::vector<int8_t, NUM_HEADS> qkt_vec_out;
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    int dot_prod_corrected = qkt_vec_in[h];
                    qkt_vec_out[h] = dot_prod_corrected * overall_scale_fixed;
                }
                out_stream[token].write(qkt_vec_out);
            }
        }
    }
}
void Q_Kt_nxr_pass1_v3(
    // Q, K 输入流
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> q_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> q_stream2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> &k_stream1,
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> &k_stream2,
    hls::stream<hls::vector<int, NUM_HEADS>> out_stream[ATTN_PARALLEL_TOKEN_NUM * 2])
{
    // DATAFLOW pragma应放在调用此函数的更高层级函数中。

    // --- K矩阵的片上缓存 (URAM) ---
    hls::vector<ap_int<72>, ceildiv(TOKEN_DIM, 18)> k_matrix_cache[R_NUM];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache cyclic factor = 2 dim = 1

    // =================================================================================
    // 阶段 1: 填充K矩阵缓存 (逻辑不变)
    // =================================================================================
load_k_matrix_cache:
    for (int i = 0; i < R_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM
#pragma HLS PIPELINE II = 1
        hls::vector<ap_int<4>, PARALLEL_DIM> temp_vec1 = k_stream1.read();
        hls::vector<ap_int<4>, PARALLEL_DIM> temp_vec2 = k_stream2.read();
        hls::vector<ap_int<4>, TOKEN_DIM> temp_vec_full;
        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            temp_vec_full[p] = temp_vec1[p];
            temp_vec_full[p + PARALLEL_DIM] = temp_vec2[p];
        }
        hls::vector<ap_int<72>, ceildiv(TOKEN_DIM, 18)> temp_storage;
        vector2storage<72, ceildiv(TOKEN_DIM, 18), TOKEN_DIM, 4>(temp_vec_full, temp_storage);
        k_matrix_cache[i] = temp_storage;
    }

    // =================================================================================
    // 阶段 2: 流式处理Q，并与缓存的K计算
    // =================================================================================
query_loop:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // --- 步骤 2.1: 流式读取一个Q向量到本地缓存 ---
        ap_int<4> q_token[ATTN_PARALLEL_TOKEN_NUM][NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 2
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 3
    load_q:
        for (int token = 0; token < ATTN_PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            if (i * ATTN_PARALLEL_TOKEN_NUM + token >= R_NUM)
                break;
            hls::vector<ap_int<4>, PARALLEL_DIM> q_vec1 = q_stream1[token].read();
            hls::vector<ap_int<4>, PARALLEL_DIM> q_vec2 = q_stream2[token].read();
            ap_int<8> q_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 1
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                q_array[p] = q_vec1[p];
                q_array[p + PARALLEL_DIM] = q_vec2[p];
            }
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; d++)
                {
#pragma HLS UNROLL
                    q_token[token][h][d] = q_array[h * HEAD_DIM + d];
                }
            }
        }

    key_loop:
        for (int j = 0; j < ceildiv(R_NUM, 2); ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(R_NUM, 2) max = ceildiv(R_NUM, 2)
#pragma HLS PIPELINE II = 1

            ap_int<4> k_token[2][NUM_HEADS][HEAD_DIM];
            ap_int<4> k_array[2][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_token complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_token complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_token complete dim = 3
        load_k:

            hls::vector<ap_int<72>, ceildiv(TOKEN_DIM, 18)> k_chunk_uram1 =
                k_matrix_cache[j * 2];
            hls::vector<ap_int<72>, ceildiv(TOKEN_DIM, 18)> k_chunk_uram2 =
                k_matrix_cache[j * 2 + 1];

            hls::vector<ap_int<4>, TOKEN_DIM> k_chunk1;
            hls::vector<ap_int<4>, TOKEN_DIM> k_chunk2;
            storage2vector<72, ceildiv(TOKEN_DIM, 18), TOKEN_DIM, 4>(k_chunk_uram1, k_chunk1);
            storage2vector<72, ceildiv(TOKEN_DIM, 18), TOKEN_DIM, 4>(k_chunk_uram2, k_chunk2);
        storage_to_array:
            for (int t = 0; t < TOKEN_DIM; t++)
            {
#pragma HLS UNROLL
                k_array[0][t] = k_chunk1[t];
                k_array[1][t] = k_chunk2[t];
            }

            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; d++)
                {
#pragma HLS UNROLL
                    k_token[0][h][d] = k_array[0][h * HEAD_DIM + d];
                    k_token[1][h][d] = k_array[1][h * HEAD_DIM + d];
                }
            }

        compute_dot_product:
            for (int token_group = 0; token_group < ATTN_PARALLEL_TOKEN_NUM / 2; token_group++)
            {
#pragma HLS UNROLL
                hls::vector<int, NUM_HEADS> token_sum_total[ATTN_PARALLEL_TOKEN_NUM][2];
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 1
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 2
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 3

            compute_linear:
                if (i * ATTN_PARALLEL_TOKEN_NUM + token_group * 2 >= R_NUM)
                {
                    break;
                }
                else if (i * ATTN_PARALLEL_TOKEN_NUM + token_group * 2 + 1 >= R_NUM)
                {
                    for (int h = 0; h < NUM_HEADS; h++)
                    {
#pragma HLS UNROLL
                        ap_int<4> q_array_zero[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_array_zero complete dim = 1
                        for (int z = 0; z < HEAD_DIM; z++)
                        {
#pragma HLS UNROLL
                            q_array_zero[z] = 0;
                        }
                        int temp_sum1;
                        int temp_sum2;
                        int temp_sum3;
                        int temp_sum4;

                        quad_dot_product_int4<HEAD_DIM>(
                            q_token[0][h], q_array_zero,
                            k_token[0][h], k_token[1][h],
                            temp_sum1, temp_sum2,
                            temp_sum3, temp_sum4);
                        token_sum_total[token_group * 2][0][h] = temp_sum1;
                        token_sum_total[token_group * 2][1][h] = temp_sum2;
                    }
                }
                else
                {

                    for (int h = 0; h < NUM_HEADS; h++)
                    {
#pragma HLS UNROLL
                        int temp_sum1;
                        int temp_sum2;
                        int temp_sum3;
                        int temp_sum4;

                        quad_dot_product_int4<HEAD_DIM>(
                            q_token[0][h], q_token[1][h],
                            k_token[0][h], k_token[1][h],
                            temp_sum1, temp_sum2,
                            temp_sum3, temp_sum4);
                        token_sum_total[token_group * 2][0][h] = temp_sum1;
                        token_sum_total[token_group * 2][1][h] = temp_sum2;
                        token_sum_total[token_group * 2 + 1][0][h] = temp_sum3;
                        token_sum_total[token_group * 2 + 1][1][h] = temp_sum4;
                    }
                }

                for (int t = 0; t < ATTN_PARALLEL_TOKEN_NUM; t++)
                {
#pragma HLS UNROLL
                    for (int w = 0; w < 2; w++)
                    {
#pragma HLS UNROLL
                        if (i * ATTN_PARALLEL_TOKEN_NUM + t >= N_NUM)
                            break;
                        out_stream[t * 2 + w].write(token_sum_total[t][w]);
                    }
                }
            }
        }
    }
}
void Q_Kt_nxr_pass2_v3(
    float q_scale, float k_scale, float out_scale, float attn_scale,
    hls::stream<hls::vector<int, NUM_HEADS>> in_stream[ATTN_PARALLEL_TOKEN_NUM * 2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> out_stream[ATTN_PARALLEL_TOKEN_NUM])
{
#pragma HLS INTERFACE ap_fifo port = in_stream
#pragma HLS INTERFACE ap_fifo port = out_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control

    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 10> overall_scale_fixed = overall_scale;

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

    // 内层循环匹配上游模块的 key_loop 结构，迭代 ceildiv(R_NUM, 2) 次
    key_loop_paired:
        for (int j = 0; j < ceildiv(R_NUM, 2); ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(R_NUM, 2) max = ceildiv(R_NUM, 2)
            // 关键修正: 将II明确设置为2，因为我们需要2个周期来处理一对数据
#pragma HLS PIPELINE II = 2

            for (int token = 0; token < ATTN_PARALLEL_TOKEN_NUM; token++)
            {
#pragma HLS UNROLL
                if (i * ATTN_PARALLEL_TOKEN_NUM + token >= N_NUM)
                    continue;

                // --- 时钟周期 1: 处理第一路数据 (对应 K_2j) ---
                hls::vector<int, NUM_HEADS> qkt_vec_in1 = in_stream[token * 2].read();
                hls::vector<int8_t, NUM_HEADS> qkt_vec_out1;
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    ap_fixed<42, 20> temp = (ap_fixed<42, 20>)qkt_vec_in1[h] * overall_scale_fixed;
                    qkt_vec_out1[h] = temp;
                }
                out_stream[token].write(qkt_vec_out1);

                // --- 时钟周期 2: 处理第二路数据 (对应 K_2j+1) ---
                if (j * 2 + 1 < R_NUM)
                {
                    hls::vector<int, NUM_HEADS> qkt_vec_in2 = in_stream[token * 2 + 1].read();
                    hls::vector<int8_t, NUM_HEADS> qkt_vec_out2;
                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        ap_fixed<42, 20> temp = (ap_fixed<42, 20>)qkt_vec_in2[h] * overall_scale_fixed;
                        qkt_vec_out2[h] = temp;
                    }
                    out_stream[token].write(qkt_vec_out2);
                }
            }
        }
    }
}


void relative_position_embedding_nxn_v3(
    hls::stream<parallel_t> q_stream_n1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> q_stream_n2[ATTN_PARALLEL_TOKEN_NUM],
    const int keep_indices_onchip[N_NUM],
    const axi_bus_t *y_relative_gmem,
    const axi_bus_t *x_relative_gmem,
    hls::stream<int> bias_stream_n[ATTN_PARALLEL_TOKEN_NUM])
{
#pragma HLS INTERFACE m_axi port = y_relative_gmem offset = slave bundle = gmem0 depth = 296352
#pragma HLS INTERFACE m_axi port = x_relative_gmem offset = slave bundle = gmem1 depth = 296352
#pragma HLS ARRAY_PARTITION variable = keep_indices_onchip complete dim = 1

    static constexpr int RELATIVE_ARRAY_SIZE = ceildiv(HEAD_DIM, 9);
    // 使用URAM存储打包后的相对位置编码 (与原版相同)
    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> y_relative_uram[H][H];
#pragma HLS BIND_STORAGE variable = y_relative_uram type = RAM_T2P impl = BRAM

    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> x_relative_uram[W][W];
#pragma HLS BIND_STORAGE variable = x_relative_uram type = RAM_T2P impl = BRAM

LOAD_Y_REL:
    for (int i = 0; i < H; ++i)
    {
        for (int j = 0; j < H; ++j)
        {
#pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
#pragma HLS LOOP_FLATTEN
            hls::vector<int8_t, HEAD_DIM> temp_y_vec;
            // 每次AXI读取ELEMENT_PER_AXI个字节，循环直到读满一个HEAD_DIM向量
            for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k)
            {
#pragma HLS PIPELINE II = 1
                constexpr int head_axi = (HEAD_DIM / ELEMENT_PER_AXI);
                int axi_addr = (i * H + j) * head_axi + k;
                axi_bus_t axi_word = y_relative_gmem[axi_addr];
                for (int l = 0; l < ELEMENT_PER_AXI; ++l)
                {
#pragma HLS UNROLL
                    temp_y_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
                }
            }
            // 将读取的字节向量打包成URAM格式
            vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_y_vec, y_relative_uram[i][j]);
        }
    }

LOAD_X_REL:
    for (int i = 0; i < W; ++i)
    {
        for (int j = 0; j < W; ++j)
        {
#pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
#pragma HLS LOOP_FLATTEN
            hls::vector<int8_t, HEAD_DIM> temp_x_vec;
            for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k)
            {
#pragma HLS PIPELINE II = 1
                constexpr int head_axi = (HEAD_DIM / ELEMENT_PER_AXI);
                int axi_addr = (i * W + j) * head_axi + k;
                axi_bus_t axi_word = x_relative_gmem[axi_addr];
                for (int l = 0; l < ELEMENT_PER_AXI; ++l)
                {
#pragma HLS UNROLL
                    temp_x_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
                }
            }
            vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_x_vec, x_relative_uram[i][j]);
        }
    }

    // --- 并行处理Q向量 ---
LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // 步骤 1: 缓存 ATTN_PARALLEL_TOKEN_NUM 个 Q 向量
        ap_int<8> q_buffer[ATTN_PARALLEL_TOKEN_NUM][NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_buffer complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_buffer complete dim = 2
#pragma HLS ARRAY_PARTITION variable = q_buffer complete dim = 3

    LOAD_Q_GROUP:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            // 如果当前token超出范围，则不读取，q_buffer中将是无效数据，但后续计算会跳过
            if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx >= N_NUM)
                continue;
            parallel_t q_half1 = q_stream_n1[token_idx].read();
            parallel_t q_half2 = q_stream_n2[token_idx].read();

            // 重构Q向量，与Q_Kt_nxn_pass1_v3中的逻辑类似
            for (int p = 0; p < PARALLEL_DIM; ++p)
            {
#pragma HLS UNROLL
                q_buffer[token_idx][p / HEAD_DIM][p % HEAD_DIM] = q_half1[p];
                int global_dim_idx = p + PARALLEL_DIM;
                q_buffer[token_idx][global_dim_idx / HEAD_DIM][global_dim_idx % HEAD_DIM] = q_half2[p];
            }
        }

        // 步骤 2: 遍历所有Key，为缓存的Q组计算RPE
    LOOP_ALL_KEYS:
        for (int j = 0; j < ceildiv(N_NUM, 2); ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

            const int k_global_idx1 = keep_indices_onchip[j];
            const int k_global_idx2 = keep_indices_onchip[j + 1];
            int h_k[2];
            int w_k[2];
#pragma HLS ARRAY_PARTITION variable = h_k complete dim = 1
#pragma HLS ARRAY_PARTITION variable = w_k complete dim = 1
            h_k[0] = k_global_idx1 / W;
            w_k[0] = k_global_idx1 % W;
            h_k[1] = k_global_idx2 / W;
            w_k[1] = k_global_idx2 % W;

        LOOP_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL

                int current_q_idx = i * ATTN_PARALLEL_TOKEN_NUM + token_idx;
                if (current_q_idx >= N_NUM)
                    continue; // 处理边界情况

                const int q_global_idx = keep_indices_onchip[current_q_idx];
                const int h_q = q_global_idx / W;
                const int w_q = q_global_idx % W;

                // --- 从URAM中解包RPE数据 ---
                hls::vector<int8_t, HEAD_DIM> y_rel_vec, x_rel_vec;
                storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(y_relative_uram[h_q][h_k[token_idx]], y_rel_vec);
                storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(x_relative_uram[w_q][w_k[token_idx]], x_rel_vec);

                ap_int<8> y_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = y_rel_unpacked complete
                ap_int<8> x_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = x_rel_unpacked complete
                for (int d = 0; d < HEAD_DIM; ++d)
                {
#pragma HLS UNROLL
                    y_rel_unpacked[d] = y_rel_vec[d];
                    x_rel_unpacked[d] = x_rel_vec[d];
                }

                int total_bias = 0;
            LOOP_HEADS_N:
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    int y_bias, x_bias;
                    dual_dot_product_int8<HEAD_DIM>(
                        y_rel_unpacked,         // in1
                        x_rel_unpacked,         // in2
                        q_buffer[token_idx][h], // common
                        y_bias,                 // sum1
                        x_bias                  // sum2
                    );
                    total_bias += (y_bias + x_bias);
                }
                bias_stream_n[token_idx].write(total_bias);
            }
        }
    }
}

void relative_position_embedding_add_n(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> qkt_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<int> bias_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> output_stream[ATTN_PARALLEL_TOKEN_NUM],
    const float S_qkt,
    const float S_bias)
{

    // --- 量化核心逻辑 (与原版相同，只计算一次) ---
    const float S_out = (S_qkt > S_bias) ? S_qkt : S_bias;
    const float inv_S_out = 1.0f / S_out;

LOOP_ADD_BIAS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

    PROCESS_PARALLEL_TOKENS:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            // 1. 从各自的并行输入流读取数据
            hls::vector<int8_t, NUM_HEADS> qkt_vec = qkt_stream[token_idx].read();
            int bias_val = bias_stream[token_idx].read();

            hls::vector<int8_t, NUM_HEADS> output_vec;
#pragma HLS ARRAY_PARTITION variable = output_vec complete

        LOOP_HEADS:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                // 2. 反量化到浮点数
                float qkt_float = (float)qkt_vec[h] * S_qkt;
                float bias_float = (float)bias_val * S_bias;

                // 3. 执行加法
                float sum_float = qkt_float + bias_float;

                // 4. 使用新的尺度 S_out 进行再量化
                float requantized_float = sum_float * inv_S_out;

                // 5. 四舍五入并裁剪到 int8 范围
                int32_t rounded_val = roundf(requantized_float);
                output_vec[h] = clip_to_int8(rounded_val);
            }

            // 6. 将结果写入到各自的并行输出流
            output_stream[token_idx].write(output_vec);
        }
    }
}

void relative_position_embedding_add_r(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> qkt_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<int> bias_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> output_stream[ATTN_PARALLEL_TOKEN_NUM],
    const float S_qkt,
    const float S_bias)
{

    // --- 量化核心逻辑 (与原版相同，只计算一次) ---
    const float S_out = (S_qkt > S_bias) ? S_qkt : S_bias;
    const float inv_S_out = 1.0f / S_out;

LOOP_ADD_BIAS:
    for (int i = 0; i < ceildiv(R_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(R_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(R_NUM, ATTN_PARALLEL_TOKEN_NUM)

    PROCESS_PARALLEL_TOKENS:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            // 1. 从各自的并行输入流读取数据
            hls::vector<int8_t, NUM_HEADS> qkt_vec = qkt_stream[token_idx].read();
            int bias_val = bias_stream[token_idx].read();

            hls::vector<int8_t, NUM_HEADS> output_vec;
#pragma HLS ARRAY_PARTITION variable = output_vec complete

        LOOP_HEADS:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                // 2. 反量化到浮点数
                float qkt_float = (float)qkt_vec[h] * S_qkt;
                float bias_float = (float)bias_val * S_bias;

                // 3. 执行加法
                float sum_float = qkt_float + bias_float;

                // 4. 使用新的尺度 S_out 进行再量化
                float requantized_float = sum_float * inv_S_out;

                // 5. 四舍五入并裁剪到 int8 范围
                int32_t rounded_val = roundf(requantized_float);
                output_vec[h] = clip_to_int8(rounded_val);
            }

            // 6. 将结果写入到各自的并行输出流
            output_stream[token_idx].write(output_vec);
        }
    }
}



void relative_position_embedding_nxr_v3(
    hls::stream<parallel_t> q_stream_n1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> q_stream_n2[ATTN_PARALLEL_TOKEN_NUM],
    const int non_keep_indices_onchip[N_NUM],
    const axi_bus_t *y_relative_gmem,
    const axi_bus_t *x_relative_gmem,
    hls::stream<int> bias_stream_r[ATTN_PARALLEL_TOKEN_NUM])
{
#pragma HLS INTERFACE m_axi port = y_relative_gmem offset = slave bundle = gmem0 depth = 296352
#pragma HLS INTERFACE m_axi port = x_relative_gmem offset = slave bundle = gmem1 depth = 296352
#pragma HLS ARRAY_PARTITION variable = non_keep_indices_onchip complete dim = 1

    static constexpr int RELATIVE_ARRAY_SIZE = ceildiv(HEAD_DIM, 9);
    // 使用URAM(BRAM)存储打包后的相对位置编码
    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> y_relative_uram[H][H];
#pragma HLS BIND_STORAGE variable = y_relative_uram type = RAM_T2P impl = BRAM

    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> x_relative_uram[W][W];
#pragma HLS BIND_STORAGE variable = x_relative_uram type = RAM_T2P impl = BRAM

LOAD_Y_REL:
    for (int i = 0; i < H; ++i)
    {
        for (int j = 0; j < H; ++j)
        {
#pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
#pragma HLS LOOP_FLATTEN
            hls::vector<int8_t, HEAD_DIM> temp_y_vec;
            // 每次AXI读取ELEMENT_PER_AXI个字节，循环直到读满一个HEAD_DIM向量
            for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k)
            {
#pragma HLS PIPELINE II = 1
                constexpr int head_axi = (HEAD_DIM / ELEMENT_PER_AXI);
                int axi_addr = (i * H + j) * head_axi + k;
                axi_bus_t axi_word = y_relative_gmem[axi_addr];
                for (int l = 0; l < ELEMENT_PER_AXI; ++l)
                {
#pragma HLS UNROLL
                    temp_y_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
                }
            }
            // 将读取的字节向量打包成URAM格式
            vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_y_vec, y_relative_uram[i][j]);
        }
    }

LOAD_X_REL:
    for (int i = 0; i < W; ++i)
    {
        for (int j = 0; j < W; ++j)
        {
#pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
#pragma HLS LOOP_FLATTEN
            hls::vector<int8_t, HEAD_DIM> temp_x_vec;
            for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k)
            {
#pragma HLS PIPELINE II = 1
                constexpr int head_axi = (HEAD_DIM / ELEMENT_PER_AXI);
                int axi_addr = (i * W + j) * head_axi + k;
                axi_bus_t axi_word = x_relative_gmem[axi_addr];
                for (int l = 0; l < ELEMENT_PER_AXI; ++l)
                {
#pragma HLS UNROLL
                    temp_x_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
                }
            }
            vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_x_vec, x_relative_uram[i][j]);
        }
    }

    // --- 并行处理Q向量 ---
LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // 步骤 1: 缓存 ATTN_PARALLEL_TOKEN_NUM 个 Q 向量
        ap_int<8> q_buffer[ATTN_PARALLEL_TOKEN_NUM][NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_buffer complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_buffer complete dim = 2
#pragma HLS ARRAY_PARTITION variable = q_buffer complete dim = 3

    LOAD_Q_GROUP:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            // 如果当前token超出范围，则不读取，q_buffer中将是无效数据，但后续计算会跳过
            if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx >= N_NUM)
                continue;
            parallel_t q_half1 = q_stream_n1[token_idx].read();
            parallel_t q_half2 = q_stream_n2[token_idx].read();

            // 重构Q向量，与Q_Kt_nxn_pass1_v3中的逻辑类似
            for (int p = 0; p < PARALLEL_DIM; ++p)
            {
#pragma HLS UNROLL
                q_buffer[token_idx][p / HEAD_DIM][p % HEAD_DIM] = q_half1[p];
                int global_dim_idx = p + PARALLEL_DIM;
                q_buffer[token_idx][global_dim_idx / HEAD_DIM][global_dim_idx % HEAD_DIM] = q_half2[p];
            }
        }

        // 步骤 2: 遍历所有Key，为缓存的Q组计算RPE
    LOOP_ALL_KEYS:
        for (int j = 0; j < ceildiv(R_NUM, 2); ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(R_NUM, 2) max = ceildiv(R_NUM, 2)

            const int k_global_idx1 = non_keep_indices_onchip[j];
            const int k_global_idx2 = non_keep_indices_onchip[j + 1];
            int h_k[2];
            int w_k[2];
#pragma HLS ARRAY_PARTITION variable = h_k complete dim = 1
#pragma HLS ARRAY_PARTITION variable = w_k complete dim = 1
            h_k[0] = k_global_idx1 / W;
            w_k[0] = k_global_idx1 % W;
            h_k[1] = k_global_idx2 / W;
            w_k[1] = k_global_idx2 % W;

        LOOP_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL

                int current_q_idx = i * ATTN_PARALLEL_TOKEN_NUM + token_idx;
                if (current_q_idx >= N_NUM)
                    continue; // 处理边界情况

                const int q_global_idx = non_keep_indices_onchip[current_q_idx];
                const int h_q = q_global_idx / W;
                const int w_q = q_global_idx % W;

                // --- 从URAM中解包RPE数据 ---
                hls::vector<int8_t, HEAD_DIM> y_rel_vec, x_rel_vec;
                storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(y_relative_uram[h_q][h_k[token_idx]], y_rel_vec);
                storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(x_relative_uram[w_q][w_k[token_idx]], x_rel_vec);

                ap_int<8> y_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = y_rel_unpacked complete
                ap_int<8> x_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = x_rel_unpacked complete
                for (int d = 0; d < HEAD_DIM; ++d)
                {
#pragma HLS UNROLL
                    y_rel_unpacked[d] = y_rel_vec[d];
                    x_rel_unpacked[d] = x_rel_vec[d];
                }

                int total_bias = 0;
            LOOP_HEADS_N:
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    int y_bias, x_bias;
                    dual_dot_product_int8<HEAD_DIM>(
                        y_rel_unpacked,         // in1
                        x_rel_unpacked,         // in2
                        q_buffer[token_idx][h], // common
                        y_bias,                 // sum1
                        x_bias                  // sum2
                    );
                    total_bias += (y_bias + x_bias);
                }
                bias_stream_r[token_idx].write(total_bias);
            }
        }
    }
}

void softmax_pass1_nxn_v3(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_out[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[ATTN_PARALLEL_TOKEN_NUM])
{

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // 为并行处理的每一行都创建一个row_max向量
        hls::vector<int8_t, NUM_HEADS> row_max[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

    // 初始化所有row_max向量为int8的最小值
    INIT_ROW_MAX:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                row_max[token_idx][h] = -128; // SCHAR_MIN
            }
        }

    // 遍历一行中的所有元素 (即所有 key)
    LOOP_KEYS:
        for (int j = 0; j < N_NUM; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

        // 并行处理 ATTN_PARALLEL_TOKEN_NUM 个 token
        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL
                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();

                // 2. 将数据直接透传到输出流，供下一阶段使用
                attn_scores_out[token_idx].write(in_vec);

                // 3. 更新当前行的最大值
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL

                    if (in_vec[h] > row_max[token_idx][h])
                    {
                        row_max[token_idx][h] = in_vec[h];
                    }
                }
            }
        }

    // 当一行的所有元素都处理完毕后，将最终的row_max写入输出流
    WRITE_ROW_MAX:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            row_max_stream[token_idx].write(row_max[token_idx]);
        }
    }
}
void softmax_merge_max(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream_n[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream_r[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream_global1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream_global2[ATTN_PARALLEL_TOKEN_NUM])
{
LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // 为并行处理的每一行都创建一个row_max向量
        hls::vector<int8_t, NUM_HEADS> row_max[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            hls::vector<int8_t, NUM_HEADS> row_max_vec_n = row_max_stream_n[token_idx].read();
            hls::vector<int8_t, NUM_HEADS> row_max_vec_r = row_max_stream_r[token_idx].read();
            hls::vector<int8_t, NUM_HEADS> row_max_global;
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                if (row_max_vec_n[h] > row_max_vec_r[h])
                {
                    row_max_global[h] = row_max_vec_n[h];
                }
                else
                {
                    row_max_global[h] = row_max_vec_r[h];
                }
            }
            row_max_stream_global1[token_idx].write(row_max_global);
            row_max_stream_global2[token_idx].write(row_max_global);
        }
    }
}

void softmax_pass1_nxr_v3(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_out[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[ATTN_PARALLEL_TOKEN_NUM])
{

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // 为并行处理的每一行都创建一个row_max向量
        hls::vector<int8_t, NUM_HEADS> row_max[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

    // 初始化所有row_max向量为int8的最小值
    INIT_ROW_MAX:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                row_max[token_idx][h] = -128; // SCHAR_MIN
            }
        }

    // 遍历一行中的所有元素 (即所有 key)
    LOOP_KEYS:
        for (int j = 0; j < R_NUM; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM

        // 并行处理 ATTN_PARALLEL_TOKEN_NUM 个 token
        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL

                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();
                if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx >= R_NUM)
                    continue; // 处理边界情况
                // 2. 将数据直接透传到输出流，供下一阶段使用
                attn_scores_out[token_idx].write(in_vec);

                // 3. 更新当前行的最大值
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    // 使用 if-else 结构，HLS通常能更好地优化为 MUX
                    if (in_vec[h] > row_max[token_idx][h])
                    {
                        row_max[token_idx][h] = in_vec[h];
                    }
                }
            }
        }

    // 当一行的所有元素都处理完毕后，将最终的row_max写入输出流
    WRITE_ROW_MAX:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            row_max_stream[token_idx].write(row_max[token_idx]);
        }
    }
}

void softmax_pass2_nxn(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[ATTN_PARALLEL_TOKEN_NUM])
{
#pragma HLS INTERFACE ap_fifo port = attn_scores_in
#pragma HLS INTERFACE ap_fifo port = row_max_stream
#pragma HLS INTERFACE ap_fifo port = exp_sum_inv_stream
#pragma HLS INTERFACE ap_fifo port = exp_x_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // 步骤 1: 缓存并行处理的各行的最大值
        hls::vector<int8_t, NUM_HEADS> row_max[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

    READ_ROW_MAX:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx >= N_NUM)
                break;
            row_max[token_idx] = row_max_stream[token_idx].read();
        }

        // 步骤 2: 初始化并行处理的各行的累加器
        hls::vector<ap_ufixed<32, bitcount(NUM_TOKENS)>, NUM_HEADS> exp_sum[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = exp_sum complete dim = 1

    INIT_EXP_SUM:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                exp_sum[token_idx][h] = 0;
            }
        }

        // 步骤 3: 遍历一行中的所有元素，进行减法、exp和累加
    LOOP_KEYS:
        for (int j = 0; j < N_NUM; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL

                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();
                hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec;

                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    ap_ufixed<32, 1> shift_x = in_vec[h] - row_max[token_idx][h];
                    ap_ufixed<32, 1> exp_x = int_exp(shift_x);
                    exp_x_vec[h] = exp_x;
                    exp_sum[token_idx][h] += exp_x;
                }
                exp_x_stream[token_idx].write(exp_x_vec);
            }
        }

        // 步骤 4: 当一行的所有元素都处理完毕后，计算倒数并写入输出流
    WRITE_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv;
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                exp_sum_inv[h] = hls::recip(exp_sum[token_idx][h]);
            }
            exp_sum_inv_stream[token_idx].write(exp_sum_inv);
        }
    }
}
void softmax_pass2_nxr(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[ATTN_PARALLEL_TOKEN_NUM])
{
#pragma HLS INTERFACE ap_fifo port = attn_scores_in
#pragma HLS INTERFACE ap_fifo port = row_max_stream
#pragma HLS INTERFACE ap_fifo port = exp_sum_inv_stream
#pragma HLS INTERFACE ap_fifo port = exp_x_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // 步骤 1: 缓存并行处理的各行的最大值
        hls::vector<int8_t, NUM_HEADS> row_max[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

    READ_ROW_MAX:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            row_max[token_idx] = row_max_stream[token_idx].read();
        }

        // 步骤 2: 初始化并行处理的各行的累加器
        hls::vector<ap_ufixed<32, bitcount(NUM_TOKENS)>, NUM_HEADS> exp_sum[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = exp_sum complete dim = 1

    INIT_EXP_SUM:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                exp_sum[token_idx][h] = 0;
            }
        }

        // 步骤 3: 遍历一行中的所有元素，进行减法、exp和累加
    LOOP_KEYS:
        for (int j = 0; j < R_NUM; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL

                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();
                hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec;
                if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx < N_NUM)
                {
                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        ap_ufixed<32, 1> shift_x = in_vec[h] - row_max[token_idx][h];
                        ap_ufixed<32, 1> exp_x = int_exp(shift_x);
                        exp_x_vec[h] = exp_x;
                        exp_sum[token_idx][h] += exp_x;
                    }
                }
                exp_x_stream[token_idx].write(exp_x_vec);
            }
        }

        // 步骤 4: 当一行的所有元素都处理完毕后，计算倒数并写入输出流
    WRITE_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv;
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                exp_sum_inv[h] = hls::recip(exp_sum[token_idx][h]);
            }
            exp_sum_inv_stream[token_idx].write(exp_sum_inv);
        }
    }
}
void softmax_pass3_nxn(
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_stream[ATTN_PARALLEL_TOKEN_NUM])
{
#pragma HLS INTERFACE ap_fifo port = exp_x_stream
#pragma HLS INTERFACE ap_fifo port = exp_sum_inv_stream
#pragma HLS INTERFACE ap_fifo port = qlog_out_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // 步骤 1: 缓存并行处理的各行的 exp_sum_inv (每行一个，在内循环中复用)
        hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = exp_sum_inv complete dim = 1

    READ_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            exp_sum_inv[token_idx] = exp_sum_inv_stream[token_idx].read();
        }

        // 步骤 2: 遍历一行中的所有元素，进行归一化和量化
    LOOP_KEYS:

        for (int j = 0; j < N_NUM; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL
                hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec = exp_x_stream[token_idx].read();
                if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx >= N_NUM)
                    continue;
                hls::vector<uint8_t, NUM_HEADS> qlog_vec;

                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    ap_ufixed<32, 0> result = exp_x_vec[h] * exp_sum_inv[token_idx][h];
                    int qlog = log_round(result);
                    qlog_vec[h] = clip_to_uint8(qlog);
                }
                qlog_out_stream[token_idx].write(qlog_vec);
            }
        }
    }
}

void softmax_pass3_nxr(
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_stream[ATTN_PARALLEL_TOKEN_NUM])
{

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        // 步骤 1: 缓存并行处理的各行的 exp_sum_inv (每行一个，在内循环中复用)
        hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = exp_sum_inv complete dim = 1

    READ_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            exp_sum_inv[token_idx] = exp_sum_inv_stream[token_idx].read();
        }

        // 步骤 2: 遍历一行中的所有元素，进行归一化和量化
    LOOP_KEYS:

        for (int j = 0; j < R_NUM; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL
                hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec = exp_x_stream[token_idx].read();
                if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx >= N_NUM)
                    continue;
                hls::vector<uint8_t, NUM_HEADS> qlog_vec;

                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    ap_ufixed<32, 0> result = exp_x_vec[h] * exp_sum_inv[token_idx][h];
                    int qlog = log_round(result);
                    qlog_vec[h] = clip_to_uint8(qlog);
                }
                qlog_out_stream[token_idx].write(qlog_vec);
            }
        }
    }
}

/**
 * @brief Softmax Pass 1 (窗口化版本): 查找每行的最大值。
 *        对于窗口化注意力，"行"是指一个Q token与同一窗口内所有K token
 *        计算得到的 TOKENS_PER_WINDOW 个分数。
 *
 * @param attn_scores_in  来自RPE add模块的最终logits流
 * @param attn_scores_out 将输入logits原样透传，供pass2使用
 * @param row_max_stream  输出每行的最大值
 */
void softmax_pass1_window(
    hls::stream<hls::vector<int8_t, NUM_HEADS>>& attn_scores_in,
    hls::stream<hls::vector<int8_t, NUM_HEADS>>& attn_scores_out,
    hls::stream<hls::vector<int8_t, NUM_HEADS>>& row_max_stream)
{
#pragma HLS INLINE off

    // =================================================================================
    // 遍历所有窗口
    // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win) {
#pragma HLS LOOP_TRIPCOUNT min=NUM_WINDOWS max=NUM_WINDOWS

        // =================================================================================
        // 遍历当前窗口内的每一行 (每个Q token)
        // =================================================================================
    row_loop_in_window:
        for (int q_in_win = 0; q_in_win < TOKENS_PER_WINDOW; ++q_in_win) {
#pragma HLS LOOP_TRIPCOUNT min=TOKENS_PER_WINDOW max=TOKENS_PER_WINDOW

            // --- 为当前行初始化row_max向量 ---
            hls::vector<int8_t, NUM_HEADS> row_max;
#pragma HLS ARRAY_PARTITION variable=row_max complete

        init_row_max:
            for (int h = 0; h < NUM_HEADS; ++h) {
#pragma HLS UNROLL
                row_max[h] = -128; // int8_t的最小值 (SCHAR_MIN)
            }

            // =================================================================================
            // 遍历当前行中的所有元素 (与当前Q关联的所有K)
            // =================================================================================
        col_loop_in_row:
            for (int k_in_win = 0; k_in_win < TOKENS_PER_WINDOW; ++k_in_win) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=TOKENS_PER_WINDOW max=TOKENS_PER_WINDOW

                // 1. 从输入流读取一个分数向量
                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in.read();

                // 2. 将数据直接透传到输出流，供下一阶段使用
                attn_scores_out.write(in_vec);

                // 3. 更新当前行的最大值
            update_max:
                for (int h = 0; h < NUM_HEADS; ++h) {
#pragma HLS UNROLL
                    if (in_vec[h] > row_max[h]) {
                        row_max[h] = in_vec[h];
                    }
                }
            }

            // --- 当一行的所有元素都处理完毕后，将最终的row_max写入输出流 ---
            row_max_stream.write(row_max);
        }
    }
}

/**
 * @brief Softmax Pass 2 (窗口化版本): 计算 exp(x-max) 和 sum(exp(x-max))。
 *
 * @param attn_scores_in    来自 pass1 透传的原始 logits 流
 * @param row_max_stream    来自 pass1 计算的每行最大值流
 * @param exp_sum_inv_stream 输出每行 exp 累加和的倒数，供 pass3 使用
 * @param exp_x_stream      输出每个元素的 exp(x-max) 值，供 pass3 使用
 */
void softmax_pass2_window(
    hls::stream<hls::vector<int8_t, NUM_HEADS>>& attn_scores_in,
    hls::stream<hls::vector<int8_t, NUM_HEADS>>& row_max_stream,
    hls::stream<hls::vector<softmax_t, NUM_HEADS>>& exp_sum_inv_stream, // 使用更通用的softmax_t
    hls::stream<hls::vector<softmax_t, NUM_HEADS>>& exp_x_stream)
{
#pragma HLS INLINE off

    // =================================================================================
    // 遍历所有窗口
    // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win) {
#pragma HLS LOOP_TRIPCOUNT min=NUM_WINDOWS max=NUM_WINDOWS

        // =================================================================================
        // 遍历当前窗口内的每一行 (每个Q token)
        // =================================================================================
    row_loop_in_window:
        for (int q_in_win = 0; q_in_win < TOKENS_PER_WINDOW; ++q_in_win) {
#pragma HLS LOOP_TRIPCOUNT min=TOKENS_PER_WINDOW max=TOKENS_PER_WINDOW

            // 步骤 1: 缓存当前行的最大值
            hls::vector<int8_t, NUM_HEADS> row_max = row_max_stream.read();

            // 步骤 2: 初始化当前行的累加器
            // 使用 softmax_acc_t (ap_fixed<34,12>) 来防止累加溢出
            hls::vector<softmax_acc_t, NUM_HEADS> exp_sum;
#pragma HLS ARRAY_PARTITION variable=exp_sum complete

        init_exp_sum:
            for (int h = 0; h < NUM_HEADS; ++h) {
#pragma HLS UNROLL
                exp_sum[h] = 0;
            }

            // =================================================================================
            // 步骤 3: 遍历当前行中的所有元素，进行减法、exp和累加
            // =================================================================================
        col_loop_in_row:
            for (int k_in_win = 0; k_in_win < TOKENS_PER_WINDOW; ++k_in_win) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=TOKENS_PER_WINDOW max=TOKENS_PER_WINDOW

                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in.read();
                hls::vector<softmax_t, NUM_HEADS> exp_x_vec; // 使用 softmax_t (ap_fixed<32,10>)

            compute_exp_and_sum:
                for (int h = 0; h < NUM_HEADS; ++h) {
#pragma HLS UNROLL
                    // 计算 x - max
                    // 注意：结果是负数或零，用有符号类型存储
                    ap_int<9> diff = in_vec[h] - row_max[h];

                    // 调用指数函数 (假设有 hls::exp 或自定义的查表实现)
                    // hls::exp 输入输出通常是定点数或浮点数
                    softmax_t exp_x = hls::exp((softmax_t)diff); 
                    
                    // 将计算出的 exp(x) 值写入输出流
                    exp_x_vec[h] = exp_x;

                    // 累加
                    exp_sum[h] += exp_x;
                }
                exp_x_stream.write(exp_x_vec);
            }

            // =================================================================================
            // 步骤 4: 当一行的所有元素都处理完毕后，计算倒数并写入输出流
            // =================================================================================
            hls::vector<softmax_t, NUM_HEADS> exp_sum_inv;
        compute_recip:
            for (int h = 0; h < NUM_HEADS; ++h) {
#pragma HLS UNROLL
                // 使用 hls::recip 计算倒数
                exp_sum_inv[h] = hls::recip(exp_sum[h]);
            }
            exp_sum_inv_stream.write(exp_sum_inv);
        }
    }
}
/**
 * @brief Softmax Pass 3 (窗口化版本): 归一化和量化。
 *        计算 softmax(x) = exp(x-max) * (1/sum(exp(x-max)))，并量化结果。
 *
 * @param exp_x_stream        来自 pass2 的每个元素的 exp(x-max) 值流
 * @param exp_sum_inv_stream  来自 pass2 的每行 exp 累加和的倒数流
 * @param attn_out_stream     输出最终的、量化后的注意力权重流 (例如 uint8_t)
 */
void softmax_pass3_window(
    hls::stream<hls::vector<softmax_t, NUM_HEADS>>& exp_x_stream,
    hls::stream<hls::vector<softmax_t, NUM_HEADS>>& exp_sum_inv_stream,
    hls::stream<hls::vector<uint8_t, NUM_HEADS>>& attn_out_stream)
{
#pragma HLS INLINE off

    // =================================================================================
    // 遍历所有窗口
    // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win) {
#pragma HLS LOOP_TRIPCOUNT min=NUM_WINDOWS max=NUM_WINDOWS

        // =================================================================================
        // 遍历当前窗口内的每一行 (每个Q token)
        // =================================================================================
    row_loop_in_window:
        for (int q_in_win = 0; q_in_win < TOKENS_PER_WINDOW; ++q_in_win) {
#pragma HLS LOOP_TRIPCOUNT min=TOKENS_PER_WINDOW max=TOKENS_PER_WINDOW

            // 步骤 1: 缓存当前行的 exp_sum_inv (每行一个，在内循环中复用)
            hls::vector<softmax_t, NUM_HEADS> exp_sum_inv = exp_sum_inv_stream.read();

            // =================================================================================
            // 步骤 2: 遍历当前行中的所有元素，进行归一化和量化
            // =================================================================================
        col_loop_in_row:
            for (int k_in_win = 0; k_in_win < TOKENS_PER_WINDOW; ++k_in_win) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=TOKENS_PER_WINDOW max=TOKENS_PER_WINDOW

                // 从输入流读取 exp(x-max)
                hls::vector<softmax_t, NUM_HEADS> exp_x_vec = exp_x_stream.read();
                
                // 准备输出向量
                hls::vector<uint8_t, NUM_HEADS> attn_vec_out;

            normalize_and_quantize:
                for (int h = 0; h < NUM_HEADS; ++h) {
#pragma HLS UNROLL
                    // 归一化: P = exp(x) * (1/sum(exp))
                    softmax_t prob = exp_x_vec[h] * exp_sum_inv[h];

                    int qlog = log_round(prob);
                    attn_vec_out[h] = clip_to_uint8(qlog);
                }
                
                // 写入最终的量化注意力权重
                attn_out_stream.write(attn_vec_out);
            }
        }
    }
}
/**
 * @brief (A*V) Matmul (窗口化版本): 将量化的注意力权重与V矩阵相乘。
 *        利用对数量化的注意力权重，将乘法替换为移位操作。
 *
 * @param qlog_out_stream   来自softmax_pass3的、窗口主序的对数量化注意力分数流
 * @param v_stream1         窗口主序的V矩阵输入流 (上半部分)
 * @param v_stream2         窗口主序的V矩阵输入流 (下半部分)
 * @param out_stream1       输出结果的前半部分流
 * @param out_stream2       输出结果的后半部分流
 * @param v_scale           V矩阵的量化缩放因子
 * @param out_scale         输出的量化缩放因子
 */
void matmul_v_window(
    hls::stream<hls::vector<uint8_t, NUM_HEADS>>& qlog_out_stream,
    hls::stream<parallel_t>& v_stream1,
    hls::stream<parallel_t>& v_stream2,
    hls::stream<parallel_t>& out_stream1,
    hls::stream<parallel_t>& out_stream2,
    const float v_scale,
    const float out_scale)
{
#pragma HLS INLINE off

    // --- 预计算量化因子 ---
    const ap_fixed<16, 2> overall_scale_fixed = v_scale / out_scale;

    // --- V矩阵的片上窗口缓存 (使用BRAM) ---
    // 缓存一个窗口的V矩阵，以便重复访问
    static int8_t v_window_cache[TOKENS_PER_WINDOW][NUM_HEADS][HEAD_DIM];
#pragma HLS BIND_STORAGE variable=v_window_cache type=RAM_T2P impl=bram
#pragma HLS ARRAY_PARTITION variable=v_window_cache complete dim=2
#pragma HLS ARRAY_PARTITION variable=v_window_cache complete dim=3

    // =================================================================================
    // 遍历所有窗口
    // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win) {
#pragma HLS LOOP_TRIPCOUNT min=NUM_WINDOWS max=NUM_WINDOWS

        // 阶段 1: 缓存当前窗口的V矩阵
    load_v_window:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=TOKENS_PER_WINDOW max=TOKENS_PER_WINDOW
#pragma HLS PIPELINE II=1
            parallel_t v_half1 = v_stream1.read();
            parallel_t v_half2 = v_stream2.read();

            // 解包并存入缓存
            for (int p = 0; p < PARALLEL_DIM; ++p) {
#pragma HLS UNROLL
                v_window_cache[i][p / HEAD_DIM][p % HEAD_DIM] = v_half1[p];
                int g_idx = p + PARALLEL_DIM;
                v_window_cache[i][g_idx / HEAD_DIM][g_idx % HEAD_DIM] = v_half2[p];
            }
        }

        // 阶段 2: 计算 A * V
    row_loop_in_window: // 遍历输出的每一行 (对应一个Q)
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=TOKENS_PER_WINDOW max=TOKENS_PER_WINDOW

            // --- 为当前输出行初始化累加器 ---
            ap_fixed<24, 8> acc[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=0

        init_acc:
            for (int h = 0; h < NUM_HEADS; ++h) {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS UNROLL
                    acc[h][d] = 0;
                }
            }

            // --- 内积循环 ---
        col_loop_in_row: // 遍历当前qlog行 和 V矩阵的所有行
            for (int j = 0; j < TOKENS_PER_WINDOW; ++j) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=TOKENS_PER_WINDOW max=TOKENS_PER_WINDOW
                
                // 读取当前行对应的qlog值
                hls::vector<uint8_t, NUM_HEADS> qlog_vec = qlog_out_stream.read();

            accumulate_av:
                for (int h = 0; h < NUM_HEADS; ++h) {
#pragma HLS UNROLL
                    // 提取qlog值
                    ap_uint<5> shift_amount = qlog_vec[h]; // 假设qlog值不会超过31
                    for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS UNROLL
                        // 从缓存中读取V值
                        int8_t v_val = v_window_cache[j][h][d];
                        // 乘法替换为移位
                        ap_fixed<16, 8> shifted_v = (ap_fixed<16, 8>)v_val >> shift_amount;
                        // 累加
                        acc[h][d] += shifted_v;
                    }
                }
            }

            // --- 阶段 3: 量化并输出结果 ---
            int8_t out_array_flat[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable=out_array_flat complete dim=1

        quantize_output:
            for (int h = 0; h < NUM_HEADS; ++h) {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS UNROLL
                    ap_fixed<24, 8> scaled_acc = acc[h][d] * overall_scale_fixed;
                    // 使用 clip_to_int8 辅助函数
                    out_array_flat[h * HEAD_DIM + d] = clip_to_int8(scaled_acc.to_int());
                }
            }

            // --- 重新打包并写入输出流 ---
            parallel_t out_half1, out_half2;
        pack_output:
            for (int k = 0; k < PARALLEL_DIM; k++) {
#pragma HLS UNROLL
                out_half1[k] = out_array_flat[k];
                out_half2[k] = out_array_flat[k + PARALLEL_DIM];
            }
            out_stream1.write(out_half1);
            out_stream2.write(out_half2);
        }
    }
}

/**
 * @brief Matmul with V matrix - 纯流式并行版本 (最终修正版)
 *
 * 严格按照所有输入流均为并行数组[ATTN_PARALLEL_TOKEN_NUM]的模式设计。
 * 内循环迭代NUM_TOKENS次，每次读取一个V向量，并与来自两个qlog流的注意力分数相乘累加。
 *
 * @param qlog_out_n        来自 "nxn" 的量化注意力分数流数组
 * @param qlog_out_r        来自 "nxr" 的量化注意力分数流数组
 * @param v_stream_n1       V 矩阵的前半部分输入流数组
 * @param v_stream_n2       V 矩阵的后半部分输入流数组
 * @param out_stream_n1     输出结果的前半部分流数组
 * @param out_stream_n2     输出结果的后半部分流数组
 * @param v_scale           V 矩阵的量化缩放因子
 * @param out_scale         输出的量化缩放因子
 */
void matmul_v(
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_n[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_r[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> v_stream_n1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> v_stream_n2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream_n1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream_n2[ATTN_PARALLEL_TOKEN_NUM],
    const float v_scale,
    const float out_scale)
{

    const ap_fixed<16, 2> overall_scale_fixed = v_scale / out_scale;

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)

        ap_fixed<24, 8> acc[ATTN_PARALLEL_TOKEN_NUM][NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 1
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 2
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 3

    INIT_ACC:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; ++d)
                {
#pragma HLS UNROLL
                    acc[token_idx][h][d] = 0;
                }
            }
        }

    // 内层循环恢复为 NUM_TOKENS 次，每次处理一个V向量
    LOOP_KEYS:
        for (int j = 0; j < NUM_TOKENS / 2; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS / 2 max = NUM_TOKENS / 2
#pragma HLS PIPELINE II = 1

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL
                // ====================================================================
                // 关键修正: 每次迭代只读取 *一个* V 向量
                // ====================================================================
                int8_t v_vec[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = v_vec complete dim = 1
#pragma HLS ARRAY_PARTITION variable = v_vec complete dim = 2

                parallel_t v_half1 = v_stream_n1[token_idx].read();
                parallel_t v_half2 = v_stream_n2[token_idx].read();
                for (int p = 0; p < PARALLEL_DIM; ++p)
                {
#pragma HLS UNROLL
                    v_vec[p / HEAD_DIM][p % HEAD_DIM] = v_half1[p];
                    int g_idx = p + PARALLEL_DIM;
                    v_vec[g_idx / HEAD_DIM][g_idx % HEAD_DIM] = v_half2[p];
                }

                // 读取对应的 qlog
                hls::vector<uint8_t, NUM_HEADS> qlog_n_vec = qlog_out_n[token_idx].read();
                hls::vector<uint8_t, NUM_HEADS> qlog_r_vec = qlog_out_r[token_idx].read();

                // 核心累加逻辑
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    for (int d = 0; d < HEAD_DIM; ++d)
                    {
#pragma HLS UNROLL
                        ap_fixed<16, 8> mul_n = (ap_fixed<16, 8>)v_vec[h][d] >> (ap_uint<5>)qlog_n_vec[h];
                        ap_fixed<16, 8> mul_r = (ap_fixed<16, 8>)v_vec[h][d] >> (ap_uint<5>)qlog_r_vec[h];

                        acc[token_idx][h][d] += mul_n + mul_r;
                    }
                }
            }
        }

    // 量化并输出结果
    QUANTIZE_AND_OUTPUT:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL
            if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx >= N_NUM)
                continue;

            int8_t out_vec[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_vec complete dim = 1

            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                for (int p = 0; p < HEAD_DIM; ++p)
                {
#pragma HLS UNROLL
                    ap_fixed<24, 8> out_fixed = acc[token_idx][h][p] * overall_scale_fixed;
                    out_vec[h * HEAD_DIM + p] = clip_to_int8(out_fixed.to_int());
                }
            }

            parallel_t out_half1, out_half2;
            for (int k = 0; k < PARALLEL_DIM; k++)
            {
#pragma HLS UNROLL
                out_half1[k] = out_vec[k];
                out_half2[k] = out_vec[k + PARALLEL_DIM];
            }
            out_stream_n1[token_idx].write(out_half1);
            out_stream_n2[token_idx].write(out_half2);
        }
    }
}
void k_stream_r(
    const axi_bus_t *reused_k_ptr,
    hls::stream<parallel_t> &k_stream_r1,
    hls::stream<parallel_t> &k_stream_r2)
{
#pragma HLS INTERFACE m_axi port = reused_k_ptr offset = slave bundle = gmem1

    int8_t feature_arr[TOKEN_DIM];
    constexpr int axi_chunk_num = ceildiv(TOKEN_DIM, (AXIS_DATA_WIDTH / 8));
#pragma HLS ARRAY_PARTITION variable = feature_arr complete dim = 1
    parallel_t feature_vec_reused[2];
#pragma HLS ARRAY_PARTITION variable = feature_vec_reused complete dim = 1
#pragma HLS ARRAY_PARTITION variable = feature_vec_reused complete dim = 2
    for (int i = 0; i < R_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM
#pragma HLS PIPELINE II = axi_chunk_num
        // 计算当前chunk在整个feature中的起始地址
        int base_addr = (i * TOKEN_DIM) / (AXIS_DATA_WIDTH / 8);

        for (int chunk = 0; chunk < axi_chunk_num; ++chunk)
        {
#pragma HLS PIPELINE II = 1

            int chunk_addr = base_addr + chunk;

            // 从DDR读取一个axi_bus_t的数据
            axi_bus_t axi_data = reused_k_ptr[chunk_addr];

            // 将axi_bus_t转换为对应的feature元素并填充到feature_vec_reused
            for (int elem = 0; elem < (AXIS_DATA_WIDTH / 8); ++elem)
            {
#pragma HLS UNROLL
                int feature_idx = chunk * (AXIS_DATA_WIDTH / 8) + elem;
                feature_arr[feature_idx] = axi_data[elem];
            }
        }

        for (int j = 0; j < TOKEN_DIM / 2; ++j)
        {
#pragma HLS UNROLL
            feature_vec_reused[0][j] = feature_arr[j];
            feature_vec_reused[1][j] = feature_arr[j + TOKEN_DIM / 2];
        }
        k_stream_r1.write(feature_vec_reused[0]);
        k_stream_r2.write(feature_vec_reused[1]);
    }
}

template <int N>
void shortcut2(
    hls::stream<parallel_t> input_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out1_1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out1_2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out2_1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out2_2[ATTN_PARALLEL_TOKEN_NUM])
{

save_tokens_loop:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)
#pragma HLS PIPELINE II = 1
        for (int token = 0; token < ATTN_PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            parallel_t feature_vec1 = input_stream1[token].read();
            parallel_t feature_vec2 = input_stream2[token].read();
            stream_out1_1[token].write(feature_vec1);
            stream_out1_2[token].write(feature_vec2);
            stream_out2_1[token].write(feature_vec1);
            stream_out2_2[token].write(feature_vec2);
        }
    }
}
template <int N>
void shortcut3(
    hls::stream<parallel_t> input_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out1_1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out1_2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out2_1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out2_2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out3_1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out3_2[ATTN_PARALLEL_TOKEN_NUM])
{

save_tokens_loop:
    for (int i = 0; i < ceildiv(N, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N, ATTN_PARALLEL_TOKEN_NUM)
#pragma HLS PIPELINE II = 1
        for (int token = 0; token < ATTN_PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            parallel_t feature_vec1 = input_stream1[token].read();
            parallel_t feature_vec2 = input_stream2[token].read();
            stream_out1_1[token].write(feature_vec1);
            stream_out1_2[token].write(feature_vec2);
            stream_out2_1[token].write(feature_vec1);
            stream_out2_2[token].write(feature_vec2);
            stream_out3_1[token].write(feature_vec1);
            stream_out3_2[token].write(feature_vec2);
        }
    }
}

template <int N>
void shortcut4(
    hls::stream<parallel_t> input_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out1_1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out1_2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out2_1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out2_2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out3_1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out3_2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out4_1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> stream_out4_2[ATTN_PARALLEL_TOKEN_NUM])
{

save_tokens_loop:
    for (int i = 0; i < ceildiv(N, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N, ATTN_PARALLEL_TOKEN_NUM)
#pragma HLS PIPELINE II = 1
        for (int token = 0; token < ATTN_PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            parallel_t feature_vec1 = input_stream1[token].read();
            parallel_t feature_vec2 = input_stream2[token].read();
            stream_out1_1[token].write(feature_vec1);
            stream_out1_2[token].write(feature_vec2);
            stream_out2_1[token].write(feature_vec1);
            stream_out2_2[token].write(feature_vec2);
            stream_out3_1[token].write(feature_vec1);
            stream_out3_2[token].write(feature_vec2);
            stream_out4_1[token].write(feature_vec1);
            stream_out4_2[token].write(feature_vec2);
        }
    }
}

void requant_to_int4_parallel(
    hls::stream<parallel_t> input_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> requant_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> requant_stream2[ATTN_PARALLEL_TOKEN_NUM])
{

save_tokens_loop:
    for (int i = 0; i < ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, ATTN_PARALLEL_TOKEN_NUM)
#pragma HLS PIPELINE II = 1
        for (int token = 0; token < ATTN_PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            parallel_t feature_vec1 = input_stream1[token].read();
            parallel_t feature_vec2 = input_stream2[token].read();
            hls::vector<ap_int<4>, PARALLEL_DIM> requant_vec1;
            hls::vector<ap_int<4>, PARALLEL_DIM> requant_vec2;
            for (int j = 0; j < PARALLEL_DIM; j++)
            {
#pragma HLS UNROLL
                int8_t feature_elem1 = feature_vec1[j];
                int8_t feature_elem2 = feature_vec2[j];
                requant_vec1[j] = clip_to_int4(feature_elem1);
                requant_vec2[j] = clip_to_int4(feature_elem2);
            }
            requant_stream1[token].write(requant_vec1);
            requant_stream2[token].write(requant_vec2);
        }
    }
}


void requant_to_int4(
    hls::stream<parallel_t> &input_stream1,
    hls::stream<parallel_t> &input_stream2,
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> &requant_stream1,
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> &requant_stream2)
{

save_tokens_loop:
    for (int i = 0; i < N_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
#pragma HLS PIPELINE II = 1

        parallel_t feature_vec1 = input_stream1.read();
        parallel_t feature_vec2 = input_stream2.read();
        hls::vector<ap_int<4>, PARALLEL_DIM> requant_vec1;
        hls::vector<ap_int<4>, PARALLEL_DIM> requant_vec2;
        for (int j = 0; j < PARALLEL_DIM; j++)
        {
#pragma HLS UNROLL
            int8_t feature_elem1 = feature_vec1[j];
            int8_t feature_elem2 = feature_vec2[j];
            ap_fixed<32, 10> scaled1 = feature_elem1;
            ap_fixed<32, 10> scaled2 = feature_elem2;
            requant_vec1[j] = clip_to_int4(scaled1.to_int());
            requant_vec2[j] = clip_to_int4(scaled2.to_int());
        }
        requant_stream1.write(requant_vec1);
        requant_stream2.write(requant_vec2);
    }
}

void reorder_row_to_window(
    hls::stream<parallel_t> &in_stream1,
    hls::stream<parallel_t> &in_stream2,
    hls::stream<parallel_t> &out_stream1,
    hls::stream<parallel_t> &out_stream2)
{
    // 在更高层级函数中应用DATAFLOW pragma
#pragma HLS INLINE off

    // --- 片上缓存，用于存储完整的输入矩阵 (Q或K) ---
    // 每个token的数据被分为两部分，每部分用一个storage_uram_t来存储
    static storage_uram_t matrix_cache[NUM_TOKENS][2];
#pragma HLS BIND_STORAGE variable = matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = matrix_cache complete dim = 3

    // =================================================================================
    // 阶段 1: 以行主序加载数据到片上URAM缓存
    // =================================================================================
load_matrix_cache:
    for (int i = 0; i < NUM_TOKENS; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
        // 从输入流读取一个完整的token (分为两部分)
        parallel_t temp_vec1 = in_stream1.read();
        parallel_t temp_vec2 = in_stream2.read();

        // 声明临时的存储格式变量
        storage_uram_t temp_storage1;
        storage_uram_t temp_storage2;

        // 调用辅助函数，将读取的数据格式化并存入临时变量
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec1, temp_storage1);
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec2, temp_storage2);

        // 将格式化后的数据写入URAM缓存
        matrix_cache[i][0] = temp_storage1;
        matrix_cache[i][1] = temp_storage2;
    }

    // =================================================================================
    // 阶段 2: 按窗口主序从URAM缓存读取并流式输出
    // =================================================================================
reorder_and_stream_out:
    // 遍历所有窗口
    for (int wy = 0; wy < NUM_WINDOWS_Y; ++wy)
    {
        for (int wx = 0; wx < NUM_WINDOWS_X; ++wx)
        {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS_X max = NUM_WINDOWS_X
            // 遍历当前窗口内的所有token
            for (int y = 0; y < H_WINDOW; ++y)
            {
                for (int x = 0; x < W_WINDOW; ++x)
                {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN

                    // 1. 计算当前token在全局特征图中的坐标
                    int global_y = wy * H_WINDOW + y;
                    int global_x = wx * W_WINDOW + x;

                    // 2. 将全局2D坐标转换为原始缓存中的1D行主序索引
                    int linear_idx = global_y * W + global_x;

                    // 3. 从缓存中读取对应的token数据到临时变量
                    storage_uram_t data_chunk1 = matrix_cache[linear_idx][0];
                    storage_uram_t data_chunk2 = matrix_cache[linear_idx][1];

                    // 4. 声明临时的输出向量
                    parallel_t out_vec1;
                    parallel_t out_vec2;

                    // 5. 调用辅助函数，将存储格式转换回向量格式
                    storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(data_chunk1, out_vec1);
                    storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(data_chunk2, out_vec2);

                    // 6. 将重排后的数据写入输出流
                    out_stream1.write(out_vec1);
                    out_stream2.write(out_vec2);
                }
            }
        }
    }
}
/**
 * @brief 将按窗口主序排列的输入数据流，重排为按行主序输出的数据流。
 *        这是 reorder_row_to_window 的逆操作。
 *
 * @param in_stream1 输入流上半部分 (来自 matmul_v_window)
 * @param in_stream2 输入流下半部分
 * @param out_stream1 输出流上半部分 (行主序)
 * @param out_stream2 输出流下半部分
 */
/**
 * @brief 将按窗口主序排列的输入数据流，重排为按行主序输出的数据流。
 *        这是 reorder_row_to_window 的逆操作。
 *
 * @param in_stream1 输入流上半部分 (来自 matmul_v_window)
 * @param in_stream2 输入流下半部分
 * @param out_stream1 输出流上半部分 (行主序)
 * @param out_stream2 输出流下半部分
 */
void reorder_window_to_row(
    hls::stream<parallel_t>& in_stream1,
    hls::stream<parallel_t>& in_stream2,
    hls::stream<parallel_t>& out_stream1,
    hls::stream<parallel_t>& out_stream2)
{
#pragma HLS INLINE off

    // --- 片上缓存，用于存储所有窗口的计算结果 ---
    // 使用 NUM_TOKENS 作为缓存大小
    static storage_uram_t matrix_cache[NUM_TOKENS][2];
#pragma HLS BIND_STORAGE variable = matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = matrix_cache complete dim = 2

    // =================================================================================
    // 阶段 1: 以窗口主序加载数据到片上URAM缓存
    // =================================================================================
load_matrix_cache_window_major:
    // 循环边界使用 NUM_TOKENS
    for (int i = 0; i < NUM_TOKENS; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=NUM_TOKENS max=NUM_TOKENS
#pragma HLS PIPELINE II=1
        // 从输入流读取一个完整的token (已经是窗口主序)
        parallel_t temp_vec1 = in_stream1.read();
        parallel_t temp_vec2 = in_stream2.read();

        // 声明临时的存储格式变量
        storage_uram_t temp_storage1;
        storage_uram_t temp_storage2;

        // 调用辅助函数，格式化并存入临时变量
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec1, temp_storage1);
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec2, temp_storage2);
        
        // 将格式化后的数据直接写入URAM缓存
        matrix_cache[i][0] = temp_storage1;
        matrix_cache[i][1] = temp_storage2;
    }

    // =================================================================================
    // 阶段 2: 按行主序从URAM缓存读取并流式输出
    // =================================================================================
reorder_and_stream_out_row_major:
    // 遍历整个特征图的行
    for (int global_y = 0; global_y < H; ++global_y) {
        // 遍历整个特征图的列
        for (int global_x = 0; global_x < W; ++global_x) {
// LOOP_TRIPCOUNT 的边界也使用 NUM_TOKENS
#pragma HLS LOOP_TRIPCOUNT min=NUM_TOKENS max=NUM_TOKENS
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN

            // --- 核心逆向索引计算 ---
            // 1. 计算当前全局坐标属于哪个窗口
            const int wy = global_y / H_WINDOW;
            const int wx = global_x / W_WINDOW;
            
            // 2. 计算当前全局坐标在窗口内的局部坐标
            const int y_in_win = global_y % H_WINDOW;
            const int x_in_win = global_x % W_WINDOW;

            // 3. 计算该窗口的起始索引
            const int window_start_idx = (wy * NUM_WINDOWS_X + wx) * TOKENS_PER_WINDOW;

            // 4. 计算该token在窗口内的线性索引
            const int idx_in_window = y_in_win * W_WINDOW + x_in_win;

            // 5. 计算最终在窗口主序缓存中的1D索引
            const int linear_window_idx = window_start_idx + idx_in_window;
            
            // --- 读取和输出 ---
            // 6. 从缓存中读取对应的token数据
            storage_uram_t data_chunk1 = matrix_cache[linear_window_idx][0];
            storage_uram_t data_chunk2 = matrix_cache[linear_window_idx][1];

            // 7. 声明临时的输出向量
            parallel_t out_vec1;
            parallel_t out_vec2;

            // 8. 调用辅助函数，将存储格式转换回向量格式
            storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(data_chunk1, out_vec1);
            storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(data_chunk2, out_vec2);

            // 9. 将按行主序重排后的数据写入输出流
            out_stream1.write(out_vec1);
            out_stream2.write(out_vec2);
        }
    }
}


/**
 * @brief 执行窗口化的 Q * K^T 矩阵乘法。
 *        函数假设输入的Q和K数据流已经通过 reorder_row_to_window 模块
 *        被重排为窗口主序。
 *
 * @param q_stream1     窗口主序的Q输入流 (上半部分)
 * @param q_stream2     窗口主序的Q输入流 (下半部分)
 * @param k_stream1     窗口主序的K输入流 (上半部分)
 * @param k_stream2     窗口主序的K输入流 (下半部分)
 * @param out_stream    输出的注意力分数流 (原始点积结果)
 */
void Q_Kt_window_pass1(
    hls::stream<parallel_t> &q_stream1,
    hls::stream<parallel_t> &q_stream2,
    hls::stream<parallel_t> &k_stream1,
    hls::stream<parallel_t> &k_stream2,
    hls::stream<hls::vector<int32_t, NUM_HEADS>> &out_stream)
{

    // --- K矩阵的片上窗口缓存 (使用BRAM) ---
    // 这个缓存只需要存储一个窗口的K，而不是全部的K
    static storage_uram_t k_window_cache[TOKENS_PER_WINDOW][2];
#pragma HLS BIND_STORAGE variable = k_window_cache type = RAM_T2P impl = bram
#pragma HLS ARRAY_PARTITION variable = k_window_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_window_cache complete dim = 3

    // =================================================================================
    // 遍历所有窗口
    // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

        // =================================================================================
        // 阶段 1: 为当前窗口填充K矩阵缓存
        // =================================================================================
    load_k_window:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1
            parallel_t k_vec1 = k_stream1.read();
            parallel_t k_vec2 = k_stream2.read();

            storage_uram_t temp_storage1;
            storage_uram_t temp_storage2;

            vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_vec1, temp_storage1);
            vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_vec2, temp_storage2);

            k_window_cache[i][0] = temp_storage1;
            k_window_cache[i][1] = temp_storage2;
        }

        // =================================================================================
        // 阶段 2: 流式处理Q，并与当前窗口缓存的K计算
        // =================================================================================
    query_loop_in_window:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        { // 遍历窗口内的Q
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

            // --- 步骤 2.1: 读取一个Q token并解包到本地寄存器 ---
            ap_int<8> q_token_unpacked[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_token_unpacked complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_token_unpacked complete dim = 2

            // 临时变量
            parallel_t q_vec1 = q_stream1.read();
            parallel_t q_vec2 = q_stream2.read();
            ap_int<8> q_array_flat[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_array_flat complete dim = 1

            // 将并行的vector展开为一维数组
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                q_array_flat[p] = q_vec1[p];
                q_array_flat[p + PARALLEL_DIM] = q_vec2[p];
            }
            // 将一维数组重排为[NUM_HEADS][HEAD_DIM]的格式
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; d++)
                {
#pragma HLS UNROLL
                    q_token_unpacked[h][d] = q_array_flat[h * HEAD_DIM + d];
                }
            }

        key_loop_in_window:
            for (int j = 0; j < TOKENS_PER_WINDOW; ++j)
            { // 遍历窗口内缓存的K
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1

                // --- 步骤 2.2: 从BRAM中读取一个K token并解包 ---
                ap_int<8> k_token_unpacked[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = k_token_unpacked complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_token_unpacked complete dim = 2

                // 临时变量
                storage_uram_t k_chunk1 = k_window_cache[j][0];
                storage_uram_t k_chunk2 = k_window_cache[j][1];
                parallel_t k_vec1, k_vec2;
                ap_int<8> k_array_flat[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = k_array_flat complete dim = 0

                storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_chunk1, k_vec1);
                storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_chunk2, k_vec2);

                for (int p = 0; p < PARALLEL_DIM; p++)
                {
#pragma HLS UNROLL
                    k_array_flat[p] = k_vec1[p];
                    k_array_flat[p + PARALLEL_DIM] = k_vec2[p];
                }
                for (int h = 0; h < NUM_HEADS; h++)
                {
#pragma HLS UNROLL
                    for (int d = 0; d < HEAD_DIM; d++)
                    {
#pragma HLS UNROLL
                        k_token_unpacked[h][d] = k_array_flat[h * HEAD_DIM + d];
                    }
                }

                // --- 步骤 2.3: 计算点积 ---
                hls::vector<int32_t, NUM_HEADS> dot_products;
            compute_dot_product:
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    int32_t head_sum = 0;
                dot_product_dim_loop:
                    for (int d = 0; d < HEAD_DIM; ++d)
                    {
#pragma HLS UNROLL
                        head_sum += q_token_unpacked[h][d] * k_token_unpacked[h][d];
                    }
                    dot_products[h] = head_sum;
                }

                // --- 步骤 2.4: 将结果写入输出流 ---
                out_stream.write(dot_products);
            }
        }
    }
}

/**
 * @brief 对窗口化 QK^T 的点积结果进行量化缩放 (修正版)。
 *        此版本采用最简单的流式处理模型，一次处理一个输入的点积向量。
 *        它处理由 pass1 生成的所有窗口的完整注意力图。
 *
 * @param q_scale       Q的量化scale
 * @param k_scale       K的量化scale
 * @param out_scale     输出的量化scale
 * @param attn_scale    注意力缩放因子 (1/sqrt(d_head))
 * @param in_stream     输入的原始点积结果流 (来自 pass1)
 * @param out_stream    输出的缩放和量化后的结果流
 */
void Q_Kt_window_pass2(
    float q_scale,
    float k_scale,
    float out_scale,
    float attn_scale,
    hls::stream<hls::vector<int32_t, NUM_HEADS>> &in_stream,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &out_stream)
{
#pragma HLS INLINE off

    // --- 预计算总的缩放因子 ---
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    // 使用你定义的 softmax_t 类型 (例如 ap_fixed<32, 10>)
    const softmax_t overall_scale_fixed = overall_scale;

    // --- 循环处理所有输入数据 ---
    // 总迭代次数等于所有窗口的注意力分数总数。
    // 每个窗口产生 TOKENS_PER_WINDOW * TOKENS_PER_WINDOW 个分数向量。
    const int total_iterations = NUM_WINDOWS * TOKENS_PER_WINDOW * TOKENS_PER_WINDOW;

scaling_loop:
    for (int i = 0; i < total_iterations; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = total_iterations max = total_iterations
#pragma HLS PIPELINE II = 1

        // 从输入流读取一个点积向量 (代表一个Q和一个K的点积)
        hls::vector<int32_t, NUM_HEADS> qkt_vec_in = in_stream.read();

        // 准备输出向量
        hls::vector<int8_t, NUM_HEADS> qkt_vec_out;

    head_scale_loop:
        for (int h = 0; h < NUM_HEADS; ++h)
        {
#pragma HLS UNROLL
            // 核心逻辑与你最初的 pass2 相同
            int32_t dot_prod_corrected = qkt_vec_in[h];
            qkt_vec_out[h] = dot_prod_corrected * overall_scale_fixed;
        }

        // 将处理后的向量写入输出流
        out_stream.write(qkt_vec_out);
    }
}

/**
 * @brief 计算窗口化的相对位置编码(RPE)。
 *        该函数为每个窗口内的(Q, K)对计算一个偏置值，并流式输出。
 *
 * @param q_stream1     窗口主序的Q输入流 (上半部分)
 * @param q_stream2     窗口主序的Q输入流 (上半部分)
 * @param y_relative_gmem  存储Y方向RPE表的全局内存指针
 * @param x_relative_gmem  存储X方向RPE表的全局内存指针
 * @param bias_stream      输出的RPE偏置值流 (每个(Q,K)对一个值)
 */
void relative_position_embedding_window(
    hls::stream<parallel_t> &q_stream1,
    hls::stream<parallel_t> &q_stream2,
    const axi_bus_t *y_relative_gmem,
    const axi_bus_t *x_relative_gmem,
    hls::stream<hls::vector<int32_t, NUM_HEADS>> &bias_stream)
{
#pragma HLS INTERFACE m_axi port = y_relative_gmem offset = slave bundle = gmem0 depth = 2048 // (14*14*64)/8/32
#pragma HLS INTERFACE m_axi port = x_relative_gmem offset = slave bundle = gmem1 depth = 2048 // (14*14*64)/8/32
#pragma HLS INLINE off

    // --- 适配窗口大小的RPE缓存 ---
    // 缓存大小从 [H][H] 和 [W][W] 缩小到 [H_WINDOW][H_WINDOW] 和 [W_WINDOW][W_WINDOW]
    static constexpr int RELATIVE_ARRAY_SIZE = ceildiv(HEAD_DIM, 9); // 假设 72-bit width
    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> y_relative_bram[H_WINDOW][H_WINDOW];
#pragma HLS BIND_STORAGE variable = y_relative_bram type = RAM_T2P impl = BRAM
#pragma HLS ARRAY_PARTITION variable = y_relative_bram complete dim = 3

    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> x_relative_bram[W_WINDOW][W_WINDOW];
#pragma HLS BIND_STORAGE variable = x_relative_bram type = RAM_T2P impl = BRAM
#pragma HLS ARRAY_PARTITION variable = x_relative_bram complete dim = 3

    // --- 修正后的加载循环 ---
LOAD_Y_REL_WINDOW:
    for (int i = 0; i < H_WINDOW; ++i)
    {
        for (int j = 0; j < H_WINDOW; ++j)
        {
            // 添加正确的、带有多周期II的PIPELINE指令
#pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
#pragma HLS LOOP_FLATTEN
            hls::vector<int8_t, HEAD_DIM> temp_y_vec;
            for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k)
            {
#pragma HLS PIPELINE II = 1
                int axi_addr = (i * H_WINDOW + j) * (HEAD_DIM / ELEMENT_PER_AXI) + k;
                axi_bus_t axi_word = y_relative_gmem[axi_addr];
                for (int l = 0; l < ELEMENT_PER_AXI; ++l)
                {
#pragma HLS UNROLL
                    temp_y_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
                }
            }
            vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_y_vec, y_relative_bram[i][j]);
        }
    }

LOAD_X_REL_WINDOW:
    for (int i = 0; i < W_WINDOW; ++i)
    {
        for (int j = 0; j < W_WINDOW; ++j)
        {
            // 添加正确的、带有多周期II的PIPELINE指令
#pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
#pragma HLS LOOP_FLATTEN
            hls::vector<int8_t, HEAD_DIM> temp_x_vec;
            for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k)
            {
#pragma HLS PIPELINE II = 1
                int axi_addr = (i * W_WINDOW + j) * (HEAD_DIM / ELEMENT_PER_AXI) + k;
                axi_bus_t axi_word = x_relative_gmem[axi_addr];
                for (int l = 0; l < ELEMENT_PER_AXI; ++l)
                {
#pragma HLS UNROLL
                    temp_x_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
                }
            }
            vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_x_vec, x_relative_bram[i][j]);
        }
    }

    // --- Q矩阵的片上窗口缓存 ---
    // 需要缓存一个窗口的Q来与RPE表进行计算
    static ap_int<8> q_window_cache[TOKENS_PER_WINDOW][NUM_HEADS][HEAD_DIM];
#pragma HLS BIND_STORAGE variable = q_window_cache type = RAM_T2P impl = bram
#pragma HLS ARRAY_PARTITION variable = q_window_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = q_window_cache complete dim = 3

    // =================================================================================
    // 遍历所有窗口
    // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

        // 阶段 1: 缓存当前窗口的Q
    load_q_window:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1
            parallel_t q_vec1 = q_stream1.read();
            parallel_t q_vec2 = q_stream2.read();
            ap_int<8> q_array_flat[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_array_flat complete dim = 0

            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                q_array_flat[p] = q_vec1[p];
                q_array_flat[p + PARALLEL_DIM] = q_vec2[p];
            }
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; d++)
                {
#pragma HLS UNROLL
                    q_window_cache[i][h][d] = q_array_flat[h * HEAD_DIM + d];
                }
            }
        }

        // 阶段 2: 计算并流式输出RPE偏置
    rpe_compute_loop:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        { // 遍历窗口内的Q
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
            for (int j = 0; j < TOKENS_PER_WINDOW; ++j)
            { // 遍历窗口内的K
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1

                // 1. 计算Q和K在窗口内的局部2D坐标
                const int y_q = i / W_WINDOW;
                const int x_q = i % W_WINDOW;
                const int y_k = j / W_WINDOW;
                const int x_k = j % W_WINDOW;

                // 2. 从BRAM中读取RPE向量
                hls::vector<int8_t, HEAD_DIM> y_rel_vec, x_rel_vec;
                storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(y_relative_bram[y_q][y_k], y_rel_vec);
                storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(x_relative_bram[x_q][x_k], x_rel_vec);

                // 3. 计算所有头的RPE偏置
                hls::vector<int32_t, NUM_HEADS> total_bias;
            head_bias_loop:
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    int32_t y_bias = 0;
                    int32_t x_bias = 0;
                dot_prod_dim_loop:
                    for (int d = 0; d < HEAD_DIM; ++d)
                    {
#pragma HLS UNROLL
                        // Q[h][d] * RPE_y[d]
                        y_bias += q_window_cache[i][h][d] * y_rel_vec[d];
                        // Q[h][d] * RPE_x[d]
                        x_bias += q_window_cache[i][h][d] * x_rel_vec[d];
                    }
                    total_bias[h] = y_bias + x_bias;
                }

                // 4. 将计算出的偏置写入输出流
                bias_stream.write(total_bias);
            }
        }
    }
}
/**
 * @brief 将量化的QK^T值与RPE偏置相加 (窗口化版本)。
 *        此函数采用简单的流式模型，一次处理一个(Q,K)对的数据。
 *        它假定输入的偏置是每头独立的。
 *
 * @param qkt_stream    来自Q_Kt_window_scale的量化QK^T流
 * @param bias_stream   来自RPE模块的每头偏置流
 * @param output_stream 输出的、包含了RPE的最终量化logits流
 * @param S_qkt         QK^T张量的量化scale
 * @param S_bias        RPE偏置张量的量化scale
 */
void relative_position_embedding_add_window(
    hls::stream<hls::vector<int8_t, NUM_HEADS>>& qkt_stream,
    hls::stream<hls::vector<int32_t, NUM_HEADS>>& bias_stream,
    hls::stream<hls::vector<int8_t, NUM_HEADS>>& output_stream,
    const float S_qkt,
    const float S_bias)
{
#pragma HLS INLINE off

    // --- 量化核心逻辑 (只计算一次) ---
    // 选择 S_qkt 和 S_bias 中较大的一个作为输出的scale，以减小精度损失
    const float S_out = (S_qkt > S_bias) ? S_qkt : S_bias;
    const float inv_S_out = 1.0f / S_out;

    // --- 循环处理所有数据 ---
    // 总迭代次数等于所有窗口的注意力分数总数。
    const int total_iterations = NUM_WINDOWS * TOKENS_PER_WINDOW * TOKENS_PER_WINDOW;

LOOP_ADD_BIAS:
    for (int i = 0; i < total_iterations; ++i)
    {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min=total_iterations max=total_iterations

        // 1. 从输入流读取数据
        hls::vector<int8_t, NUM_HEADS> qkt_vec = qkt_stream.read();
        hls::vector<int32_t, NUM_HEADS> bias_vec = bias_stream.read();

        hls::vector<int8_t, NUM_HEADS> output_vec;
#pragma HLS ARRAY_PARTITION variable = output_vec complete

    LOOP_HEADS:
        for (int h = 0; h < NUM_HEADS; ++h)
        {
#pragma HLS UNROLL
            // 2. 反量化到浮点数
            float qkt_float = (float)qkt_vec[h] * S_qkt;
            // 注意：这里使用的是每个头独立的偏置 bias_vec[h]
            float bias_float = (float)bias_vec[h] * S_bias;

            // 3. 执行加法
            float sum_float = qkt_float + bias_float;

            // 4. 使用新的尺度 S_out 进行再量化
            float requantized_float = sum_float * inv_S_out;

            // 5. 四舍五入并裁剪到 int8 范围
            // Vitis HLS可以很好地综合roundf函数
            int32_t rounded_val = roundf(requantized_float);
            
            // clip_to_int8 的等效实现
            if (rounded_val > 127) {
                output_vec[h] = 127;
            } else if (rounded_val < -128) {
                output_vec[h] = -128;
            } else {
                output_vec[h] = (int8_t)rounded_val;
            }
        }

        // 6. 将结果写入输出流
        output_stream.write(output_vec);
    }
}

void attn_top(
    hls::stream<parallel_t> in_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> in_stream2[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream1[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream2[ATTN_PARALLEL_TOKEN_NUM],
    float q_scale, float k_scale, float qkt_out_scale, float attn_scale,
    float v_scale, float v_out_scale,
    ap_fixed<32, 10> ln1_input_scale_base,
    ap_fixed<32, 10> ln1_output_scale,
    const ap_uint<4> ln1_in_scale_mask[TOKEN_DIM],
    ap_fixed<32, 10> k_requant_scale,
    ap_fixed<32, 10> proj_overall_scale,
    ap_fixed<32, 10> gelu_input_scale,
    ap_fixed<32, 10> gelu_output_scale,
    ap_fixed<32, 10> mlp2_overall_scale,
    ap_fixed<32, 10> q_overall_scale,
    ap_fixed<32, 10> k_overall_scale,
    ap_fixed<32, 10> v_overall_scale,
    ap_fixed<32, 10> shortcut1_scale,
    ap_fixed<32, 10> shortcut2_scale,
    float rpe_scale, float rpe_bias,
    const axi_bus_t *reused_k_ptr,
    const axi_bus_t *y_relative_gmem1,
    const axi_bus_t *x_relative_gmem1,
    const axi_bus_t *y_relative_gmem2,
    const axi_bus_t *x_relative_gmem2,
    const int keep_indices_onchip[N_NUM],
    const int non_keep_indices_onchip[R_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> rpe_out_stream_n_temp[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> rpe_out_stream_r_temp[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_stream_ntemp[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_stream_rtemp[ATTN_PARALLEL_TOKEN_NUM],

    const ap_fixed<32, 10> ln1_weight[TOKEN_DIM],
    const ap_fixed<32, 10> ln1_bias[TOKEN_DIM],
    const ap_uint<1> ln1_a_sign[TOKEN_DIM],
    ap_int<72> proj_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> mlp1_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> mlp2_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> q_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> k_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> v_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)]

)
{
#pragma HLS DATAFLOW
#pragma HLS ARRAY_PARTITION variable = ln1_in_scale_mask complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = v_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = keep_indices_onchip complete dim = 1
#pragma HLS ARRAY_PARTITION variable = non_keep_indices_onchip complete dim = 1
#pragma HLS ARRAY_PARTITION variable = proj_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 3
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 3
#pragma HLS INTERFACE m_axi port = y_relative_gmem1 offset = slave bundle = gmem0 depth = 296352
#pragma HLS INTERFACE m_axi port = x_relative_gmem1 offset = slave bundle = gmem1 depth = 296352
#pragma HLS INTERFACE m_axi port = y_relative_gmem2 offset = slave bundle = gmem2 depth = 296352
#pragma HLS INTERFACE m_axi port = x_relative_gmem2 offset = slave bundle = gmem3 depth = 296352
#pragma HLS INTERFACE m_axi port = reused_k_ptr offset = slave bundle = gmem4 depth = 296352

    /*shortcut1*/
    hls::stream<parallel_t> shortcut1_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> shortcut1_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> in_temp_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> in_temp_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> shortcut1_out_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> shortcut1_out_stream2[ATTN_PARALLEL_TOKEN_NUM];

    /*shortcut2*/
    hls::stream<parallel_t> shortcut2_in_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> shortcut2_in_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> shortcut2_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> shortcut2_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> shortcut2_out_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> shortcut2_out_stream2[ATTN_PARALLEL_TOKEN_NUM];

    /*LN1*/
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_temp_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_temp_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_temp_stream3[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_temp_stream4[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<ap_fixed<32, 10>> ln1_common_factor_A_stream[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<ap_fixed<32, 10>> ln1_common_factor_B_stream[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> ln1_out_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> ln1_out_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> ln1_q_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> ln1_q_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> ln1_k_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> ln1_k_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> ln1_v_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> ln1_v_stream2[ATTN_PARALLEL_TOKEN_NUM];

    /*Q*/
    hls::stream<parallel_t> q_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> q_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<int> q_temp_stream[PARALLEL_TOKEN_NUM];
    /*K*/
    hls::stream<parallel_t> k_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> k_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<int> k_temp_stream[PARALLEL_TOKEN_NUM];
    /*V*/
    hls::stream<parallel_t> v_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> v_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<int> v_temp_stream[PARALLEL_TOKEN_NUM];

    /*Q_KT */
    hls::stream<parallel_t> q_out_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> q_out_stream2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> q_stream1_for_r[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> q_stream2_for_r[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> q_stream1_int4[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> q_stream2_int4[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int, NUM_HEADS>> q_kt_n_temp_stream[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int8_t, NUM_HEADS>> q_kt_n_out_stream[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> k_stream_r1;
    hls::stream<parallel_t> k_stream_r2;
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> k_stream_r1_int4;
    hls::stream<hls::vector<ap_int<4>, PARALLEL_DIM>> k_stream_r2_int4;
    hls::stream<hls::vector<int, NUM_HEADS>> q_kt_r_temp_stream[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int8_t, NUM_HEADS>> q_kt_r_out_stream[ATTN_PARALLEL_TOKEN_NUM];

    /*RPE*/
    hls::stream<parallel_t> q_stream1_rpe_n[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> q_stream2_rpe_n[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> q_stream1_rpe_r[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> q_stream2_rpe_r[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<int> rpe_bias_stream_n[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<int> rpe_bias_stream_r[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int8_t, NUM_HEADS>> rpe_out_stream_n[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int8_t, NUM_HEADS>> rpe_out_stream_r[ATTN_PARALLEL_TOKEN_NUM];

    /*SOFTMAX*/
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_pass1_stream_n[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_pass1_stream_r[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_row_max_stream_n[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_row_max_stream_r[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_row_max_stream_global1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_row_max_stream_global2[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> softmax_exp_sum_inv_stream_n[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> softmax_exp_x_stream_n[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> softmax_exp_sum_inv_stream_r[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> softmax_exp_x_stream_r[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_stream_n[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_stream_r[ATTN_PARALLEL_TOKEN_NUM];
    /*V*/
    hls::stream<parallel_t> v_out_stream1[ATTN_PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> v_out_stream2[ATTN_PARALLEL_TOKEN_NUM];

    /*proj*/
    hls::stream<int> proj_temp_stream[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> proj_out_stream1[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> proj_out_stream2[PARALLEL_TOKEN_NUM];
    /*mlp1*/
    hls::stream<hls::vector<int, 4>> mlp1_temp_stream[PARALLEL_TOKEN_NUM];
    /*gelu*/
    hls::stream<parallel_t> gelu_out_stream1[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream2[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream3[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream4[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream5[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream6[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream7[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream8[PARALLEL_TOKEN_NUM];
    /*mlp2*/
    hls::stream<int> mlp2_temp_stream[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> mlp2_out_stream1[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> mlp2_out_stream2[PARALLEL_TOKEN_NUM];

    shortcut2<N_NUM>(
        in_stream1, in_stream2,
        shortcut1_stream1, shortcut1_stream2,
        in_temp_stream1, in_temp_stream2);
    LN_pass1(
        in_temp_stream1, in_temp_stream2,
        ln1_temp_stream1, ln1_temp_stream2, ln1_temp_stream3, ln1_temp_stream4,
        ln1_common_factor_A_stream, ln1_common_factor_B_stream,
        ln1_output_scale, ln1_in_scale_mask, ln1_input_scale_base);
    LN_pass2(
        ln1_temp_stream1, ln1_temp_stream2, ln1_temp_stream3, ln1_temp_stream4,
        ln1_out_stream1, ln1_out_stream2,
        ln1_common_factor_A_stream, ln1_common_factor_B_stream,
        ln1_weight, ln1_bias, ln1_a_sign);
    shortcut3<N_NUM>(
        ln1_out_stream1, ln1_out_stream2,
        ln1_q_stream1, ln1_q_stream2,
        ln1_k_stream1, ln1_k_stream2,
        ln1_v_stream1, ln1_v_stream2);
    qkv_proj_pass1_v3(q_weight, ln1_q_stream1, ln1_q_stream2, q_temp_stream);
    qkv_proj_pass2_v3(q_temp_stream, q_stream1, q_stream2, q_overall_scale);
    qkv_proj_pass1_v3(k_weight, ln1_k_stream1, ln1_k_stream2, k_temp_stream);
    qkv_proj_pass2_v3(k_temp_stream, k_stream1, k_stream2, k_overall_scale);
    qkv_proj_pass1_v3(v_weight, ln1_v_stream1, ln1_v_stream2, v_temp_stream);
    qkv_proj_pass2_v3(v_temp_stream, v_stream1, v_stream2, v_overall_scale);

    shortcut4<N_NUM>(
        q_stream1, q_stream2,
        q_out_stream1, q_out_stream2,
        q_stream1_for_r, q_stream2_for_r,
        q_stream1_rpe_n, q_stream2_rpe_n,
        q_stream1_rpe_r, q_stream2_rpe_r);

    requant_to_int4_parallel(q_stream1_for_r, q_stream2_for_r, q_stream1_int4, q_stream2_int4);
    Q_Kt_nxn_pass1_v3(q_out_stream1, q_out_stream2, k_stream1, k_stream2, q_kt_n_temp_stream);
    Q_Kt_nxn_pass2_v3(q_scale, k_scale, qkt_out_scale, attn_scale, q_kt_n_temp_stream, q_kt_n_out_stream);
    k_stream_r(reused_k_ptr, k_stream_r1, k_stream_r2);
    requant_to_int4(k_stream_r1, k_stream_r2, k_stream_r1_int4, k_stream_r2_int4);
    Q_Kt_nxr_pass1_v3(q_stream1_int4, q_stream2_int4, k_stream_r1_int4, k_stream_r2_int4, q_kt_r_temp_stream);
    Q_Kt_nxr_pass2_v3(q_scale, k_scale, qkt_out_scale, attn_scale, q_kt_r_temp_stream, q_kt_r_out_stream);

    relative_position_embedding_nxn_v3(
        q_stream1_rpe_n, q_stream2_rpe_n,
        keep_indices_onchip,
        y_relative_gmem1, x_relative_gmem1,
        rpe_bias_stream_n);
    relative_position_embedding_nxr_v3(
        q_stream1_rpe_r, q_stream2_rpe_r,
        non_keep_indices_onchip,
        y_relative_gmem2, x_relative_gmem2,
        rpe_bias_stream_r);
    relative_position_embedding_add_n(
        q_kt_n_out_stream,
        rpe_bias_stream_n,
        rpe_out_stream_n,
        qkt_out_scale, rpe_scale);
    relative_position_embedding_add_r(
        q_kt_r_out_stream,
        rpe_bias_stream_r,
        rpe_out_stream_r,
        qkt_out_scale, rpe_scale);

    softmax_pass1_nxn_v3(
        rpe_out_stream_n,
        softmax_pass1_stream_n,
        softmax_row_max_stream_n);
    softmax_pass1_nxr_v3(
        rpe_out_stream_r,
        softmax_pass1_stream_r,
        softmax_row_max_stream_r);

    softmax_merge_max(
        softmax_row_max_stream_n,
        softmax_row_max_stream_r,
        softmax_row_max_stream_global1,
        softmax_row_max_stream_global2);
    softmax_pass2_nxn(
        softmax_pass1_stream_n,
        softmax_row_max_stream_global1,
        softmax_exp_sum_inv_stream_n,
        softmax_exp_x_stream_n);
    softmax_pass2_nxr(
        softmax_pass1_stream_r,
        softmax_row_max_stream_global2,
        softmax_exp_sum_inv_stream_r,
        softmax_exp_x_stream_r);
    softmax_pass3_nxn(
        softmax_exp_x_stream_n,
        softmax_exp_sum_inv_stream_n,
        qlog_out_stream_n);
    softmax_pass3_nxr(
        softmax_exp_x_stream_r,
        softmax_exp_sum_inv_stream_r,
        qlog_out_stream_r);
    matmul_v(
        qlog_out_stream_n,
        qlog_out_stream_r,
        v_stream1, v_stream2,
        v_out_stream1, v_out_stream2,
        v_scale, v_out_scale);
    qkv_proj_pass1_v3(proj_weight, v_out_stream1, v_out_stream2, proj_temp_stream);
    qkv_proj_pass2_v3(proj_temp_stream, proj_out_stream1, proj_out_stream2, proj_overall_scale);
    add_shortcut_v3(
        proj_out_stream1, proj_out_stream2,
        shortcut1_stream1, shortcut1_stream2,
        shortcut1_out_stream1, shortcut1_out_stream2,
        proj_overall_scale, shortcut1_scale);
    shortcut2<N_NUM>(
        shortcut1_out_stream1, shortcut1_out_stream2,
        shortcut2_stream1, shortcut2_stream2,
        shortcut2_in_stream1, shortcut2_in_stream2);
    mlp1_v3(mlp1_weight, shortcut2_in_stream1, shortcut2_in_stream2, mlp1_temp_stream);
    gelu(mlp1_temp_stream,
         gelu_out_stream1, gelu_out_stream2, gelu_out_stream3, gelu_out_stream4,
         gelu_out_stream5, gelu_out_stream6, gelu_out_stream7, gelu_out_stream8,
         gelu_output_scale, gelu_input_scale);
    mlp2_pass1_v3(mlp2_weight,
                  gelu_out_stream1, gelu_out_stream2, gelu_out_stream3, gelu_out_stream4,
                  gelu_out_stream5, gelu_out_stream6, gelu_out_stream7, gelu_out_stream8,
                  mlp2_temp_stream);
    mlp2_pass2_v3(mlp2_temp_stream, mlp2_out_stream1, mlp2_out_stream2, mlp2_overall_scale);
    add_shortcut_v3(
        mlp2_out_stream1, mlp2_out_stream2,
        shortcut2_stream1, shortcut2_stream2,
        out_stream1, out_stream2,
        mlp2_overall_scale, shortcut2_scale);
}

void Vitdet_v3(
    ap_int<72> proj_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> mlp1_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> mlp2_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],

    ap_fixed<32, 10> proj_overall_scale,
    ap_fixed<32, 10> gelu_input_scale,
    ap_fixed<32, 10> gelu_output_scale,
    ap_fixed<32, 10> mlp2_overall_scale,

    hls::stream<parallel_t> input_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream2[PARALLEL_TOKEN_NUM])
{
#pragma HLS ARRAY_PARTITION variable = proj_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 3
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 3

    hls::stream<int> proj_temp_stream[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> proj_out_stream1[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> proj_out_stream2[PARALLEL_TOKEN_NUM];

    hls::stream<hls::vector<int, 4>> mlp1_temp_stream[PARALLEL_TOKEN_NUM];

    hls::stream<parallel_t> gelu_out_stream1[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream2[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream3[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream4[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream5[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream6[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream7[PARALLEL_TOKEN_NUM];
    hls::stream<parallel_t> gelu_out_stream8[PARALLEL_TOKEN_NUM];

    hls::stream<int> mlp2_temp_stream[PARALLEL_TOKEN_NUM];

    qkv_proj_pass1_v3(proj_weight, input_stream1, input_stream2, proj_temp_stream);
    qkv_proj_pass2_v3(proj_temp_stream, proj_out_stream1, proj_out_stream2, proj_overall_scale);
    mlp1_v3(mlp1_weight, proj_out_stream1, proj_out_stream2, mlp1_temp_stream);
    gelu(mlp1_temp_stream,
         gelu_out_stream1, gelu_out_stream2, gelu_out_stream3, gelu_out_stream4,
         gelu_out_stream5, gelu_out_stream6, gelu_out_stream7, gelu_out_stream8,
         gelu_output_scale, gelu_input_scale);
    mlp2_pass1_v3(mlp2_weight,
                  gelu_out_stream1, gelu_out_stream2, gelu_out_stream3, gelu_out_stream4,
                  gelu_out_stream5, gelu_out_stream6, gelu_out_stream7, gelu_out_stream8,
                  mlp2_temp_stream);
    mlp2_pass2_v3(mlp2_temp_stream, out_stream1, out_stream2, mlp2_overall_scale);
}




void relative_position_embedding_pass1(
    hls::stream<parallel_t>& q_stream_n1,
    hls::stream<parallel_t>& q_stream_n2,
    const int keep_indices_onchip[N_NUM],
    const axi_bus_t *y_relative_gmem,
    const axi_bus_t *x_relative_gmem,
    hls::stream<hls::vector<int,NUM_HEADS>>& x_relative,
    hls::stream<hls::vector<int,NUM_HEADS>>& y_relative)
{
#pragma HLS INTERFACE m_axi port = y_relative_gmem offset = slave bundle = gmem0 depth = 296352
#pragma HLS INTERFACE m_axi port = x_relative_gmem offset = slave bundle = gmem1 depth = 296352
#pragma HLS ARRAY_PARTITION variable = keep_indices_onchip complete dim = 1

    static constexpr int RELATIVE_ARRAY_SIZE = ceildiv(HEAD_DIM, 9);
    // BRAM 存储（pack 格式）
    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> y_relative_uram[H][H];
#pragma HLS BIND_STORAGE variable = y_relative_uram type = RAM_T2P impl = BRAM

    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> x_relative_uram[W][W];
#pragma HLS BIND_STORAGE variable = x_relative_uram type = RAM_T2P impl = BRAM

    // ---------------- Load y_relative into BRAM ----------------
LOAD_Y_REL:
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < H; ++j) {
#pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
#pragma HLS LOOP_FLATTEN
            hls::vector<int8_t, HEAD_DIM> temp_y_vec;
            for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k) {
#pragma HLS PIPELINE II = 1
                constexpr int head_axi = (HEAD_DIM / ELEMENT_PER_AXI);
                int axi_addr = (i * H + j) * head_axi + k;
                axi_bus_t axi_word = y_relative_gmem[axi_addr];
                for (int l = 0; l < ELEMENT_PER_AXI; ++l) {
#pragma HLS UNROLL
                    temp_y_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
                }
            }
            vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_y_vec, y_relative_uram[i][j]);
        }
    }

    // ---------------- Load x_relative into BRAM ----------------
LOAD_X_REL:
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) {
#pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
#pragma HLS LOOP_FLATTEN
            hls::vector<int8_t, HEAD_DIM> temp_x_vec;
            for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k) {
#pragma HLS PIPELINE II = 1
                constexpr int head_axi = (HEAD_DIM / ELEMENT_PER_AXI);
                int axi_addr = (i * W + j) * head_axi + k;
                axi_bus_t axi_word = x_relative_gmem[axi_addr];
                for (int l = 0; l < ELEMENT_PER_AXI; ++l) {
#pragma HLS UNROLL
                    temp_x_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
                }
            }
            vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_x_vec, x_relative_uram[i][j]);
        }
    }

    // ---------------- Process each retained Q (N_NUM) ----------------
TOKEN_LOOP:
    for (int t = 0; t < N_NUM; ++t) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = N_NUM
        // 读取 Q 的两半
        parallel_t q_half1 = q_stream_n1.read();
        parallel_t q_half2 = q_stream_n2.read();

        // 重构 NUM_HEADS x HEAD_DIM 的 q_heads
        ap_int<8> q_heads[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_heads complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_heads complete dim = 2

    FILL_Q_HALF1:
        for (int p = 0; p < PARALLEL_DIM; ++p) {
#pragma HLS UNROLL
            int gidx = p;
            int head_idx = gidx / HEAD_DIM;
            int dim_idx = gidx % HEAD_DIM;
            q_heads[head_idx][dim_idx] = q_half1[p];
        }
    FILL_Q_HALF2:
        for (int p = 0; p < PARALLEL_DIM; ++p) {
#pragma HLS UNROLL
            int gidx = p + PARALLEL_DIM;
            int head_idx = gidx / HEAD_DIM;
            int dim_idx = gidx % HEAD_DIM;
            q_heads[head_idx][dim_idx] = q_half2[p];
        }

        // q 的全局位置由 keep_indices_onchip 给出（q 是稀疏的）
        const int q_global_idx = keep_indices_onchip[t];
        const int h_q = q_global_idx / W;
        const int w_q = q_global_idx % W;

        // 对 k = 0..H-1（同时代表 y 的 row 和 x 的 col）进行计算
    LOOP_K_HW:
        for (int k = 0; k < H; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = H max = H
            // 从 BRAM 解包 y_rel (h_q, k) 与 x_rel (w_q, k)
            hls::vector<int8_t, HEAD_DIM> y_rel_vec;
            hls::vector<int8_t, HEAD_DIM> x_rel_vec;
            storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(y_relative_uram[h_q][k], y_rel_vec);
            storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(x_relative_uram[w_q][k], x_rel_vec);

            // 转为 ap_int<8>
            ap_int<8> y_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = y_rel_unpacked complete
            ap_int<8> x_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = x_rel_unpacked complete

        UNPACK_REL:
            for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS UNROLL
                y_rel_unpacked[d] = y_rel_vec[d];
                x_rel_unpacked[d] = x_rel_vec[d];
            }

            // 对每个 head 并行计算 dual dot (y_rel · q_head, x_rel · q_head)
            hls::vector<int, NUM_HEADS> y_out_vec;
            hls::vector<int, NUM_HEADS> x_out_vec;
#pragma HLS ARRAY_PARTITION variable = y_out_vec complete
#pragma HLS ARRAY_PARTITION variable = x_out_vec complete

        LOOP_HEADS:
            for (int hh = 0; hh < NUM_HEADS; ++hh) {
#pragma HLS UNROLL
                int y_bias = 0;
                int x_bias = 0;
                // 一次 dual_dot 同时得到 y_bias 和 x_bias（最优利用 DSP）
                dual_dot_product_int8<HEAD_DIM>(
                    y_rel_unpacked,   // a
                    x_rel_unpacked,   // b
                    q_heads[hh],      // w (q for this head)
                    y_bias,
                    x_bias
                );
                y_out_vec[hh] = y_bias;
                x_out_vec[hh] = x_bias;
            }

            // 输出：x_relative 然后 y_relative（每个 k 对应一个向量）
            x_relative.write(x_out_vec);
            y_relative.write(y_out_vec);
        } // end LOOP_K_HW
    } // end TOKEN_LOOP
}


// ----------------------------
// relative_position_embedding_pass2_nxn
// 处理 new-q x new-k（q 为稀疏 N_NUM，k 从 keep_indices_onchip 长度 N_NUM）
// 输入：x_relative_stream, y_relative_stream（单一路，顺序 q 外层 k 内层）
//        keep_indices_onchip[N_NUM]
//        qkt_streams[bank]（每个 bank 的 q·k int8 流，顺序：for qidx: for kidx: emit）
// 输出：output_streams[bank]
// ----------------------------
void relative_position_embedding_pass2_nxn(
    hls::stream<hls::vector<int, NUM_HEADS>>& x_relative_stream,
    hls::stream<hls::vector<int, NUM_HEADS>>& y_relative_stream,
    const int keep_indices_onchip[N_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> qkt_streams[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> output_streams[ATTN_PARALLEL_TOKEN_NUM],
    const float S_qkt,
    const float S_bias)
{
#pragma HLS ARRAY_PARTITION variable = keep_indices_onchip complete dim = 1
#pragma HLS INLINE off

    // 每个 q 只缓存 H 个向量；为避免不同 bank 并行读写冲突，我们在 bank 维复制
    hls::vector<int, NUM_HEADS> x_row[ATTN_PARALLEL_TOKEN_NUM][H];
#pragma HLS ARRAY_PARTITION variable = x_row complete dim = 1
    hls::vector<int, NUM_HEADS> y_row[ATTN_PARALLEL_TOKEN_NUM][H];
#pragma HLS ARRAY_PARTITION variable = y_row complete dim = 1

    const float S_out = (S_qkt > S_bias) ? S_qkt : S_bias;
    const float inv_S_out = 1.0f / S_out;

    // 按 q 流式处理：对每个 q，先读入 H 个 (x,y)，然后对该 q 内执行所有 k 的计算并输出
Q_LOOP:
    for (int qidx = 0; qidx < N_NUM; ++qidx) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = N_NUM
        // 1) 读取该 q 的 H 个 (x,y)，并复制到各 bank（UNROLL 复制）
    READ_ROW:
        for (int k = 0; k < H; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = H
            hls::vector<int, NUM_HEADS> x_vec = x_relative_stream.read();
            hls::vector<int, NUM_HEADS> y_vec = y_relative_stream.read();
        REPLICATE_BANK:
            for (int b = 0; b < ATTN_PARALLEL_TOKEN_NUM; ++b) {
#pragma HLS UNROLL
                x_row[b][k] = x_vec;
                y_row[b][k] = y_vec;
            }
        }

        // 2) 对于当前 q，遍历所有被保留的 k（kidx in 0..N_NUM-1），计算并输出
    INNER_K_LOOP:
        for (int kidx = 0; kidx < N_NUM; ++kidx) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = N_NUM
            const int k_global = keep_indices_onchip[kidx];
            const int h_k = k_global / W; // 对应 y_row 索引
            const int w_k = k_global % W; // 对应 x_row 索引

        PROCESS_BANKS:
            for (int b = 0; b < ATTN_PARALLEL_TOKEN_NUM; ++b) {
#pragma HLS UNROLL
                // 2.1 读取 q·k（量化 int8 per head）
                hls::vector<int8_t, NUM_HEADS> qkt_vec = qkt_streams[b].read();

                // 2.2 从本 q 的小缓存中取得对应的 x,y 向量
                hls::vector<int, NUM_HEADS> x_vec_b = x_row[b][w_k];
                hls::vector<int, NUM_HEADS> y_vec_b = y_row[b][h_k];

                // 2.3 反量化 + 相加 + 再量化（与 relative_position_embedding_add 一致）
                hls::vector<int8_t, NUM_HEADS> out_vec;
#pragma HLS ARRAY_PARTITION variable = out_vec complete
            HEAD_LOOP:
                for (int hh = 0; hh < NUM_HEADS; ++hh) {
#pragma HLS UNROLL
                    int bias_int = (int)x_vec_b[hh] + (int)y_vec_b[hh];

                    float qkt_float = (float)qkt_vec[hh] * S_qkt;
                    float bias_float = (float)bias_int * S_bias;
                    float sum_float = qkt_float + bias_float;

                    float requant = sum_float * inv_S_out;
                    int32_t rounded = (int32_t)roundf(requant);

                    rounded = clip_to_int8(rounded);
                    out_vec[hh] = (int8_t)rounded;
                }

                // 2.4 输出
                output_streams[b].write(out_vec);
            } // end PROCESS_BANKS
        } // end INNER_K_LOOP
    } // end Q_LOOP
}

void relative_position_embedding_pass2_nxr(
    hls::stream<hls::vector<int, NUM_HEADS>>& x_relative_stream,
    hls::stream<hls::vector<int, NUM_HEADS>>& y_relative_stream,
    const int non_keep_indices_onchip[R_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> qkt_streams[ATTN_PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> output_streams[ATTN_PARALLEL_TOKEN_NUM],
    const float S_qkt,
    const float S_bias)
{
#pragma HLS ARRAY_PARTITION variable = non_keep_indices_onchip complete dim = 1
#pragma HLS INLINE off

    // 每个 q 只缓存 H 个向量；为避免不同 bank 并行读写冲突，我们在 bank 维复制
    hls::vector<int, NUM_HEADS> x_row[ATTN_PARALLEL_TOKEN_NUM][H];
#pragma HLS ARRAY_PARTITION variable = x_row complete dim = 1
    hls::vector<int, NUM_HEADS> y_row[ATTN_PARALLEL_TOKEN_NUM][H];
#pragma HLS ARRAY_PARTITION variable = y_row complete dim = 1

    const float S_out = (S_qkt > S_bias) ? S_qkt : S_bias;
    const float inv_S_out = 1.0f / S_out;

    // 按 q 流式处理：对每个 q，先读入 H 个 (x,y)，然后对该 q 内执行所有 k 的计算并输出
Q_LOOP:
    for (int qidx = 0; qidx < N_NUM; ++qidx) {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
        // 1) 读取该 q 的 H 个 (x,y)，并复制到各 bank（UNROLL 复制）
    READ_ROW:
        for (int k = 0; k < H; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = H
            hls::vector<int, NUM_HEADS> x_vec = x_relative_stream.read();
            hls::vector<int, NUM_HEADS> y_vec = y_relative_stream.read();
        REPLICATE_BANK:
            for (int b = 0; b < ATTN_PARALLEL_TOKEN_NUM; ++b) {
#pragma HLS UNROLL
                x_row[b][k] = x_vec;
                y_row[b][k] = y_vec;
            }
        }

        // 2) 对于当前 q，遍历所有被保留的 k（kidx in 0..N_NUM-1），计算并输出
    INNER_K_LOOP:
        for (int kidx = 0; kidx < R_NUM; ++kidx) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM
            const int k_global = non_keep_indices_onchip[kidx];
            const int h_k = k_global / W; // 对应 y_row 索引
            const int w_k = k_global % W; // 对应 x_row 索引

        PROCESS_BANKS:
            for (int b = 0; b < ATTN_PARALLEL_TOKEN_NUM; ++b) {
#pragma HLS UNROLL
                // 2.1 读取 q·k（量化 int8 per head）
                hls::vector<int8_t, NUM_HEADS> qkt_vec = qkt_streams[b].read();

                // 2.2 从本 q 的小缓存中取得对应的 x,y 向量
                hls::vector<int, NUM_HEADS> x_vec_b = x_row[b][w_k];
                hls::vector<int, NUM_HEADS> y_vec_b = y_row[b][h_k];

                // 2.3 反量化 + 相加 + 再量化（与 relative_position_embedding_add 一致）
                hls::vector<int8_t, NUM_HEADS> out_vec;
#pragma HLS ARRAY_PARTITION variable = out_vec complete
            HEAD_LOOP:
                for (int hh = 0; hh < NUM_HEADS; ++hh) {
#pragma HLS UNROLL
                    int bias_int = (int)x_vec_b[hh] + (int)y_vec_b[hh];

                    float qkt_float = (float)qkt_vec[hh] * S_qkt;
                    float bias_float = (float)bias_int * S_bias;
                    float sum_float = qkt_float + bias_float;

                    float requant = sum_float * inv_S_out;
                    int32_t rounded = (int32_t)roundf(requant);

                    rounded = clip_to_int8(rounded);
                    out_vec[hh] = (int8_t)rounded;
                }

                // 2.4 输出
                output_streams[b].write(out_vec);
            } // end PROCESS_BANKS
        } // end INNER_K_LOOP
    } // end Q_LOOP
}






