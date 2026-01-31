#include <ap_int.h>
#include <hls_vector.h>
#include <hls_stream.h>
#include <cstdint>
#include "common.h"

void load_qkv_proj_weight(
    const axi_bus_t *ptr,
    ap_int<72> weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)])
{
#pragma HLS INTERFACE m_axi port = ptr offset = slave bundle = gmem0 depth = 4096
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
    int8_t token_cache[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = token_cache complete dim = 1
    for (int i = 0; i < TOKEN_DIM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
#pragma HLS PIPELINE II = ceildiv(TOKEN_DIM, ELEMENT_PER_AXI)
        for (int j = 0; j < ceildiv(TOKEN_DIM, ELEMENT_PER_AXI); j++)
        {
#pragma HLS PIPELINE II = 1
            int base_addr = i * ceildiv(TOKEN_DIM, ELEMENT_PER_AXI) + j;
            axi_bus_t data = ptr[base_addr];
            for (int t = 0; t < ELEMENT_PER_AXI; t++)
            {
#pragma HLS UNROLL
                if (j * ELEMENT_PER_AXI + t >= TOKEN_DIM)
                    break;
                token_cache[j * ELEMENT_PER_AXI + t] = data[t];
            }
        }
        for (int j = 0; j < ceildiv(TOKEN_DIM, 9); j++)
        {
#pragma HLS UNROLL
            ap_int<72> packed_val[1];
            hls::vector<int8_t, 9> temp_array;
            for (int t = 0; t < 9; t++)
            {
#pragma HLS UNROLL
                if (j * 9 + t < TOKEN_DIM)
                {
                    temp_array[t] = token_cache[j * 9 + t];
                }
                else
                {
                    temp_array[t] = 0;
                }
            }
            vector2storage<72, 1, 9>(temp_array, packed_val);
            weight[i][j] = packed_val[0];
        }
    }
}
void load_mlp_weight(
    const axi_bus_t *ptr,
    ap_int<72> weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)])
{
#pragma HLS INTERFACE m_axi port = ptr offset = slave bundle = gmem0 depth = 4096
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 3
    int8_t token_cache[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = token_cache complete dim = 1

    for (int i = 0; i < TOKEN_DIM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
        for (int tk = 0; tk < 4; tk++)
        {
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = ceildiv(TOKEN_DIM, ELEMENT_PER_AXI)
            for (int j = 0; j < ceildiv(TOKEN_DIM, ELEMENT_PER_AXI); j++)
            {
#pragma HLS PIPELINE II = 1
                int base_addr = i * ceildiv(TOKEN_DIM, ELEMENT_PER_AXI) + j;
                axi_bus_t data = ptr[base_addr];
                for (int t = 0; t < ELEMENT_PER_AXI; t++)
                {
#pragma HLS UNROLL
                    if (j * ELEMENT_PER_AXI + t >= TOKEN_DIM)
                        break;
                    token_cache[j * ELEMENT_PER_AXI + t] = data[t];
                }
            }
            for (int j = 0; j < ceildiv(TOKEN_DIM, 9); j++)
            {
#pragma HLS UNROLL
                ap_int<72> packed_val[1];
                hls::vector<int8_t, 9> temp_array;
                for (int t = 0; t < 9; t++)
                {
#pragma HLS UNROLL
                    if (j * 9 + t < TOKEN_DIM)
                    {
                        temp_array[t] = token_cache[j * 9 + t];
                    }
                    else
                    {
                        temp_array[t] = 0;
                    }
                }
                vector2storage<72, 1, 9>(temp_array, packed_val);
                weight[i][tk][j] = packed_val[0];
            }
        }
    }
}
void consume_all_weights_for_testing(
    // ---- URAM Weights ----
    const ap_int<72> q_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    const ap_int<72> k_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    const ap_int<72> v_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    const ap_int<72> proj_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    const ap_int<72> mlp1_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    const ap_int<72> mlp2_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    // ---- BRAM LN Params ----
    const ap_uint<4> ln1_in_scale_mask[TOKEN_DIM],
    const ap_fixed<32, 10> ln1_weight[TOKEN_DIM],
    const ap_fixed<32, 10> ln1_bias[TOKEN_DIM],
    const ap_uint<4> ln2_in_scale_mask[TOKEN_DIM],
    const ap_fixed<32, 10> ln2_weight[TOKEN_DIM],
    const ap_fixed<32, 10> ln2_bias[TOKEN_DIM],
    // ---- Output ----
    ap_int<128> *checksum_output_ptr)
{
    // 使用一个足够宽的累加器来防止溢出
    ap_int<128> accumulator = 0;

// 1. 消耗 LayerNorm 参数 (BRAM)
CONSUME_LN:
    for (int i = 0; i < TOKEN_DIM; ++i)
    {
#pragma HLS PIPELINE II = 1
        // 累加 ln1 参数
        accumulator += ln1_in_scale_mask[i];
        // 将 ap_fixed 的位模式重新解释为整数进行累加
        accumulator += ln1_weight[i].range(31, 0);
        accumulator += ln1_bias[i].range(31, 0);

        // 累加 ln2 参数
        accumulator += ln2_in_scale_mask[i];
        accumulator += ln2_weight[i].range(31, 0);
        accumulator += ln2_bias[i].range(31, 0);
    }

// 2. 消耗 q_weight (URAM)
CONSUME_Q:
    for (int i = 0; i < TOKEN_DIM; ++i)
    {
        for (int j = 0; j < ceildiv(TOKEN_DIM, 9); ++j)
        {
#pragma HLS PIPELINE II = 1
            accumulator += q_weight[i][j];
        }
    }

// 3. 消耗 k_weight (URAM)
CONSUME_K:
    for (int i = 0; i < TOKEN_DIM; ++i)
    {
        for (int j = 0; j < ceildiv(TOKEN_DIM, 9); ++j)
        {
#pragma HLS PIPELINE II = 1
            accumulator += k_weight[i][j];
        }
    }

// 4. 消耗 v_weight (URAM)
CONSUME_V:
    for (int i = 0; i < TOKEN_DIM; ++i)
    {
        for (int j = 0; j < ceildiv(TOKEN_DIM, 9); ++j)
        {
#pragma HLS PIPELINE II = 1
            accumulator += v_weight[i][j];
        }
    }

// 5. 消耗 proj_weight (URAM)
CONSUME_PROJ:
    for (int i = 0; i < TOKEN_DIM; ++i)
    {
        for (int j = 0; j < ceildiv(TOKEN_DIM, 9); ++j)
        {
#pragma HLS PIPELINE II = 1
            accumulator += proj_weight[i][j];
        }
    }

// 6. 消耗 mlp1_weight (URAM)
CONSUME_MLP1:
    for (int i = 0; i < TOKEN_DIM; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            for (int k = 0; k < ceildiv(TOKEN_DIM, 9); ++k)
            {
#pragma HLS PIPELINE II = 1
                accumulator += mlp1_weight[i][j][k];
            }
        }
    }

// 7. 消耗 mlp2_weight (URAM)
CONSUME_MLP2:
    for (int i = 0; i < TOKEN_DIM; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            for (int k = 0; k < ceildiv(TOKEN_DIM, 9); ++k)
            {
#pragma HLS PIPELINE II = 1
                accumulator += mlp2_weight[i][j][k];
            }
        }
    }

    // 将最终的累加和写入输出指针
    checksum_output_ptr[0] = accumulator;
}

void vitdet_top(
    const axi_bus_t *wq_bus,
    const axi_bus_t *wk_bus,
    const axi_bus_t *wv_bus,
    const axi_bus_t *wproj_bus,
    const axi_bus_t *wmlp1_bus,
    const axi_bus_t *wmlp2_bus,
    const ap_uint<4> *ln1_in_scale_mask_bus,
    const ap_fixed<32, 10> *ln1_weight_bus,
    const ap_fixed<32, 10> *ln1_bias_bus,
    const ap_uint<4> *ln2_in_scale_mask_bus,
    const ap_fixed<32, 10> *ln2_weight_bus,
    const ap_fixed<32, 10> *ln2_bias_bus,
    const axi_bus_t *reused_q_ptr,
    const axi_bus_t *reused_k_ptr,
    const axi_bus_t *x_relative1,
    const axi_bus_t *y_relative1,
    const axi_bus_t *x_relative2,
    const axi_bus_t *y_relative2,
    axi_bus_t *new_q_ptr,
    axi_bus_t *new_k_ptr,
    const int8_t *prev_attn_map,
    hls::vector<ap_fixed<32, 4>, AXIS_DATA_WIDTH / 32> *new_attn_map,
    ap_int<128> *test_ptr)
{
#pragma HLS INTERFACE m_axi port = ln1_in_scale_mask_bus offset = slave bundle = gmem0 depth = 4096
#pragma HLS INTERFACE m_axi port = ln1_weight_bus offset = slave bundle = gmem0 depth = 4096
#pragma HLS INTERFACE m_axi port = ln1_bias_bus offset = slave bundle = gmem0 depth = 4096
#pragma HLS INTERFACE m_axi port = ln2_in_scale_mask_bus offset = slave bundle = gmem0 depth = 4096
#pragma HLS INTERFACE m_axi port = ln2_weight_bus offset = slave bundle = gmem0 depth = 4096
#pragma HLS INTERFACE m_axi port = ln2_bias_bus offset = slave bundle = gmem0 depth = 4096
#pragma HLS INTERFACE m_axi port = wq_bus offset = slave bundle = gmem1 depth = 4096
#pragma HLS INTERFACE m_axi port = wk_bus offset = slave bundle = gmem1 depth = 4096
#pragma HLS INTERFACE m_axi port = wv_bus offset = slave bundle = gmem1 depth = 4096
#pragma HLS INTERFACE m_axi port = wproj_bus offset = slave bundle = gmem1 depth = 4096
#pragma HLS INTERFACE m_axi port = wmlp1_bus offset = slave bundle = gmem1 depth = 4096
#pragma HLS INTERFACE m_axi port = wmlp2_bus offset = slave bundle = gmem1 depth = 4096

#pragma HLS INTERFACE m_axi port = prev_attn_map offset = slave bundle = gmem2
#pragma HLS INTERFACE m_axi port = new_attn_map offset = slave bundle = gmem3
#pragma HLS INTERFACE m_axi port = new_q_ptr offset = slave bundle = gmem4
#pragma HLS INTERFACE m_axi port = new_k_ptr offset = slave bundle = gmem5
#pragma HLS INTERFACE m_axi port = x_relative1 offset = slave bundle = gmem6
#pragma HLS INTERFACE m_axi port = y_relative1 offset = slave bundle = gmem7
#pragma HLS INTERFACE m_axi port = x_relative2 offset = slave bundle = gmem8
#pragma HLS INTERFACE m_axi port = y_relative2 offset = slave bundle = gmem9
#pragma HLS INTERFACE m_axi port = reused_q_ptr offset = slave bundle = gmem10
#pragma HLS INTERFACE m_axi port = reused_k_ptr offset = slave bundle = gmem11

#pragma HLS INTERFACE m_axi port = test_ptr offset = slave bundle = gmem12

    ap_uint<4> ln1_in_scale_mask[TOKEN_DIM];
    ap_fixed<32, 10> ln1_weight[TOKEN_DIM];
    ap_fixed<32, 10> ln1_bias[TOKEN_DIM];
    ap_uint<4> ln2_in_scale_mask[TOKEN_DIM];
    ap_fixed<32, 10> ln2_weight[TOKEN_DIM];
    ap_fixed<32, 10> ln2_bias[TOKEN_DIM];
#pragma HLS BIND_STORAGE variable = ln1_in_scale_mask type = RAM_2P impl = bram
#pragma HLS BIND_STORAGE variable = ln1_weight type = RAM_2P impl = bram
#pragma HLS BIND_STORAGE variable = ln1_bias type = RAM_2P impl = bram
#pragma HLS BIND_STORAGE variable = ln2_in_scale_mask type = RAM_2P impl = bram
#pragma HLS BIND_STORAGE variable = ln2_weight type = RAM_2P impl = bram
#pragma HLS BIND_STORAGE variable = ln2_bias type = RAM_2P impl = bram
load_ln:
    for (int i = 0; i < TOKEN_DIM; i++)
    {
#pragma HLS PIPELINE II = 1
        ln1_in_scale_mask[i] = ln1_in_scale_mask_bus[i];
    }
    for (int i = 0; i < TOKEN_DIM; i++)
    {
#pragma HLS PIPELINE II = 1
        ln1_weight[i] = ln1_weight_bus[i];
    }
    for (int i = 0; i < TOKEN_DIM; i++)
    {
#pragma HLS PIPELINE II = 1
        ln1_bias[i] = ln1_bias_bus[i];
    }
    for (int i = 0; i < TOKEN_DIM; i++)
    {
#pragma HLS PIPELINE II = 1
        ln2_in_scale_mask[i] = ln2_in_scale_mask_bus[i];
    }
    for (int i = 0; i < TOKEN_DIM; i++)
    {
#pragma HLS PIPELINE II = 1
        ln2_weight[i] = ln2_weight_bus[i];
    }
    for (int i = 0; i < TOKEN_DIM; i++)
    {
#pragma HLS PIPELINE II = 1
        ln2_bias[i] = ln2_bias_bus[i];
    }

load_linear:
    ap_int<72> q_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)];
#pragma HLS ARRAY_PARTITION variable = q_weight complete dim = 2
#pragma HLS BIND_STORAGE variable = q_weight type = RAM_1P impl = uram
    ap_int<72> k_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)];
#pragma HLS ARRAY_PARTITION variable = k_weight complete dim = 2
#pragma HLS BIND_STORAGE variable = k_weight type = RAM_1P impl = uram
    ap_int<72> v_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)];
#pragma HLS ARRAY_PARTITION variable = v_weight complete dim = 2
#pragma HLS BIND_STORAGE variable = k_weight type = RAM_1P impl = uram
    ap_int<72> proj_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)];
#pragma HLS ARRAY_PARTITION variable = proj_weight complete dim = 2
#pragma HLS BIND_STORAGE variable = proj_weight type = RAM_1P impl = uram
    ap_int<72> mlp1_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)];
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 3
#pragma HLS BIND_STORAGE variable = mlp1_weight type = RAM_1P impl = uram
    ap_int<72> mlp2_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)];
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 3
#pragma HLS BIND_STORAGE variable = mlp2_weight type = RAM_1P impl = uram
    load_qkv_proj_weight(wq_bus, q_weight);
    load_qkv_proj_weight(wk_bus, k_weight);
    load_qkv_proj_weight(wv_bus, v_weight);
    load_qkv_proj_weight(wproj_bus, proj_weight);
    load_mlp_weight(wmlp1_bus, mlp1_weight);
    load_mlp_weight(wmlp2_bus, mlp2_weight);
    consume_all_weights_for_testing(
        // URAM arrays
        q_weight,
        k_weight,
        v_weight,
        proj_weight,
        mlp1_weight,
        mlp2_weight,
        // BRAM arrays
        ln1_in_scale_mask,
        ln1_weight,
        ln1_bias,
        ln2_in_scale_mask,
        ln2_weight,
        ln2_bias,
        // Output pointer
        test_ptr);
}
void mul_token_64(const int8_t token_a[HEAD_DIM],
                  const int8_t token_b[HEAD_DIM],
                  ap_int<22> &final_sum)
{
#pragma HLS inline

    ap_int<21> sum = 0;

dot_product_loop:
    for (int i = 0; i < HEAD_DIM; i++)
    {
#pragma HLS unroll
        sum += token_a[i] * token_b[i];
    }

    final_sum = sum;
}
void Q_Kt_r(
    // Q, K 输入流
    hls::stream<parallel_t> &q_stream_r1,
    hls::stream<parallel_t> &q_stream_r2,
    hls::stream<parallel_t> &k_stream_n1,
    hls::stream<parallel_t> &k_stream_n2,
    // 标量参数
    float q_scale, float k_scale, float out_scale, float attn_scale,
    // 输出流
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &out_stream)
{
    // DATAFLOW pragma应放在调用此函数的更高层级函数中。

    // --- 预计算 ---
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 4> overall_scale_fixed = overall_scale;
    // --- K矩阵的片上缓存 (URAM) ---
    static storage_uram_t k_matrix_cache[N_NUM][2];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 3
    // =================================================================================
    // 阶段 1: 填充K矩阵缓存 (逻辑不变)
    // =================================================================================
load_k_matrix_cache:
    for (int i = 0; i < N_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
#pragma HLS PIPELINE II = 1
        parallel_t temp_vec1 = k_stream_n1.read();
        parallel_t temp_vec2 = k_stream_n2.read();
        storage_uram_t temp_storage1;
        storage_uram_t temp_storage2;
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec1, temp_storage1);
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec2, temp_storage2);
        k_matrix_cache[i][0] = temp_storage1;
        k_matrix_cache[i][1] = temp_storage2;
    }

    // =================================================================================
    // 阶段 2: 流式处理Q，并与缓存的K计算
    // =================================================================================
query_loop:
    for (int i = 0; i < R_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM

        // --- 步骤 2.1: 流式读取一个Q向量到本地缓存 ---
        parallel_t q_local_cache[2];
#pragma HLS ARRAY_PARTITION variable = q_local_cache complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_local_cache complete dim = 2
        q_local_cache[0] = q_stream_r1.read();
        q_local_cache[1] = q_stream_r2.read();

        // --- 步骤 2.3: 遍历缓存的K矩阵，计算Q @ K^T ---
    key_loop:
        for (int j = 0; j < N_NUM; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
#pragma HLS PIPELINE II = 1
            // 2.3.1: 初始化当前(Q,K)对的累加器
            int32_t dot_prod_total[NUM_HEADS];
            int32_t sum_k_total[NUM_HEADS];
#pragma HLS ARRAY_PARTITION variable = dot_prod_total complete dim = 1
#pragma HLS ARRAY_PARTITION variable = sum_k_total complete dim = 1

        init_accumulators:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                dot_prod_total[h] = 0;
                sum_k_total[h] = 0;
            }

            // 2.3.2: 按特征块流水线化地进行乘加累积
            int8_t q_token[TOKEN_DIM];
            int8_t k_token[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_token complete dim = 1
        vector2array:
            for (int f = 0; f < 2; ++f)
            {
#pragma HLS UNROLL
                parallel_t q_chunk = q_local_cache[f];
                storage_uram_t k_chunk_uram = k_matrix_cache[j][f];
                parallel_t k_chunk;
                storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_chunk_uram, k_chunk);
                for (int t = 0; t < PARALLEL_DIM; t++)
                {
                    q_token[f * PARALLEL_DIM + t] = q_chunk[t];
                    k_token[f * PARALLEL_DIM + t] = k_chunk[t];
                }
            }
            const int head_per_chunk = ceildiv(TOKEN_DIM, HEAD_DIM);
        dot_product_unroll:
            for (int l = 0; l < head_per_chunk; ++l)
            {
#pragma HLS UNROLL
                int sum_k_head = 0;
                int dot_prod_total_head = 0;
#pragma HLS BIND_OP variable = dot_prod_total_head op = mul impl = dsp latency = 3
#pragma HLS BIND_OP variable = dot_prod_total_head op = add impl = dsp latency = 3
                for (int h = 0; h < HEAD_DIM; h++)
                {
#pragma HLS UNROLL
                    int idx = l * HEAD_DIM + h;
                    int8_t q_val = q_token[idx];
                    int8_t k_val = k_token[idx];
                    dot_prod_total_head += q_val * k_val;
                    sum_k_head += k_val;
                }
                dot_prod_total[l] = dot_prod_total_head;
                sum_k_total[l] = sum_k_head;
            }

            // 2.3.3: (累加完成) 执行量化、打包并输出
            hls::vector<int8_t, NUM_HEADS> qkt_vec;
        quantize_and_pack:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                int32_t dot_prod_corrected = dot_prod_total[h];
                int requant_score;
#pragma HLS BIND_OP variable = requant_score op = mul impl = dsp latency = 3
                requant_score = dot_prod_corrected * overall_scale_fixed;
                qkt_vec[h] = clip_to_int8(requant_score);
            }
            out_stream.write(qkt_vec);
        }
    }
}
void Q_Kt_r_pass1(
    // Q, K 输入流
    hls::stream<parallel_t> &q_stream_r1,
    hls::stream<parallel_t> &q_stream_r2,
    hls::stream<parallel_t> &k_stream_n1,
    hls::stream<parallel_t> &k_stream_n2,
    // 输出流
    hls::stream<hls::vector<int, NUM_HEADS>> &out_stream)
{
    // --- K矩阵的片上缓存 (URAM) ---
    static storage_uram_t k_matrix_cache[N_NUM][2];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 3
    // =================================================================================
    // 阶段 1: 填充K矩阵缓存 (逻辑不变)
    // =================================================================================
load_k_matrix_cache:
    for (int i = 0; i < R_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM
#pragma HLS PIPELINE II = 1
        parallel_t temp_vec1 = k_stream_n1.read();
        parallel_t temp_vec2 = k_stream_n2.read();
        storage_uram_t temp_storage1;
        storage_uram_t temp_storage2;
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec1, temp_storage1);
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec2, temp_storage2);
        k_matrix_cache[i][0] = temp_storage1;
        k_matrix_cache[i][1] = temp_storage2;
    }

    // =================================================================================
    // 阶段 2: 流式处理Q，并与缓存的K计算
    // =================================================================================
query_loop:
    for (int i = 0; i < R_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM

        // --- 步骤 2.1: 流式读取一个Q向量到本地缓存 ---
        parallel_t q_local_cache[2];
#pragma HLS ARRAY_PARTITION variable = q_local_cache complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_local_cache complete dim = 2
        q_local_cache[0] = q_stream_r1.read();
        q_local_cache[1] = q_stream_r2.read();

        // --- 步骤 2.3: 遍历缓存的K矩阵，计算Q @ K^T ---
    key_loop:
        for (int j = 0; j < N_NUM; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
#pragma HLS PIPELINE II = 1
            // 2.3.1: 初始化当前(Q,K)对的累加器
            int32_t dot_prod_total[NUM_HEADS];
            int32_t sum_k_total[NUM_HEADS];
#pragma HLS ARRAY_PARTITION variable = dot_prod_total complete dim = 1
#pragma HLS ARRAY_PARTITION variable = sum_k_total complete dim = 1

        init_accumulators:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                dot_prod_total[h] = 0;
                sum_k_total[h] = 0;
            }

            // 2.3.2: 按特征块流水线化地进行乘加累积
            int8_t q_token[TOKEN_DIM];
            int8_t k_token[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_token complete dim = 1
        vector2array:
            for (int f = 0; f < 2; ++f)
            {
#pragma HLS UNROLL
                parallel_t q_chunk = q_local_cache[f];
                storage_uram_t k_chunk_uram = k_matrix_cache[j][f];
                parallel_t k_chunk;
                storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_chunk_uram, k_chunk);
                for (int t = 0; t < PARALLEL_DIM; t++)
                {
                    q_token[f * PARALLEL_DIM + t] = q_chunk[t];
                    k_token[f * PARALLEL_DIM + t] = k_chunk[t];
                }
            }
            const int head_per_chunk = ceildiv(TOKEN_DIM, HEAD_DIM);
        dot_product_unroll:
            for (int l = 0; l < head_per_chunk; ++l)
            {
#pragma HLS UNROLL
                int sum_k_head = 0;
                int dot_prod_total_head = 0;
#pragma HLS BIND_OP variable = dot_prod_total_head op = mul impl = dsp latency = 3
#pragma HLS BIND_OP variable = dot_prod_total_head op = add impl = dsp latency = 3
                for (int h = 0; h < HEAD_DIM; h++)
                {
#pragma HLS UNROLL
                    int idx = l * HEAD_DIM + h;
                    int8_t q_val = q_token[idx];
                    int8_t k_val = k_token[idx];
                    dot_prod_total_head += q_val * k_val;
                    sum_k_head += k_val;
                }
                dot_prod_total[l] = dot_prod_total_head;
                sum_k_total[l] = sum_k_head;
            }

            // 2.3.3: (累加完成) 执行量化、打包并输出
            hls::vector<int, NUM_HEADS> qkt_vec;
        quantize_and_pack:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                int32_t dot_prod_corrected = dot_prod_total[h];
                qkt_vec[h] = dot_prod_corrected;
            }
            out_stream.write(qkt_vec);
        }
    }
}

void Q_Kt_n(
    // Q, K 输入流
    hls::stream<parallel_t> &q_stream1,
    hls::stream<parallel_t> &q_stream2,
    hls::stream<parallel_t> &k_stream_full1,
    hls::stream<parallel_t> &k_stream_full2,
    // 标量参数
    float q_scale, float k_scale, float out_scale, float attn_scale,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &out_stream)
{
    // DATAFLOW pragma应放在调用此函数的更高层级函数中。

    // --- 预计算 ---
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 4> overall_scale_fixed = overall_scale;
    // --- K矩阵的片上缓存 (URAM) ---
    static storage_uram_t k_matrix_cache[NUM_TOKENS][2];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 3
    // =================================================================================
    // 阶段 1: 填充K矩阵缓存 (逻辑不变)
    // =================================================================================
load_k_matrix_cache:
    for (int i = 0; i < NUM_TOKENS; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
        parallel_t temp_vec1 = k_stream_full1.read();
        parallel_t temp_vec2 = k_stream_full2.read();
        storage_uram_t temp_storage1;
        storage_uram_t temp_storage2;
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec1, temp_storage1);
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec2, temp_storage2);
        k_matrix_cache[i][0] = temp_storage1;
        k_matrix_cache[i][1] = temp_storage2;
    }

    // =================================================================================
    // 阶段 2: 流式处理Q，并与缓存的K计算
    // =================================================================================
query_loop:
    for (int i = 0; i < N_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

        // --- 步骤 2.1: 流式读取一个Q向量到本地缓存 ---
        parallel_t q_local_cache[2];
#pragma HLS ARRAY_PARTITION variable = q_local_cache complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_local_cache complete dim = 2
        q_local_cache[0] = q_stream1.read();
        q_local_cache[1] = q_stream2.read();

        // --- 步骤 2.3: 遍历缓存的K矩阵，计算Q @ K^T ---
    key_loop:
        for (int j = 0; j < NUM_TOKENS; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
            // 2.3.1: 初始化当前(Q,K)对的累加器
            int32_t dot_prod_total[NUM_HEADS];
            int32_t sum_k_total[NUM_HEADS];
#pragma HLS ARRAY_PARTITION variable = dot_prod_total complete dim = 1
#pragma HLS ARRAY_PARTITION variable = sum_k_total complete dim = 1

        init_accumulators:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                dot_prod_total[h] = 0;
                sum_k_total[h] = 0;
            }

            // 2.3.2: 按特征块流水线化地进行乘加累积
            int8_t q_token[TOKEN_DIM];
            int8_t k_token[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_token complete dim = 1
        vector2array:
            for (int f = 0; f < 2; ++f)
            {
#pragma HLS UNROLL
                parallel_t q_chunk = q_local_cache[f];
                storage_uram_t k_chunk_uram = k_matrix_cache[j][f];
                parallel_t k_chunk;
                storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_chunk_uram, k_chunk);
                for (int t = 0; t < PARALLEL_DIM; t++)
                {
                    q_token[f * PARALLEL_DIM + t] = q_chunk[t];
                    k_token[f * PARALLEL_DIM + t] = k_chunk[t];
                }
            }
            const int head_per_chunk = ceildiv(TOKEN_DIM, HEAD_DIM);
        dot_product_unroll:
            for (int l = 0; l < head_per_chunk; ++l)
            {
#pragma HLS UNROLL
                int sum_k_head = 0;
                int dot_prod_total_head = 0;
#pragma HLS BIND_OP variable = dot_prod_total_head op = mul impl = dsp latency = 3
#pragma HLS BIND_OP variable = dot_prod_total_head op = add impl = dsp latency = 3
                for (int h = 0; h < HEAD_DIM; h++)
                {
#pragma HLS UNROLL
                    int idx = l * HEAD_DIM + h;
                    int8_t q_val = q_token[idx];
                    int8_t k_val = k_token[idx];
                    dot_prod_total_head += q_val * k_val;
                    sum_k_head += k_val;
                }
                dot_prod_total[l] = dot_prod_total_head;
                sum_k_total[l] = sum_k_head;
            }

            // 2.3.3: (累加完成) 执行量化、打包并输出
            hls::vector<int8_t, NUM_HEADS> qkt_vec;
        quantize_and_pack:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                int32_t dot_prod_corrected = dot_prod_total[h];
                int requant_score;
#pragma HLS BIND_OP variable = requant_score op = mul impl = dsp latency = 3
                requant_score = dot_prod_corrected * overall_scale_fixed;
                qkt_vec[h] = clip_to_int8(requant_score);
            }
            out_stream.write(qkt_vec);
        }
    }
}
void Q_Kt_r_pass2(
    float q_scale, float k_scale, float out_scale, float attn_scale,
    hls::stream<hls::vector<int, NUM_HEADS>> &in_stream,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &out_stream)
{
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 4> overall_scale_fixed = overall_scale;
    for (int i = 0; i < R_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM
    key_loop:
        for (int j = 0; j < NUM_TOKENS; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
            hls::vector<int, NUM_HEADS> qkt_vec_in = in_stream.read();
            hls::vector<int8_t, NUM_HEADS> qkt_vec_out;
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                int dot_prod_corrected = qkt_vec_in[h];
                qkt_vec_out[h] = dot_prod_corrected * overall_scale_fixed;
            }
            out_stream.write(qkt_vec_out);
        }
    }
}

void Q_Kt_n_pass1(
    // Q, K 输入流
    hls::stream<parallel_t> &q_stream1,
    hls::stream<parallel_t> &q_stream2,
    hls::stream<parallel_t> &k_stream_full1,
    hls::stream<parallel_t> &k_stream_full2,
    hls::stream<hls::vector<int, NUM_HEADS>> &out_stream)
{
    // DATAFLOW pragma应放在调用此函数的更高层级函数中。

    // --- 预计算 ---

    // --- K矩阵的片上缓存 (URAM) ---
    static storage_uram_t k_matrix_cache[NUM_TOKENS][2];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 3
    // =================================================================================
    // 阶段 1: 填充K矩阵缓存 (逻辑不变)
    // =================================================================================
load_k_matrix_cache:
    for (int i = 0; i < NUM_TOKENS; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
        parallel_t temp_vec1 = k_stream_full1.read();
        parallel_t temp_vec2 = k_stream_full2.read();
        storage_uram_t temp_storage1;
        storage_uram_t temp_storage2;
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec1, temp_storage1);
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec2, temp_storage2);
        k_matrix_cache[i][0] = temp_storage1;
        k_matrix_cache[i][1] = temp_storage2;
    }

    // =================================================================================
    // 阶段 2: 流式处理Q，并与缓存的K计算
    // =================================================================================
query_loop:
    for (int i = 0; i < N_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

        // --- 步骤 2.1: 流式读取一个Q向量到本地缓存 ---
        parallel_t q_local_cache[2];
#pragma HLS ARRAY_PARTITION variable = q_local_cache complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_local_cache complete dim = 2
        q_local_cache[0] = q_stream1.read();
        q_local_cache[1] = q_stream2.read();

        // --- 步骤 2.3: 遍历缓存的K矩阵，计算Q @ K^T ---
    key_loop:
        for (int j = 0; j < NUM_TOKENS; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
            // 2.3.1: 初始化当前(Q,K)对的累加器
            int32_t dot_prod_total[NUM_HEADS];
            int32_t sum_k_total[NUM_HEADS];
#pragma HLS ARRAY_PARTITION variable = dot_prod_total complete dim = 1
#pragma HLS ARRAY_PARTITION variable = sum_k_total complete dim = 1

        init_accumulators:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                dot_prod_total[h] = 0;
                sum_k_total[h] = 0;
            }

            // 2.3.2: 按特征块流水线化地进行乘加累积
            int8_t q_token[TOKEN_DIM];
            int8_t k_token[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_token complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_token complete dim = 1
        vector2array:
            for (int f = 0; f < 2; ++f)
            {
#pragma HLS UNROLL
                parallel_t q_chunk = q_local_cache[f];
                storage_uram_t k_chunk_uram = k_matrix_cache[j][f];
                parallel_t k_chunk;
                storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(k_chunk_uram, k_chunk);
                for (int t = 0; t < PARALLEL_DIM; t++)
                {
                    q_token[f * PARALLEL_DIM + t] = q_chunk[t];
                    k_token[f * PARALLEL_DIM + t] = k_chunk[t];
                }
            }
            const int head_per_chunk = ceildiv(TOKEN_DIM, HEAD_DIM);
        dot_product_unroll:
            for (int l = 0; l < head_per_chunk; ++l)
            {
#pragma HLS UNROLL
                int sum_k_head = 0;
                int dot_prod_total_head = 0;
#pragma HLS BIND_OP variable = dot_prod_total_head op = mul impl = dsp latency = 3
#pragma HLS BIND_OP variable = dot_prod_total_head op = add impl = dsp latency = 3
                for (int h = 0; h < HEAD_DIM; h++)
                {
#pragma HLS UNROLL
                    int idx = l * HEAD_DIM + h;
                    int8_t q_val = q_token[idx];
                    int8_t k_val = k_token[idx];
                    dot_prod_total_head += q_val * k_val;
                    sum_k_head += k_val;
                }
                dot_prod_total[l] = dot_prod_total_head;
                sum_k_total[l] = sum_k_head;
            }

            // 2.3.3: (累加完成) 执行量化、打包并输出
            hls::vector<int, NUM_HEADS> qkt_vec;
        quantize_and_pack:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                int32_t dot_prod_corrected = dot_prod_total[h];
                qkt_vec[h] = dot_prod_corrected;
            }
            out_stream.write(qkt_vec);
        }
    }
}
void Q_Kt_n_pass2(
    float q_scale, float k_scale, float out_scale, float attn_scale,
    hls::stream<hls::vector<int, NUM_HEADS>> &in_stream,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &out_stream)
{
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 4> overall_scale_fixed = overall_scale;
    for (int i = 0; i < N_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
    key_loop:
        for (int j = 0; j < NUM_TOKENS; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
            hls::vector<int, NUM_HEADS> qkt_vec_in = in_stream.read();
            hls::vector<int8_t, NUM_HEADS> qkt_vec_out;
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                int dot_prod_corrected = qkt_vec_in[h];
                qkt_vec_out[h] = dot_prod_corrected * overall_scale_fixed;
            }
            out_stream.write(qkt_vec_out);
        }
    }
}
void k_stream_r(
    const axi_bus_t *reused_k_ptr,
    hls::stream<parallel_t> &k_stream_r1_1,
    hls::stream<parallel_t> &k_stream_r2_1,
    hls::stream<parallel_t> &k_stream_r1_2,
    hls::stream<parallel_t> &k_stream_r2_2)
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
        k_stream_r1_1.write(feature_vec_reused[0]);
        k_stream_r1_2.write(feature_vec_reused[0]);
        k_stream_r2_1.write(feature_vec_reused[1]);
        k_stream_r2_2.write(feature_vec_reused[0]);
    }
}
void q_stream_r(
    const axi_bus_t *reused_q_ptr,
    hls::stream<parallel_t> &q_stream_r1,
    hls::stream<parallel_t> &q_stream_r2)
{
#pragma HLS INTERFACE m_axi port = reused_q_ptr offset = slave bundle = gmem0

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
            axi_bus_t axi_data = reused_q_ptr[chunk_addr];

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
        q_stream_r1.write(feature_vec_reused[0]);
        q_stream_r2.write(feature_vec_reused[1]);
    }
}
void merge_k_stream(
    hls::stream<parallel_t> &k_stream_n1,
    hls::stream<parallel_t> &k_stream_n2,
    hls::stream<parallel_t> &k_stream_r1,
    hls::stream<parallel_t> &k_stream_r2,
    hls::stream<parallel_t> &k_stream_full1,
    hls::stream<parallel_t> &k_stream_full2)
{
    for (int i = 0; i < NUM_TOKENS; i++)
    {
#pragma HLS PIPELINE II = 1
        bool is_new = (i < N_NUM);
        if (is_new)
        {
            k_stream_full1.write(k_stream_n1.read());
            k_stream_full2.write(k_stream_n2.read());
        }
        else
        {
            k_stream_full1.write(k_stream_r1.read());
            k_stream_full2.write(k_stream_r2.read());
        }
    }
}

void prepare_attn_map_n(
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qkt_stream_n_raw,
    hls::stream<hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)>> &qkt_stream_n_headsum)
{
    for (int i = 0; i < N_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
    q_loop_n:
        for (int j = 0; j < ceildiv(NUM_TOKENS, (AXIS_DATA_WIDTH / 32)); ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(NUM_TOKENS, (AXIS_DATA_WIDTH / 32)) max = ceildiv(NUM_TOKENS, (AXIS_DATA_WIDTH / 32))
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = (AXIS_DATA_WIDTH / 32)
            hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)> temp;
            for (int k = 0; k < (AXIS_DATA_WIDTH / 32); ++k)
            {
#pragma HLS PIPELINE II = 1
                if (j * (AXIS_DATA_WIDTH / 32) + k >= NUM_TOKENS)
                {
                    break;
                }
                hls::vector<uint8_t, NUM_HEADS> temp_raw;
                temp_raw = qkt_stream_n_raw.read();
                ap_fixed<32, 4> sum = 0;
                for (int h = 0; h < NUM_HEADS; h++)
                {
#pragma HLS UNROLL
                    sum += 1 >> temp_raw[h];
                }

                temp[k] = sum;
            }
            qkt_stream_n_headsum.write(temp);
        }
    }
}
void prepare_attn_map_r1(
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qkt_stream_r_input,
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qkt_stream_r_output,
    const ap_uint<1> keep_mask[NUM_TOKENS])
{
    for (int i = 0; i < R_NUM; i++)
    {
        for (int j = 0; j < NUM_TOKENS; j++)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
            hls::vector<uint8_t, NUM_HEADS> zero_mask;
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                zero_mask[h] = 0;
            }
            int is_new = keep_mask[j];
            hls::vector<uint8_t, NUM_HEADS> result;
            result = is_new ? qkt_stream_r_input.read() : zero_mask;
            qkt_stream_r_output.write(result);
        }
    }
}
void prepare_attn_map_r2(
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qkt_stream_r_raw,
    hls::stream<hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)>> &qkt_stream_r_headsum)
{
    for (int i = 0; i < R_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM
    q_loop_n:
        for (int j = 0; j < ceildiv(NUM_TOKENS, (AXIS_DATA_WIDTH / 32)); ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(NUM_TOKENS, (AXIS_DATA_WIDTH / 32)) max = ceildiv(NUM_TOKENS, (AXIS_DATA_WIDTH / 32))
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = (AXIS_DATA_WIDTH / 32)
            hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)> temp;
            for (int k = 0; k < (AXIS_DATA_WIDTH / 32); ++k)
            {
#pragma HLS PIPELINE II = 1
                if (j * (AXIS_DATA_WIDTH / 32) + k >= NUM_TOKENS)
                {
                    break;
                }
                hls::vector<uint8_t, NUM_HEADS> temp_raw;
                temp_raw = qkt_stream_r_raw.read();
                ap_fixed<32, 4> sum = 0;
                for (int h = 0; h < NUM_HEADS; h++)
                {
#pragma HLS UNROLL
                    sum += 1 >> temp_raw[h];
                }

                temp[k] = sum;
            }
            qkt_stream_r_headsum.write(temp);
        }
    }
}

/*
    @brief: 保存int32的attn map
*/
void save_attn_map(
    hls::vector<ap_fixed<32, 4>, AXIS_DATA_WIDTH / 32> *attn_map,
    hls::stream<hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)>> &qkt_stream_n_headsum,
    hls::stream<hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)>> &qkt_stream_r_headsum,
    const ap_uint<1> keep_mask[NUM_TOKENS])
{
#pragma HLS INTERFACE m_axi port = attn_map offset = slave bundle = gmem1
#pragma HLS BIND_STORAGE variable = keep_mask type = RAM_1P impl = bram
q_loop:
    for (int i = 0; i < NUM_TOKENS; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS

        ap_uint<1> is_new = keep_mask[i];

    k_loop:
        for (int j = 0; j < ceildiv(NUM_TOKENS, 8); ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(NUM_TOKENS, 8) max = ceildiv(NUM_TOKENS, 8)
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = 1
            int base_addr = (i * ceildiv(NUM_TOKENS, 8) + j);
        load_attn_map:
            hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)> temp;
            if (R_NUM == 0)
            {
                temp = qkt_stream_n_headsum.read();
            }
            else
            {
                temp = is_new ? qkt_stream_n_headsum.read() : qkt_stream_r_headsum.read();
            }
            hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)> sum_vec;
            for (int t = 0; t < AXIS_DATA_WIDTH / 32; t++)
            {
#pragma HLS UNROLL
                if (j * (AXIS_DATA_WIDTH / 32) + t >= NUM_TOKENS)
                {
                    break;
                }
                sum_vec[t] = temp[t] / NUM_HEADS;
            }

        save_to_ddr:

            attn_map[base_addr] = sum_vec;
        }
    }
}

void save_stream2ddr(
    hls::stream<parallel_t> &input_stream_n1,
    hls::stream<parallel_t> &input_stream_n2,
    hls::stream<parallel_t> &input_stream_r1,
    hls::stream<parallel_t> &input_stream_r2,
    const ap_uint<1> keep_mask_onchip[NUM_TOKENS],
    axi_bus_t *ptr)
{
#pragma HLS INTERFACE m_axi port = ptr offset = slave bundle = gmem0
#pragma HLS INTERFACE ap_memory port = keep_mask_onchip
    // 计算总的chunk数量
    constexpr int chunks_per_feature = ceildiv(TOKEN_DIM / 2, (AXIS_DATA_WIDTH / 8));
    int global_chunk_addr = 0;

save_tokens_loop:
    for (int i = 0; i < NUM_TOKENS; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = chunks_per_feature * 2
        parallel_t feature_vec1;
        parallel_t feature_vec2;
        if (R_NUM == 0)
        {
            feature_vec1 = input_stream_n1.read();
            feature_vec2 = input_stream_n2.read();
        }
        else
        {
            bool is_new = keep_mask_onchip[i];
            feature_vec1 = is_new ? input_stream_n1.read() : input_stream_r1.read();
            feature_vec2 = is_new ? input_stream_n2.read() : input_stream_r2.read();
        }

    write_chunks_loop:
        for (int chunk = 0; chunk < chunks_per_feature * 2; ++chunk)
        {
#pragma HLS PIPELINE II = 1
            axi_bus_t axi_data;
            parallel_t feature_vec = (chunk < chunks_per_feature) ? feature_vec1 : feature_vec2;
            int chunk_offset = (chunk < chunks_per_feature) ? chunk : (chunk - chunks_per_feature);

            // 将feature元素打包到axi_bus_t
        pack_elements_loop:
            for (int elem = 0; elem < (AXIS_DATA_WIDTH / 8); ++elem)
            {
#pragma HLS UNROLL
                int feature_idx = chunk_offset * (AXIS_DATA_WIDTH / 8) + elem;
                if (feature_idx < PARALLEL_DIM)
                {
                    axi_data[elem] = feature_vec[feature_idx];
                }
                else
                {
                    axi_data[elem] = 0; // 填充零,永远不会发生
                }
            }

            // 使用连续的地址访问模式
            ptr[global_chunk_addr] = axi_data;
            global_chunk_addr++;
        }
    }
}

template <int N>
void shortcut(
    hls::stream<parallel_t> &input_stream1,
    hls::stream<parallel_t> &input_stream2,
    hls::stream<parallel_t> &stream_out1_1,
    hls::stream<parallel_t> &stream_out1_2,
    hls::stream<parallel_t> &stream_out2_1,
    hls::stream<parallel_t> &stream_out2_2)
{

save_tokens_loop:
    for (int i = 0; i < N; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N max = N
#pragma HLS PIPELINE II = 1
        parallel_t feature_vec1 = input_stream1.read();
        parallel_t feature_vec2 = input_stream2.read();
        stream_out1_1.write(feature_vec1);
        stream_out1_2.write(feature_vec2);
        stream_out2_1.write(feature_vec1);
        stream_out2_2.write(feature_vec2);
    }
}

template <int N>
void shortcut_qkv(
    hls::stream<parallel_t> &input_stream1,
    hls::stream<parallel_t> &input_stream2,
    hls::stream<parallel_t> &stream_out1_q,
    hls::stream<parallel_t> &stream_out2_q,
    hls::stream<parallel_t> &stream_out1_k,
    hls::stream<parallel_t> &stream_out2_k,
    hls::stream<parallel_t> &stream_out1_v,
    hls::stream<parallel_t> &stream_out2_v)
{

save_tokens_loop:
    for (int i = 0; i < N; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N max = N
#pragma HLS PIPELINE II = 1
        parallel_t feature_vec1 = input_stream1.read();
        parallel_t feature_vec2 = input_stream2.read();
        stream_out1_q.write(feature_vec1);
        stream_out2_q.write(feature_vec2);
        stream_out1_k.write(feature_vec1);
        stream_out2_k.write(feature_vec2);
        stream_out1_v.write(feature_vec1);
        stream_out2_v.write(feature_vec2);
    }
}

template <int N>
void shortcut_nosense(
    hls::stream<parallel_t> &input_stream1,
    hls::stream<parallel_t> &input_stream2,
    hls::stream<parallel_t> &stream_out1_1,
    hls::stream<parallel_t> &stream_out1_2)
{

save_tokens_loop:
    for (int i = 0; i < N; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N max = N
#pragma HLS PIPELINE II = 1
        parallel_t feature_vec1 = input_stream1.read();
        parallel_t feature_vec2 = input_stream2.read();
        stream_out1_1.write(feature_vec1);
        stream_out1_2.write(feature_vec2);
    }
}

template <int N>
void shortcut_qlog(
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &input_stream,
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &output_stream1,
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &output_stream2)
{
    for (int i = 0; i < N; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N max = N
#pragma HLS PIPELINE II = 1
        hls::vector<uint8_t, NUM_HEADS> temp = input_stream.read();
        output_stream1.write(temp);
        output_stream2.write(temp);
    }
}

void relative_position_embedding_n(
    hls::stream<parallel_t> &q_stream_n1,
    hls::stream<parallel_t> &q_stream_n2,
    const int keep_indices_onchip[N_NUM],
    const axi_bus_t *y_relative_gmem,
    const axi_bus_t *x_relative_gmem,
    hls::stream<int> &bias_stream_n)
{
#pragma HLS INTERFACE ap_fifo port = q_stream_n1
#pragma HLS INTERFACE ap_fifo port = q_stream_n2
#pragma HLS INTERFACE ap_fifo port = bias_stream_n
#pragma HLS INTERFACE m_axi port = keep_indices_onchip offset = slave bundle = gmem_idx depth = N_NUM
#pragma HLS INTERFACE m_axi port = y_relative_gmem offset = slave bundle = gmem0 depth = 296352 // (H*H*HEAD_DIM)/ELEMENT_PER_AXI
#pragma HLS INTERFACE m_axi port = x_relative_gmem offset = slave bundle = gmem1 depth = 296352 // (W*W*HEAD_DIM)/ELEMENT_PER_AXI
#pragma HLS INTERFACE s_axilite port = return bundle = control
    static constexpr int RELATIVE_ARRAY_SIZE = ceildiv(HEAD_DIM, 9);
    // 使用URAM存储打包后的相对位置编码
    hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> y_relative_uram[H][H];
#pragma HLS BIND_STORAGE variable = y_relative_uram type = RAM_2P impl = URAM

    hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> x_relative_uram[W][W];
#pragma HLS BIND_STORAGE variable = x_relative_uram type = RAM_2P impl = URAM

    // --- AXI读取并打包存储到URAM ---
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
                int axi_addr = (i * H + j) * (HEAD_DIM / ELEMENT_PER_AXI) + k;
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
                int axi_addr = (i * W + j) * (HEAD_DIM / ELEMENT_PER_AXI) + k;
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

LOOP_QUERY_N:
    for (int i = 0; i < N_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
        int8_t q_buffer[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_buffer complete dim = 2
#pragma HLS ARRAY_PARTITION variable = q_buffer complete dim = 1

        parallel_t q_half1 = q_stream_n1.read();
        parallel_t q_half2 = q_stream_n2.read();

    RECONSTRUCT_Q_N1:
        for (int p = 0; p < PARALLEL_DIM; ++p)
        {
#pragma HLS UNROLL
            q_buffer[p / HEAD_DIM][p % HEAD_DIM] = q_half1[p];
        }
    RECONSTRUCT_Q_N2:
        for (int p = 0; p < PARALLEL_DIM; ++p)
        {
#pragma HLS UNROLL
            int global_dim_idx = p + PARALLEL_DIM;
            q_buffer[global_dim_idx / HEAD_DIM][global_dim_idx % HEAD_DIM] = q_half2[p];
        }

        const int q_global_idx = keep_indices_onchip[i];
        const int h_q = q_global_idx / W;
        const int w_q = q_global_idx % W;

    LOOP_ALL_KEYS:
        for (int j = 0; j < NUM_TOKENS; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
            const int k_global_idx = j;
            const int h_k = k_global_idx / W;
            const int w_k = k_global_idx % W;

            // --- 从URAM中解包数据用于计算 ---
            hls::vector<int8_t, HEAD_DIM> y_rel_vec, x_rel_vec;
            storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(y_relative_uram[h_q][h_k], y_rel_vec);
            storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(x_relative_uram[w_q][w_k], x_rel_vec);

            // 将hls::vector转换为mul_token_64所需的数组格式
            int8_t y_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = y_rel_unpacked complete
            int8_t x_rel_unpacked[HEAD_DIM];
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
                ap_int<22> y_bias, x_bias;
                mul_token_64(q_buffer[h], y_rel_unpacked, y_bias);
                mul_token_64(q_buffer[h], x_rel_unpacked, x_bias);
                total_bias += (y_bias + x_bias);
            }
            bias_stream_n.write(total_bias);
        }
    }
}
void relative_position_embedding_r(
    hls::stream<parallel_t> &q_stream_r1,
    hls::stream<parallel_t> &q_stream_r2,
    const int keep_indices_onchip[N_NUM],
    const int reused_indices_onchip[R_NUM],
    const axi_bus_t *y_relative_gmem,
    const axi_bus_t *x_relative_gmem,
    hls::stream<int> &bias_stream_r)
{
#pragma HLS INTERFACE ap_fifo port = q_stream_r1
#pragma HLS INTERFACE ap_fifo port = q_stream_r2
#pragma HLS INTERFACE ap_fifo port = bias_stream_r
#pragma HLS INTERFACE m_axi port = keep_indices_onchip offset = slave bundle = gmem_idx depth = N_NUM
#pragma HLS INTERFACE m_axi port = reused_indices_onchip offset = slave bundle = gmem_idx depth = R_NUM
#pragma HLS INTERFACE m_axi port = y_relative_gmem offset = slave bundle = gmem0 depth = 296352
#pragma HLS INTERFACE m_axi port = x_relative_gmem offset = slave bundle = gmem1 depth = 296352
#pragma HLS INTERFACE s_axilite port = return bundle = control
    constexpr static int RELATIVE_ARRAY_SIZE = ceildiv(HEAD_DIM, 9);
    hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> y_relative_uram[H][H];
#pragma HLS BIND_STORAGE variable = y_relative_uram type = RAM_2P impl = URAM

    hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> x_relative_uram[W][W];
#pragma HLS BIND_STORAGE variable = x_relative_uram type = RAM_2P impl = URAM

LOAD_Y_REL_R:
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
                int axi_addr = (i * H + j) * (HEAD_DIM / ELEMENT_PER_AXI) + k;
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

LOAD_X_REL_R:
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
                int axi_addr = (i * W + j) * (HEAD_DIM / ELEMENT_PER_AXI) + k;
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

LOOP_QUERY_R:
    for (int i = 0; i < R_NUM; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM
        int8_t q_buffer[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_buffer complete dim = 0

        parallel_t q_half1 = q_stream_r1.read();
        parallel_t q_half2 = q_stream_r2.read();

    RECONSTRUCT_Q_R1:
        for (int p = 0; p < PARALLEL_DIM; ++p)
        {
#pragma HLS UNROLL
            q_buffer[p / HEAD_DIM][p % HEAD_DIM] = q_half1[p];
        }
    RECONSTRUCT_Q_R2:
        for (int p = 0; p < PARALLEL_DIM; ++p)
        {
#pragma HLS UNROLL
            int global_dim_idx = p + PARALLEL_DIM;
            q_buffer[global_dim_idx / HEAD_DIM][global_dim_idx % HEAD_DIM] = q_half2[p];
        }

        const int q_global_idx = reused_indices_onchip[i];
        const int h_q = q_global_idx / W;
        const int w_q = q_global_idx % W;

    LOOP_KEY_R_N:
        for (int j = 0; j < N_NUM; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
            const int k_global_idx = keep_indices_onchip[j];
            const int h_k = k_global_idx / W;
            const int w_k = k_global_idx % W;

            hls::vector<int8_t, HEAD_DIM> y_rel_vec, x_rel_vec;
            storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(y_relative_uram[h_q][h_k], y_rel_vec);
            storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(x_relative_uram[w_q][w_k], x_rel_vec);

            int8_t y_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = y_rel_unpacked complete
            int8_t x_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = x_rel_unpacked complete
            for (int d = 0; d < HEAD_DIM; ++d)
            {
#pragma HLS UNROLL
                y_rel_unpacked[d] = y_rel_vec[d];
                x_rel_unpacked[d] = x_rel_vec[d];
            }

            int total_bias = 0;
        LOOP_HEADS_R_N:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                ap_int<22> y_bias, x_bias;
                mul_token_64(q_buffer[h], y_rel_unpacked, y_bias);
                mul_token_64(q_buffer[h], x_rel_unpacked, x_bias);
                total_bias += (y_bias + x_bias);
            }
            bias_stream_r.write(total_bias);
        }
    }
}
/**
 * @brief 将量化的QKT分数流与量化的偏置流相加，并输出再量化后的结果流。
 *
 * 此函数模拟对称量化中的加法操作:
 * 1. 从流中读取 int8 类型的 QKT 分数向量和 int 类型的 bias。
 * 2. 使用 S_qkt 和 S_bias 将它们反量化为浮点数。
 * 3. 将单个 bias 值广播加到 QKT 向量的每个元素上。
 * 4. 使用新的输出量化尺度 S_out 对结果进行再量化。
 *    (注意: S_out 在此被假定为 max(S_qkt, S_bias) 以保证数值范围)。
 * 5. 将量化后的 int8 结果向量写入输出流。
 *
 * @tparam N 模板参数，指定需要处理的数据流元素总数。
 * @param qkt_stream 输入的QKT分数流，每个元素是一个包含所有头分数的向量。
 * @param bias_stream 输入的相对位置编码偏置流。
 * @param output_stream 输出的结果流。
 * @param S_qkt QKT分数的量化尺度因子。
 * @param S_bias 偏置的量化尺度因子。
 */
template <int N>
void relative_position_embedding_add(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &qkt_stream,
    hls::stream<int> &bias_stream,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &output_stream,
    const float S_qkt,
    const float S_bias)
{
#pragma HLS INTERFACE ap_fifo port = qkt_stream
#pragma HLS INTERFACE ap_fifo port = bias_stream
#pragma HLS INTERFACE ap_fifo port = output_stream
#pragma HLS INTERFACE s_axilite port = S_qkt bundle = control
#pragma HLS INTERFACE s_axilite port = S_bias bundle = control
#pragma HLS INTERFACE s_axilite port = return bundle = control

    // --- 量化核心逻辑 ---
    // 对于加法 op = op1 + op2, 输出的尺度 S_op 通常取 max(S_op1, S_op2)
    // 这样可以最大程度保留精度，避免数值溢出。
    const float S_out = (S_qkt > S_bias) ? S_qkt : S_bias;

    // 预计算 1/S_out, 在循环中用乘法代替除法，以获得更好的性能
    const float inv_S_out = 1.0f / S_out;

LOOP_ADD_BIAS:
    for (int i = 0; i < N; ++i)
    {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N max = N

        // 1. 从输入流读取数据
        hls::vector<int8_t, NUM_HEADS> qkt_vec = qkt_stream.read();
        int bias_val = bias_stream.read();

        hls::vector<int8_t, NUM_HEADS> output_vec;
#pragma HLS ARRAY_PARTITION variable = output_vec complete

    LOOP_HEADS:
        for (int h = 0; h < NUM_HEADS; ++h)
        {
#pragma HLS UNROLL

            // 2. 反量化到浮点数
            float qkt_float = (float)qkt_vec[h] * S_qkt;
            float bias_float = (float)bias_val * S_bias;

            // 3. 执行加法 (将scalar bias广播到vector的每个元素)
            float sum_float = qkt_float + bias_float;

            // 4. 使用新的尺度 S_out 进行再量化
            float requantized_float = sum_float * inv_S_out;

            // 5. 四舍五入并裁剪到 int8 范围
            // 使用int32暂存，防止中间结果溢出
            int32_t rounded_val = roundf(requantized_float);
            output_vec[h] = clip_to_int8(rounded_val);
        }

        // 6. 将结果写入输出流
        output_stream.write(output_vec);
    }
}

void softmax_pass1_n(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_in,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_out,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &row_max_stream)
{
    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
        hls::vector<int8_t, NUM_HEADS> row_max;
        for (int j = 0; j < NUM_TOKENS; j++)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
            hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in.read();
            attn_scores_out.write(in_vec);
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                row_max[h] = row_max[h] > in_vec[h] ? row_max[h] : in_vec[h];
            }
        }
        row_max_stream.write(row_max);
    }
}
void softmax_pass1_r(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_in,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_out,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &row_max_stream)
{
    for (int i = 0; i < R_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM
        hls::vector<int8_t, NUM_HEADS> row_max;
        for (int j = 0; j < N_NUM; j++)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
            hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in.read();
            attn_scores_out.write(in_vec);
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                row_max[h] = row_max[h] > in_vec[h] ? row_max[h] : in_vec[h];
            }
        }
        row_max_stream.write(row_max);
    }
}
void softmax_pass2_n(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_in,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &row_max_stream,
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> &exp_sum_inv_stream,
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> &exp_x_stream)
{
    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

        hls::vector<int8_t, NUM_HEADS> row_max = row_max_stream.read();
        hls::vector<ap_ufixed<32, bitcount(NUM_TOKENS)>, NUM_HEADS> exp_sum;
        for (int h = 0; h < NUM_HEADS; h++)
        {
#pragma HLS UNROLL
            exp_sum[h] = 0;
        }
        for (int j = 0; j < NUM_TOKENS; j++)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
            hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec;
            hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in.read();
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                ap_ufixed<32, 1> shift_x = in_vec[h] - row_max[h];
                ap_ufixed<32, 1> exp_x = int_exp(shift_x);
                exp_x_vec[h] = exp_x;
                exp_sum[h] += exp_x;
            }
            exp_x_stream.write(exp_x_vec);
        }
        hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv;
        for (int h = 0; h < NUM_HEADS; h++)
        {
#pragma HLS UNROLL

            exp_sum_inv[h] = hls::recip(exp_sum[h]);
        }
        exp_sum_inv_stream.write(exp_sum_inv);
    }
}
void softmax_pass2_r(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_in,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &row_max_stream,
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> &exp_sum_inv_stream,
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> &exp_x_stream)
{
    for (int i = 0; i < R_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM

        hls::vector<int8_t, NUM_HEADS> row_max = row_max_stream.read();
        hls::vector<ap_ufixed<32, bitcount(NUM_TOKENS)>, NUM_HEADS> exp_sum;
        for (int h = 0; h < NUM_HEADS; h++)
        {
#pragma HLS UNROLL
            exp_sum[h] = 0;
        }
        for (int j = 0; j < N_NUM; j++)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
            hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec;
            hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in.read();
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                ap_ufixed<32, 1> shift_x = in_vec[h] - row_max[h];
                ap_ufixed<32, 1> exp_x = int_exp(shift_x);
                exp_x_vec[h] = exp_x;
                exp_sum[h] += exp_x;
            }
            exp_x_stream.write(exp_x_vec);
        }
        hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv;
        for (int h = 0; h < NUM_HEADS; h++)
        {
#pragma HLS UNROLL

            exp_sum_inv[h] = hls::recip(exp_sum[h]);
        }
        exp_sum_inv_stream.write(exp_sum_inv);
    }
}

void softmax_pass3_n(
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> &exp_x_stream,
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> &exp_sum_inv_stream,
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qlog_out_stream)
{
    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
        hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv;
        hls::vector<uint8_t, NUM_HEADS> qlog_vec;
        exp_sum_inv = exp_sum_inv_stream.read();
        for (int j = 0; j < NUM_TOKENS; j++)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
            hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec = exp_x_stream.read();
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                ap_ufixed<32, 0> result = exp_x_vec[h] * exp_sum_inv[h];
                int qlog = log_round(result);
                qlog_vec[h] = clip_to_uint8(qlog);
            }
            qlog_out_stream.write(qlog_vec);
        }
    }
}

void softmax_pass3_r(
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> &exp_x_stream,
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> &exp_sum_inv_stream,
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qlog_out_stream)
{
    for (int i = 0; i < R_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM max = R_NUM
        hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv;
        hls::vector<uint8_t, NUM_HEADS> qlog_vec;
        exp_sum_inv = exp_sum_inv_stream.read();
        for (int j = 0; j < N_NUM; j++)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
            hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec = exp_x_stream.read();
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                ap_ufixed<32, 0> result = exp_x_vec[h] * exp_sum_inv[h];
                int qlog = log_round(result);
                qlog_vec[h] = clip_to_uint8(qlog);
            }
            qlog_out_stream.write(qlog_vec);
        }
    }
}
void matmul_v(hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qlog_out_n,
              hls::stream<parallel_t> &v_stream_n1,
              hls::stream<parallel_t> &v_stream_n2,
              hls::stream<parallel_t> &out_stream_n1,
              hls::stream<parallel_t> &out_stream_n2,
              const float v_scale,
              const float out_scale)
{
    const float overall_scale = v_scale / out_scale;
    const ap_fixed<16, 2> overall_scale_fixed = overall_scale;
    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
        ap_fixed<24, 8> acc[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 1
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 2
#pragma HLS BIND_OP variable = acc op = mul impl = dsp latency = 3
#pragma HLS BIND_OP variable = acc op = add impl = dsp latency = 3
    init_acc:
        for (int h = 0; h < NUM_HEADS; h++)
        {

#pragma HLS UNROLL
            for (int d = 0; d < HEAD_DIM; d++)
            {
#pragma HLS UNROLL
                acc[h][d] = 0;
            }
        }
        for (int j = 0; j < NUM_TOKENS; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
            int8_t v_vec[NUM_HEADS][HEAD_DIM];

#pragma HLS ARRAY_PARTITION variable = v_vec complete dim = 1
#pragma HLS ARRAY_PARTITION variable = v_vec complete dim = 2

            parallel_t v_half1 = v_stream_n1.read();
            parallel_t v_half2 = v_stream_n2.read();
        RECONSTRUCT_V:
            for (int p = 0; p < PARALLEL_DIM; ++p)
            {
#pragma HLS UNROLL
                v_vec[p / HEAD_DIM][p % HEAD_DIM] = v_half1[p];
                int global_dim_idx = p + PARALLEL_DIM;
                v_vec[global_dim_idx / HEAD_DIM][global_dim_idx % HEAD_DIM] = v_half2[p];
            }
            hls::vector<uint8_t, NUM_HEADS> qlog_vec = qlog_out_n.read();
            for (int h = 0; h < NUM_HEADS; h++)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; d++)
                {
#pragma HLS UNROLL
                    int8_t v = v_vec[h][d];
                    ap_uint<5> qlog = qlog_vec[h];
                    ap_fixed<16, 8> mul = (ap_fixed<16, 8>)v >> (qlog);
                    acc[h][d] += mul;
                }
            }
        }
        int8_t out_vec[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_vec complete dim = 1
        for (int h = 0; h < NUM_HEADS; h++)
        {
#pragma HLS UNROLL
        STORE_OUT:
            for (int p = 0; p < HEAD_DIM; ++p)
            {
#pragma HLS UNROLL
                int out;
                ap_fixed<24, 8> out_fixed;
#pragma HLS BIND_OP variable = out_fixed op = mul impl = dsp latency = 3
                out_fixed = acc[h][p] * overall_scale_fixed;
                out = out_fixed.to_int();
                out_vec[h * HEAD_DIM + p] = clip_to_int8(out);
            }
        }
        parallel_t out_half1;
        parallel_t out_half2;
        for (int k = 0; k < PARALLEL_DIM; k++)
        {
#pragma HLS UNROLL
            out_half1[k] = out_vec[k];
            out_half2[k] = out_vec[k + PARALLEL_DIM];
        }
        out_stream_n1.write(out_half1);
        out_stream_n2.write(out_half2);
    }
}

void mlp1(
    ap_int<72> weight[N_NUM][4][ceildiv(TOKEN_DIM, 9)],
    hls::stream<parallel_t> &in_stream1,
    hls::stream<parallel_t> &in_stream2,
    hls::stream<int> &out_stream1,
    hls::stream<int> &out_stream2,
    hls::stream<int> &out_stream3,
    hls::stream<int> &out_stream4)
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 3

    int8_t in_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
    int8_t weight_array[4][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 2
    int8_t output_array[4 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = output_array complete dim = 1

    parallel_t in_vec1;
    parallel_t in_vec2;

    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

    linear_main_loop:
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
#pragma HLS PIPELINE II = 1
            in_vec1 = in_stream1.read();
            in_vec2 = in_stream2.read();
        load_input:

            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                in_array[p] = in_vec1[p];
                in_array[p + PARALLEL_DIM] = in_vec2[p];
            }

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
        init_sum:
            hls::vector<int, 4> token_sum;
#pragma HLS BIND_OP variable = token_sum op = mul impl = dsp latency = 3
#pragma HLS BIND_OP variable = token_sum op = add impl = dsp latency = 3
            for (int t = 0; t < 4; t++)
            {
#pragma HLS UNROLL
                token_sum[t] = 0;
            }
        compute_linear:
            for (int t = 0; t < 4; t++)
            {
#pragma HLS UNROLL
                for (int k = 0; k < TOKEN_DIM; k++)
                {
#pragma HLS UNROLL
                    token_sum[t] += weight_array[t][k] * in_array[k];
                }
            }

        stream_output:
            out_stream1.write(token_sum[0]);
            out_stream2.write(token_sum[1]);
            out_stream3.write(token_sum[2]);
            out_stream4.write(token_sum[3]);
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
    hls::stream<int> &in_stream1,
    hls::stream<int> &in_stream2,
    hls::stream<int> &in_stream3,
    hls::stream<int> &in_stream4,
    hls::stream<parallel_t> &out_stream1,
    hls::stream<parallel_t> &out_stream2,
    hls::stream<parallel_t> &out_stream3,
    hls::stream<parallel_t> &out_stream4,
    hls::stream<parallel_t> &out_stream5,
    hls::stream<parallel_t> &out_stream6,
    hls::stream<parallel_t> &out_stream7,
    hls::stream<parallel_t> &out_stream8,
    const ap_fixed<32, 10> scale_gelu_output,
    const ap_fixed<32, 10> scale_gelu_input

)
{

    const int OUTPUT_BEAT_SIZE = 8 * PARALLEL_DIM;

    int8_t line_buffer[OUTPUT_BEAT_SIZE];
#pragma HLS ARRAY_PARTITION variable = line_buffer complete dim = 1

token_loop:
    for (int i = 0; i < N_NUM; i++)
    {

    dim_outer_loop:
        for (int j = 0; j < TOKEN_DIM; j += 1)
        {
#pragma HLS PIPELINE II = 1
        fill_buffer_loop:
            int in_val_int[4];
            int8_t out_val_i8[4];
#pragma HLS ARRAY_PARTITION variable = in_val_int complete
#pragma HLS ARRAY_PARTITION variable = out_val_i8 complete

            in_val_int[0] = in_stream1.read();
            in_val_int[1] = in_stream2.read();
            in_val_int[2] = in_stream3.read();
            in_val_int[3] = in_stream4.read();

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
                line_buffer[j * 4 + lane] = out_val_i8[lane];
            }
        }

    write_output_loop:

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
            out_vec1[vec_idx] = line_buffer[vec_idx];
            out_vec2[vec_idx] = line_buffer[vec_idx + PARALLEL_DIM];
            out_vec3[vec_idx] = line_buffer[vec_idx + 2 * PARALLEL_DIM];
            out_vec4[vec_idx] = line_buffer[vec_idx + 3 * PARALLEL_DIM];
            out_vec5[vec_idx] = line_buffer[vec_idx + 4 * PARALLEL_DIM];
            out_vec6[vec_idx] = line_buffer[vec_idx + 5 * PARALLEL_DIM];
            out_vec7[vec_idx] = line_buffer[vec_idx + 6 * PARALLEL_DIM];
            out_vec8[vec_idx] = line_buffer[vec_idx + 7 * PARALLEL_DIM];
        }
        out_stream1.write(out_vec1);
        out_stream2.write(out_vec2);
        out_stream3.write(out_vec3);
        out_stream4.write(out_vec4);
        out_stream5.write(out_vec5);
        out_stream6.write(out_vec6);
        out_stream7.write(out_vec7);
        out_stream8.write(out_vec8);
    }
}

void mlp2_pass1(
    ap_int<72> weight[N_NUM][4][ceildiv(TOKEN_DIM, 9)],
    hls::stream<parallel_t> &input_stream1,
    hls::stream<parallel_t> &input_stream2,
    hls::stream<parallel_t> &input_stream3,
    hls::stream<parallel_t> &input_stream4,
    hls::stream<parallel_t> &input_stream5,
    hls::stream<parallel_t> &input_stream6,
    hls::stream<parallel_t> &input_stream7,
    hls::stream<parallel_t> &input_stream8,
    hls::stream<hls::vector<int, 4>> &out_stream)
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 3

    int8_t in_array[4 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
    int8_t weight_array[4][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1

    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

    linear_main_loop:
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
#pragma HLS PIPELINE II = 1
        load_input:

            parallel_t input_vec1 = input_stream1.read();
            parallel_t input_vec2 = input_stream2.read();
            parallel_t input_vec3 = input_stream3.read();
            parallel_t input_vec4 = input_stream4.read();
            parallel_t input_vec5 = input_stream5.read();
            parallel_t input_vec6 = input_stream6.read();
            parallel_t input_vec7 = input_stream7.read();
            parallel_t input_vec8 = input_stream8.read();
            for (int k = 0; k < PARALLEL_DIM; k++)
            {
#pragma HLS UNROLL
                in_array[k] = input_vec1[k];
                in_array[k + PARALLEL_DIM] = input_vec2[k];
                in_array[k + 2 * PARALLEL_DIM] = input_vec3[k];
                in_array[k + 3 * PARALLEL_DIM] = input_vec4[k];
                in_array[k + 4 * PARALLEL_DIM] = input_vec5[k];
                in_array[k + 5 * PARALLEL_DIM] = input_vec6[k];
                in_array[k + 6 * PARALLEL_DIM] = input_vec7[k];
                in_array[k + 7 * PARALLEL_DIM] = input_vec8[k];
            }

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
        init_sum:
            hls::vector<int, 4> token_sum;
#pragma HLS BIND_OP variable = token_sum op = mul impl = dsp latency = 3
#pragma HLS BIND_OP variable = token_sum op = add impl = dsp latency = 3
            for (int c = 0; c < 4; c++)
            {
#pragma HLS UNROLL
                token_sum[c] = 0;
            }

        compute_linear:
            for (int t = 0; t < 4; t++)
            {
#pragma HLS UNROLL
                for (int k = 0; k < TOKEN_DIM; k++)
                {
#pragma HLS UNROLL
                    token_sum[t] += weight_array[t][k] * in_array[k];
                }
            }

        stream_output:

            out_stream.write(token_sum);
        }
    }
}
void mlp2_pass2(hls::stream<hls::vector<int, 4>> &in_stream,
                hls::stream<parallel_t> &out_stream1,
                hls::stream<parallel_t> &out_stream2,
                ap_fixed<16, 2> overall_scale)
{

    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

        int8_t result[1];
        int in_val[1];
        int requant_val[1];
        int out_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_val complete dim = 1
#pragma HLS ARRAY_PARTITION variable = requant_val complete dim = 1
#pragma HLS BIND_OP variable = requant_val op = mul impl = dsp latency = 1
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS PIPELINE II = 1

            in_val[0] = 0;
            hls::vector<int, 4> in_vec = in_stream.read();
            for (int c = 0; c < 4; c++)
            {
#pragma HLS UNROLL
                in_val[0] += in_vec[c];
            }
            requant_val[0] = in_val[0] * overall_scale;
            result[0] = clip_to_int8(requant_val[0]);
            out_array[j] = result[0];
        }

        parallel_t out_vec1;
        parallel_t out_vec2;
        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            out_vec1[p] = out_array[p];
            out_vec2[p] = out_array[PARALLEL_DIM + p];
        }
        out_stream1.write(out_vec1);
        out_stream2.write(out_vec2);
    }
}

void qkv_proj_pass1_v2(
    ap_int<72> weight[TOKEN_DIM / 2][2][2][ceildiv(TOKEN_DIM / 2, 9)],
    hls::stream<parallel_t> &input_stream1,
    hls::stream<parallel_t> &input_stream2,
    hls::stream<hls::vector<int, 2>> &out_stream)
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 3
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 4
    int8_t in_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1

    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
    load_input:

        parallel_t input_vec1 = input_stream1.read();
        parallel_t input_vec2 = input_stream2.read();
        hls::vector<int, 2> token_sum_total;
        for (int k = 0; k < PARALLEL_DIM; k++)
        {
#pragma HLS UNROLL
            in_array[k] = input_vec1[k];
            in_array[PARALLEL_DIM + k] = input_vec2[k];
        }
    linear_main_loop:
        for (int j = 0; j < TOKEN_DIM / 2; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM / 2 max = TOKEN_DIM / 2
            for (int half = 0; half < 2; half++)
            {
#pragma HLS UNROLL
                ap_int<8> weight_half_array[2][TOKEN_DIM / 2];
                ap_int<8> input_half_array[TOKEN_DIM / 2];
#pragma HLS ARRAY_PARTITION variable = input_half_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = weight_half_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = weight_half_array complete dim = 2
                for (int k = 0; k < TOKEN_DIM / 2; k++)
                {
#pragma HLS UNROLL
                    input_half_array[k] = in_array[half * TOKEN_DIM / 2 + k];
                }

                for (int token = 0; token < 2; token++)
                {
#pragma HLS UNROLL
                load_weight:
                    for (int k = 0; k < ceildiv(TOKEN_DIM / 2, 9); k++)
                    {
#pragma HLS UNROLL
                        ap_int<72> storage_temp[1];
                        storage_temp[0] = weight[j][half][token][k];
                        int8_t array_temp[9];
#pragma HLS ARRAY_PARTITION variable = array_temp complete dim = 1
                        storage2vector<72, 1, 9>(storage_temp, array_temp);
                        for (int e = 0; e < 9; e++)
                        {
#pragma HLS UNROLL
                            if (k * 9 + e >= TOKEN_DIM / 2)
                                break;
                            weight_half_array[token][k * 9 + e] = array_temp[e];
                        }
                    }
                }
            init_sum:
                hls::vector<int, 2> token_sum;
            compute_linear:
                dual_dot_product_int8<TOKEN_DIM / 2>(
                    weight_half_array[0], weight_half_array[1],
                    input_half_array,
                    token_sum[0], token_sum[1]);

                token_sum_total[0] += token_sum[0];
                token_sum_total[1] += token_sum[1];
            }
            out_stream.write(token_sum_total);
        }
    }
}

void qkv_proj_pass2_v2(
    hls::stream<hls::vector<int, 2>> &in_stream,
    hls::stream<parallel_t> &out_stream1,
    hls::stream<parallel_t> &out_stream2,
    ap_fixed<32, 10> overall_scale)
{
    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

        
        int requant_val[2];
        int8_t result[2];
        int out_array[TOKEN_DIM];
        hls::vector<int, 2> in_val;
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = requant_val complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result complete dim = 1

        for (int j = 0; j < TOKEN_DIM / 2; j++)
        {
#pragma HLS PIPELINE II = 1
            
            
            in_val = in_stream.read();
            for (int token = 0; token < 2; token++)
            {
#pragma HLS UNROLL
                #pragma HLS BIND_OP variable = requant_val op = mul impl = dsp latency = 3
                requant_val[token] = in_val[token] * overall_scale;
                result[token] = clip_to_int8(requant_val[token]);
                out_array[j * 2 + token] = result[token];
            }
        }

        parallel_t out_vec1;
        parallel_t out_vec2;
        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            out_vec1[p] = out_array[p];
            out_vec2[p] = out_array[PARALLEL_DIM + p];
        }
        out_stream1.write(out_vec1);
        out_stream2.write(out_vec2);
    }
}
void qkv_proj_pass1(
    ap_int<72> weight[N_NUM][ceildiv(TOKEN_DIM, 9)],
    hls::stream<parallel_t> &input_stream1,
    hls::stream<parallel_t> &input_stream2,
    hls::stream<int> &out_stream)
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
    int8_t in_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
    int8_t weight_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1

    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

    linear_main_loop:
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKEN_DIM max = TOKEN_DIM
#pragma HLS PIPELINE II = 1
        load_input:

            parallel_t input_vec1 = input_stream1.read();
            parallel_t input_vec2 = input_stream2.read();
            for (int k = 0; k < PARALLEL_DIM; k++)
            {
#pragma HLS UNROLL
                in_array[k] = input_vec1[k];
                in_array[PARALLEL_DIM + k] = input_vec2[k];
            }

        load_weight:
            for (int t = 0; t < 1; t++)
            {
#pragma HLS UNROLL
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
            }
        init_sum:
            hls::vector<int, 1> token_sum;
#pragma HLS BIND_OP variable = token_sum op = mul impl = dsp latency = 3
#pragma HLS BIND_OP variable = token_sum op = add impl = dsp latency = 3
            token_sum[0] = 0;

        compute_linear:
            for (int t = 0; t < 1; t++)
            {
#pragma HLS UNROLL
                for (int k = 0; k < TOKEN_DIM; k++)
                {
#pragma HLS UNROLL
                    token_sum[0] += weight_array[k] * in_array[k];
                }
            }

        stream_output:

            out_stream.write(token_sum[0]);
        }
    }
}

void qkv_proj_pass2(
    hls::stream<int> &in_stream,
    hls::stream<parallel_t> &out_stream1,
    hls::stream<parallel_t> &out_stream2,
    ap_fixed<32, 10> overall_scale)
{
    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

        int8_t result[1];
        int in_val[1];
        int requant_val[1];
        int out_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_val complete dim = 1
#pragma HLS ARRAY_PARTITION variable = requant_val complete dim = 1
#pragma HLS BIND_OP variable = requant_val op = mul impl = dsp latency = 1
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS PIPELINE II = 1
            for (int k = 0; k < 1; k++)
            {
#pragma HLS UNROLL
                in_val[k] = in_stream.read();
                requant_val[k] = in_val[k] * overall_scale;
                result[k] = clip_to_int8(requant_val[k]);
                out_array[j] = result[k];
            }
        }

        parallel_t out_vec1;
        parallel_t out_vec2;
        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            out_vec1[p] = out_array[p];
            out_vec2[p] = out_array[PARALLEL_DIM + p];
        }
        out_stream1.write(out_vec1);
        out_stream2.write(out_vec2);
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
void LN_pass1(
    hls::stream<parallel_t> &in1,
    hls::stream<parallel_t> &in2,
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> &out1,
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> &out2,
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> &out3,
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> &out4,
    hls::stream<ap_fixed<32, 10>> &common_factor_A_stream,
    hls::stream<ap_fixed<32, 10>> &common_factor_B_stream,
    const float out_scale,
    const ap_uint<4> in_scale_mask[TOKEN_DIM],
    const float in_scale_base)
{
    // 权重和参数的本地缓冲区，用于完全分区以实现并行访问

#pragma HLS ARRAY_PARTITION variable = in_scale_mask complete dim = 1

    // 用于处理单个token的内部数组
    int8_t in_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
    int16_t x_q_array[TOKEN_DIM]; // 乘以mask后可能需要更宽的位宽
#pragma HLS ARRAY_PARTITION variable = x_q_array complete dim = 1
    int8_t out_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 1

// 主循环，处理 N_NUM 个 token
process_tokens_loop:
    for (int i = 0; i < N_NUM; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
#pragma HLS PIPELINE II = 1

        // 1. 从输入流中读取一个完整的token
        parallel_t in_vec1 = in1.read();
        parallel_t in_vec2 = in2.read();
    read_input:
        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            in_array[p] = in_vec1[p];
            in_array[p + PARALLEL_DIM] = in_vec2[p];
        }

    // 2. 应用 in_scale_mask
    apply_mask:
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS UNROLL
            x_q_array[j] = in_array[j] << in_scale_mask[j];
        }

        // 3. 计算 sum(x_q) 和 sum(x_q^2) 用于求均值和标准差
        int32_t sum_x_q = 0;
        int64_t sum_sq_x_q = 0;
    reduce_sum:
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS UNROLL
            int16_t val = x_q_array[j];
            sum_x_q += val;
            sum_sq_x_q += val * val; // 强制转换为32位以避免乘法溢出
        }

        float mean_x_q = (float)sum_x_q / TOKEN_DIM * in_scale_base;
        // std_x_q = (in_scale_base / N) * sqrt(N * sum(x_q^2) - sum(x_q)^2)
        // 为避免潜在的负数开方，增加一个小的epsilon
        float var_val = (float)(TOKEN_DIM * sum_sq_x_q - (int64_t)sum_x_q * sum_x_q);
        const float epsilon = 1e-5f; // 与PyTorch默认值保持一致
        float std_x_q = (in_scale_base / TOKEN_DIM) * hls::sqrt(var_val);

        // 5. 计算每个通道的输出
        float inv_std_x_q = 1.0f / std_x_q;
        ap_fixed<32, 10> common_factor_A = in_scale_base * inv_std_x_q / out_scale;
        ap_fixed<32, 10> common_factor_B = mean_x_q * inv_std_x_q / out_scale;

        common_factor_A_stream.write(common_factor_A);
        common_factor_B_stream.write(common_factor_B);

        hls::vector<int16_t, TOKEN_DIM / 4> out_vec1;
        hls::vector<int16_t, TOKEN_DIM / 4> out_vec2;
        hls::vector<int16_t, TOKEN_DIM / 4> out_vec3;
        hls::vector<int16_t, TOKEN_DIM / 4> out_vec4;
        for (int j = 0; j < TOKEN_DIM / 4; j++)
        {
#pragma HLS UNROLL
            out_vec1[j] = x_q_array[j];
            out_vec2[j] = x_q_array[j + TOKEN_DIM / 4];
            out_vec3[j] = x_q_array[j + 2 * TOKEN_DIM / 4];
            out_vec4[j] = x_q_array[j + 3 * TOKEN_DIM / 4];
        }
        out1.write(out_vec1);
        out2.write(out_vec2);
        out3.write(out_vec3);
        out4.write(out_vec4);
    }
}

void LN_pass2(
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> &in1,
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> &in2,
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> &in3,
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> &in4,
    hls::stream<parallel_t> &out1,
    hls::stream<parallel_t> &out2,
    hls::stream<ap_fixed<32, 10>> &common_factor_A_stream,
    hls::stream<ap_fixed<32, 10>> &common_factor_B_stream,
    const ap_fixed<32, 10> weight[TOKEN_DIM],
    const ap_fixed<32, 10> bias[TOKEN_DIM],
    const ap_uint<1> a_sign[TOKEN_DIM])
{

    int16_t x_q_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = x_q_array complete dim = 1
    int8_t out_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 1
process_tokens_loop:
    for (unsigned int i = 0; i < NUM_TOKENS; i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
        ap_fixed<24, 8> common_factor_A = common_factor_A_stream.read();
        ap_fixed<24, 8> common_factor_B = common_factor_B_stream.read();
        hls::vector<int16_t, TOKEN_DIM / 4> in_vec1 = in1.read();
        hls::vector<int16_t, TOKEN_DIM / 4> in_vec2 = in2.read();
        hls::vector<int16_t, TOKEN_DIM / 4> in_vec3 = in3.read();
        hls::vector<int16_t, TOKEN_DIM / 4> in_vec4 = in4.read();

        for (int j = 0; j < TOKEN_DIM / 4; j++)
        {
#pragma HLS UNROLL
            x_q_array[j] = in_vec1[j];
            x_q_array[j + TOKEN_DIM / 4] = in_vec2[j];
            x_q_array[j + 2 * TOKEN_DIM / 4] = in_vec3[j];
            x_q_array[j + 3 * TOKEN_DIM / 4] = in_vec4[j];
        }
    channel_loop:
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS PIPELINE II = 1
            ap_fixed<24, 8> A_j = common_factor_A * weight[j];
            ap_int<9> M;
            ap_uint<5> N;
            get_MN(hls::abs(A_j), M, N);
            ap_fixed<24, 8> B_1 = bias[j];
            ap_fixed<24, 8> B_2 = common_factor_B * weight[j];
            int B = (B_1 - B_2) << N;
            ap_int<9> M_signed = (a_sign[j] == 1) ? M : (ap_int<9>)(-M);
            int numerator = M_signed * x_q_array[j] + B;
            int x_q_out_temp = (numerator) >> N;
            out_array[j] = clip_to_int8(x_q_out_temp);
        }

        parallel_t out_vec1, out_vec2;
    write_output:
        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            out_vec1[p] = out_array[p];
            out_vec2[p] = out_array[p + PARALLEL_DIM];
        }
        out1.write(out_vec1);
        out2.write(out_vec2);
    }
}
void add_shortcut(
    hls::stream<parallel_t> &a1_stream,
    hls::stream<parallel_t> &a2_stream,
    hls::stream<parallel_t> &b1_stream,
    hls::stream<parallel_t> &b2_stream,
    hls::stream<parallel_t> &out1_stream,
    hls::stream<parallel_t> &out2_stream,
    ap_fixed<32, 10> overall_scale)
{
    int cache_array[TOKEN_DIM];
    int8_t result[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = result complete dim = 1
#pragma HLS ARRAY_PARTITION variable = cache_array complete dim = 1
    for (int n = 0; n < N_NUM; n++)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM
        parallel_t a1 = a1_stream.read();
        parallel_t a2 = a2_stream.read();
        parallel_t b1 = b1_stream.read();
        parallel_t b2 = b2_stream.read();
        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            cache_array[p] = a1[p] + b1[p];
            cache_array[p + PARALLEL_DIM] = a2[p] + b2[p];
        }
        for (int i = 0; i < TOKEN_DIM; i++)
        {
#pragma HLS UNROLL
            int requant_val = cache_array[i] * overall_scale;
            result[i] = clip_to_int8(requant_val);
        }
        parallel_t out_vec1, out_vec2;
        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            out_vec1[p] = result[p];
            out_vec2[p] = result[p + PARALLEL_DIM];
        }
        out1_stream.write(out_vec1);
        out2_stream.write(out_vec2);
    }
}
// /**
//  * @brief Softmax 顶层模块，通过DATAFLOW调度三个独立的函数模块。
//  */
void softmax_top_test(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_n,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_r,
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qlog_out_n,
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qlog_out_r)
{
#pragma HLS DATAFLOW

    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_pass1_n("attn_scores_pass1_n");
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream_n("row_max_stream_n");
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream_n;
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream_n;

    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_pass1_r("attn_scores_pass1_r");
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream_r("row_max_stream_r");
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream_r;
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream_r;
#pragma HLS stream variable = attn_scores_pass1_n depth = 1764
#pragma HLS stream variable = row_max_stream_n depth = 1764
#pragma HLS stream variable = exp_sum_inv_stream_n depth = 1764
#pragma HLS stream variable = exp_x_stream_n depth = 1764
#pragma HLS stream variable = attn_scores_pass1_r depth = 1764
#pragma HLS stream variable = row_max_stream_r depth = 1764
#pragma HLS stream variable = exp_sum_inv_stream_r depth = 1764
#pragma HLS stream variable = exp_x_stream_r depth = 1764

    softmax_pass1_n(attn_scores_n, attn_scores_pass1_n, row_max_stream_n);
    softmax_pass2_n(attn_scores_pass1_n, row_max_stream_n, exp_sum_inv_stream_n, exp_x_stream_n);
    softmax_pass3_n(exp_x_stream_n, exp_sum_inv_stream_n, qlog_out_n);

    softmax_pass1_r(attn_scores_r, attn_scores_pass1_r, row_max_stream_r);
    softmax_pass2_r(attn_scores_pass1_r, row_max_stream_r, exp_sum_inv_stream_r, exp_x_stream_r);
    softmax_pass3_r(exp_x_stream_r, exp_sum_inv_stream_r, qlog_out_r);
}
/**
 * @brief 顶层Kernel，通过AXI从DDR读取数据，调度计算和复用单元，拼接最终结果。
 */
void Vitdet(
    // --- M_AXI 接口，用于访问DDR ---
    const axi_bus_t *reused_q_ptr,
    const axi_bus_t *reused_k_ptr,
    const axi_bus_t *x_relative1,
    const axi_bus_t *y_relative1,
    const axi_bus_t *x_relative2,
    const axi_bus_t *y_relative2,

    axi_bus_t *new_q_ptr,
    axi_bus_t *new_k_ptr,
    const int8_t *prev_attn_map,
    hls::vector<ap_fixed<32, 4>, AXIS_DATA_WIDTH / 32> *new_attn_map,
    const ap_uint<1> keep_mask_onchip[NUM_TOKENS],
    const int keep_indices_onchip[N_NUM],
    const int non_keep_indices_onchip[R_NUM],
    // --- AXIS 接口，用于接收实时数据 ---

    hls::stream<parallel_t> &in_stream1,
    hls::stream<parallel_t> &in_stream2,
    hls::stream<parallel_t> &out_stream1,
    hls::stream<parallel_t> &out_stream2,
    // --- 权重参数 ---
    ap_int<72> q_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> k_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> v_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> proj_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> mlp1_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> mlp2_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    // --- 标量参数 ---
    float q_scale, float k_scale, float qkt_out_scale, float attn_scale,
    float qkt_scale, float rpe_scale,
    float v_scale, float v_out_scale,
    const float ln1_out_scale,
    const ap_uint<4> ln1_in_scale_mask[TOKEN_DIM],
    const float ln1_in_scale_base,
    const ap_fixed<32, 10> ln1_weight[TOKEN_DIM],
    const ap_fixed<32, 10> ln1_bias[TOKEN_DIM],
    const ap_uint<1> ln1_a_sign[TOKEN_DIM],

    const float ln2_out_scale,
    const ap_uint<4> ln2_in_scale_mask[TOKEN_DIM],
    const float ln2_in_scale_base,
    const ap_fixed<32, 10> ln2_weight[TOKEN_DIM],
    const ap_fixed<32, 10> ln2_bias[TOKEN_DIM],
    const ap_uint<1> ln2_a_sign[TOKEN_DIM],

    ap_fixed<32, 10> mlp1_input_overall_scale,
    ap_fixed<32, 10> mlp1_output_scale,
    ap_fixed<32, 10> mlp2_overall_scale,
    ap_fixed<32, 10> skip1_add_overall_scale,
    ap_fixed<32, 10> skip2_add_overall_scale,
    ap_fixed<32, 10> q_overall_scale,
    ap_fixed<32, 10> k_overall_scale,
    ap_fixed<32, 10> v_overall_scale,
    ap_fixed<32, 10> proj_overall_scale)
{
#pragma HLS INTERFACE m_axi port = reused_q_ptr offset = slave bundle = gmem0
#pragma HLS INTERFACE m_axi port = reused_k_ptr offset = slave bundle = gmem1
#pragma HLS INTERFACE m_axi port = prev_attn_map offset = slave bundle = gmem2
#pragma HLS INTERFACE m_axi port = new_attn_map offset = slave bundle = gmem3
#pragma HLS INTERFACE m_axi port = new_q_ptr offset = slave bundle = gmem4
#pragma HLS INTERFACE m_axi port = new_k_ptr offset = slave bundle = gmem5
#pragma HLS INTERFACE m_axi port = x_relative1 offset = slave bundle = gmem6
#pragma HLS INTERFACE m_axi port = y_relative1 offset = slave bundle = gmem7
#pragma HLS INTERFACE m_axi port = x_relative2 offset = slave bundle = gmem8
#pragma HLS INTERFACE m_axi port = y_relative2 offset = slave bundle = gmem9
#pragma HLS ARRAY_PARTITION variable = proj_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = q_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = v_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 3
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 3
#pragma HLS ARRAY_PARTITION variable = keep_mask_onchip complete
#pragma HLS ARRAY_PARTITION variable = keep_indices_onchip complete
#pragma HLS ARRAY_PARTITION variable = non_keep_indices_onchip complete
#pragma HLS DATAFLOW

    /*SKIP1*/
    hls::stream<parallel_t> skip1_stream1;
    hls::stream<parallel_t> skip1_stream2;
    hls::stream<parallel_t> skip1_out_stream1;
    hls::stream<parallel_t> skip1_out_stream2;
#pragma HLS STREAM variable = skip1_stream1 depth = N_NUM
#pragma HLS STREAM variable = skip1_stream2 depth = N_NUM
#pragma HLS STREAM variable = skip1_out_stream1 depth = 4
#pragma HLS STREAM variable = skip1_out_stream2 depth = 4
    /*LN1*/
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_temp_stream1;
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_temp_stream2;
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_temp_stream3;
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_temp_stream4;
    hls::stream<ap_fixed<32, 10>> ln1_A_stream;
    hls::stream<ap_fixed<32, 10>> ln1_B_stream;
    hls::stream<parallel_t> ln1_out_stream1;
    hls::stream<parallel_t> ln1_out_stream2;
    hls::stream<parallel_t> ln1_out_stream1_q;
    hls::stream<parallel_t> ln1_out_stream1_k;
    hls::stream<parallel_t> ln1_out_stream1_v;
    hls::stream<parallel_t> ln1_out_stream2_q;
    hls::stream<parallel_t> ln1_out_stream2_k;
    hls::stream<parallel_t> ln1_out_stream2_v;
#pragma HLS STREAM variable = ln1_temp_stream1 depth = 4
#pragma HLS STREAM variable = ln1_temp_stream2 depth = 4
#pragma HLS STREAM variable = ln1_temp_stream3 depth = 4
#pragma HLS STREAM variable = ln1_temp_stream4 depth = 4
#pragma HLS STREAM variable = ln1_A_stream depth = 4
#pragma HLS STREAM variable = ln1_B_stream depth = 4
#pragma HLS STREAM variable = ln1_out_stream1 depth = 4
#pragma HLS STREAM variable = ln1_out_stream2 depth = 4
#pragma HLS STREAM variable = ln1_out_stream1_q depth = 4
#pragma HLS STREAM variable = ln1_out_stream1_k depth = 4
#pragma HLS STREAM variable = ln1_out_stream1_v depth = 4
#pragma HLS STREAM variable = ln1_out_stream2_q depth = 4
#pragma HLS STREAM variable = ln1_out_stream2_k depth = 4
#pragma HLS STREAM variable = ln1_out_stream2_v depth = 4

    /*LN2*/
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln2_temp_stream1;
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln2_temp_stream2;
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln2_temp_stream3;
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln2_temp_stream4;
    hls::stream<ap_fixed<32, 10>> ln2_A_stream;
    hls::stream<ap_fixed<32, 10>> ln2_B_stream;
    hls::stream<parallel_t> ln2_out_stream1;
    hls::stream<parallel_t> ln2_out_stream2;
#pragma HLS STREAM variable = ln2_temp_stream1 depth = 4
#pragma HLS STREAM variable = ln2_temp_stream2 depth = 4
#pragma HLS STREAM variable = ln2_temp_stream3 depth = 4
#pragma HLS STREAM variable = ln2_temp_stream4 depth = 4
#pragma HLS STREAM variable = ln2_A_stream depth = 4
#pragma HLS STREAM variable = ln2_B_stream depth = 4
#pragma HLS STREAM variable = ln2_out_stream1 depth = 4
#pragma HLS STREAM variable = ln2_out_stream2 depth = 4

    /*Q*/
    hls::stream<int> q_temp_stream;
    hls::stream<parallel_t> q_stream_n1_stage1;
    hls::stream<parallel_t> q_stream_n2_stage1;
#pragma HLS STREAM variable = q_temp_stream depth = 4
#pragma HLS STREAM variable = q_stream_n1_stage1 depth = 4
#pragma HLS STREAM variable = q_stream_n2_stage1 depth = 4

    /*K*/
    hls::stream<int> k_temp_stream;
    hls::stream<parallel_t> k_stream_n1_stage1;
    hls::stream<parallel_t> k_stream_n2_stage1;
#pragma HLS STREAM variable = k_temp_stream depth = 4
#pragma HLS STREAM variable = k_stream_n1_stage1 depth = 4
#pragma HLS STREAM variable = k_stream_n2_stage1 depth = 4
    /*V*/
    hls::stream<int> v_temp_stream;
    hls::stream<parallel_t> v_stream_n1_stage1;
    hls::stream<parallel_t> v_stream_n2_stage1;
#pragma HLS STREAM variable = v_temp_stream depth = 4
#pragma HLS STREAM variable = v_stream_n1_stage1 depth = NUM_TOKENS
#pragma HLS STREAM variable = v_stream_n2_stage1 depth = NUM_TOKENS

    /*ATTN*/

    hls::stream<parallel_t> k_stream_r1_ddr("k_stream_r1_ddr");
    hls::stream<parallel_t> k_stream_r2_ddr("k_stream_r2_ddr");
    hls::stream<parallel_t> k_stream_n1_ddr("k_stream_n1_ddr");
    hls::stream<parallel_t> k_stream_n2_ddr("k_stream_n2_ddr");
    hls::stream<parallel_t> q_stream_n1_ddr("q_stream_n1_ddr");
    hls::stream<parallel_t> q_stream_n2_ddr("q_stream_n2_ddr");
    hls::stream<parallel_t> q_stream_r1_ddr("q_stream_r1_ddr");
    hls::stream<parallel_t> q_stream_r2_ddr("q_stream_r2_ddr");
#pragma HLS STREAM variable = k_stream_r1_ddr depth = 64
#pragma HLS STREAM variable = k_stream_r2_ddr depth = 64
#pragma HLS STREAM variable = k_stream_n1_ddr depth = 64
#pragma HLS STREAM variable = k_stream_n2_ddr depth = 64
#pragma HLS STREAM variable = q_stream_n1_ddr depth = 64
#pragma HLS STREAM variable = q_stream_n2_ddr depth = 64
#pragma HLS STREAM variable = q_stream_r1_ddr depth = 64
#pragma HLS STREAM variable = q_stream_r2_ddr depth = 64

    hls::stream<parallel_t> k_stream_r1_for_merge("k_stream_r1_for_merge");
    hls::stream<parallel_t> k_stream_r2_for_merge("k_stream_r2_for_merge");
#pragma HLS STREAM variable = k_stream_r1_for_merge depth = 4
#pragma HLS STREAM variable = k_stream_r2_for_merge depth = 4

    hls::stream<parallel_t> q_stream_r1_stage1("q_stream_r1_stage1");
    hls::stream<parallel_t> q_stream_r2_stage1("q_stream_r2_stage1");
    hls::stream<parallel_t> q_stream_r1_stage2("q_stream_r1_stage2");
    hls::stream<parallel_t> q_stream_r2_stage2("q_stream_r2_stage2");
    hls::stream<parallel_t> q_stream_r1_rpe("q_stream_r1_rpe");
    hls::stream<parallel_t> q_stream_r2_rpe("q_stream_r2_rpe");
#pragma HLS STREAM variable = q_stream_r1_stage1 depth = 4
#pragma HLS STREAM variable = q_stream_r2_stage1 depth = 4
#pragma HLS STREAM variable = q_stream_r1_stage2 depth = 4
#pragma HLS STREAM variable = q_stream_r2_stage2 depth = 4
#pragma HLS STREAM variable = q_stream_r1_rpe depth = N_NUM
#pragma HLS STREAM variable = q_stream_r2_rpe depth = N_NUM

    hls::stream<parallel_t> q_stream_r1_compute("q_stream_r1_compute");
    hls::stream<parallel_t> q_stream_r2_compute("q_stream_r2_compute");
    hls::stream<parallel_t> k_stream_n1_compute("k_stream_n1_for_r");
    hls::stream<parallel_t> k_stream_n2_compute("k_stream_n2_for_r");
#pragma HLS STREAM variable = q_stream_r1_compute depth = R_NUM
#pragma HLS STREAM variable = q_stream_r2_compute depth = R_NUM
#pragma HLS STREAM variable = k_stream_n1_compute depth = 4
#pragma HLS STREAM variable = k_stream_n2_compute depth = 4

    hls::stream<parallel_t> k_stream_n1_stage2("k_stream_n1_stage2");
    hls::stream<parallel_t> k_stream_n2_stage2("k_stream_n2_stage2");
    hls::stream<parallel_t> k_stream_n1_stage3("k_stream_n1_stage3");
    hls::stream<parallel_t> k_stream_n2_stage3("k_stream_n2_stage3");
#pragma HLS STREAM variable = k_stream_n1_stage2 depth = 4
#pragma HLS STREAM variable = k_stream_n2_stage2 depth = 4
#pragma HLS STREAM variable = k_stream_n1_stage3 depth = 4
#pragma HLS STREAM variable = k_stream_n2_stage3 depth = 4
    hls::stream<parallel_t> k_stream_full1_stage2("k_stream_full1_stage2");
    hls::stream<parallel_t> k_stream_full2_stage2("k_stream_full2_stage2");
#pragma HLS STREAM variable = k_stream_full1_stage2 depth = 4
#pragma HLS STREAM variable = k_stream_full2_stage2 depth = 4
    hls::stream<parallel_t> q_stream_n1_stage2("q_stream_n1_stage2");
    hls::stream<parallel_t> q_stream_n2_stage2("q_stream_n2_stage2");
    hls::stream<parallel_t> q_stream_n1_stage3("q_stream_n1_stage3");
    hls::stream<parallel_t> q_stream_n2_stage3("q_stream_n2_stage3");
#pragma HLS STREAM variable = q_stream_n1_stage2 depth = 4
#pragma HLS STREAM variable = q_stream_n2_stage2 depth = 4
#pragma HLS STREAM variable = q_stream_n1_stage3 depth = NUM_TOKENS
#pragma HLS STREAM variable = q_stream_n2_stage3 depth = NUM_TOKENS

    hls::stream<parallel_t> q_stream_n1_rpe("q_stream_n1_rpe");
    hls::stream<parallel_t> q_stream_n2_rpe("q_stream_n2_rpe");
    hls::stream<int> bias_stream_n;
    hls::stream<int> bias_stream_r;
#pragma HLS STREAM variable = q_stream_n1_rpe depth = N_NUM
#pragma HLS STREAM variable = q_stream_n2_rpe depth = N_NUM
#pragma HLS STREAM variable = bias_stream_n depth = NUM_TOKENS
#pragma HLS STREAM variable = bias_stream_r depth = NUM_TOKENS

    hls::stream<hls::vector<int, NUM_HEADS>> qkt_stream_n_pass1;
    hls::stream<hls::vector<int, NUM_HEADS>> qkt_stream_r_pass1;
    hls::stream<hls::vector<int8_t, NUM_HEADS>> qkt_stream_n("qkt_stream_n");
    hls::stream<hls::vector<int8_t, NUM_HEADS>> qkt_stream_r("qkt_stream_r");
    hls::stream<hls::vector<int8_t, NUM_HEADS>> rpe_stream_n("rpe_stream_n");
    hls::stream<hls::vector<int8_t, NUM_HEADS>> rpe_stream_r("rpe_stream_r");

#pragma HLS STREAM variable = qkt_stream_n_pass1 depth = 4
#pragma HLS STREAM variable = qkt_stream_r_pass1 depth = 4
#pragma HLS STREAM variable = qkt_stream_n depth = 64
#pragma HLS STREAM variable = qkt_stream_r depth = 64
#pragma HLS STREAM variable = rpe_stream_n depth = 4
#pragma HLS STREAM variable = rpe_stream_r depth = 4

    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_pass1_n("attn_scores_pass1_n");
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream_n("row_max_stream_n");
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream_n;
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream_n;
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_pass1_r("attn_scores_pass1_r");
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream_r("row_max_stream_r");
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream_r;
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream_r;
#pragma HLS STREAM variable = attn_scores_pass1_n depth = 4
#pragma HLS STREAM variable = row_max_stream_n depth = 4
#pragma HLS STREAM variable = exp_sum_inv_stream_n depth = 4
#pragma HLS STREAM variable = exp_x_stream_n depth = 4
#pragma HLS STREAM variable = attn_scores_pass1_r depth = 4
#pragma HLS STREAM variable = row_max_stream_r depth = 4
#pragma HLS STREAM variable = exp_sum_inv_stream_r depth = 4
#pragma HLS STREAM variable = exp_x_stream_r depth = 4

    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_n;
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_n_v;
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_n_ddr;
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_r0;
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_r;
    hls::stream<hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)>> qkt_stream_n_headsum;
    hls::stream<hls::vector<ap_fixed<32, 4>, (AXIS_DATA_WIDTH / 32)>> qkt_stream_r_headsum;
#pragma HLS STREAM variable = qlog_out_n depth = 4
#pragma HLS STREAM variable = qlog_out_n_v depth = 4
#pragma HLS STREAM variable = qlog_out_n_ddr depth = 4
#pragma HLS STREAM variable = qlog_out_r0 depth = 4
#pragma HLS STREAM variable = qlog_out_r depth = 4
#pragma HLS STREAM variable = qkt_stream_n_headsum depth = NUM_TOKENS
#pragma HLS STREAM variable = qkt_stream_r_headsum depth = NUM_TOKENS
    /*V*/
    hls::stream<parallel_t> v_out_stream1;
    hls::stream<parallel_t> v_out_stream2;
#pragma HLS STREAM variable = v_out_stream1 depth = 4
#pragma HLS STREAM variable = v_out_stream2 depth = 4

    /*PROJ*/
    hls::stream<int> proj_out_temp_stream;
    hls::stream<parallel_t> proj_out_stream1;
    hls::stream<parallel_t> proj_out_stream2;
#pragma HLS STREAM variable = proj_out_temp_stream depth = 4
#pragma HLS STREAM variable = proj_out_stream1 depth = 4
#pragma HLS STREAM variable = proj_out_stream2 depth = 4
    /*SKIP1_ADD*/
    hls::stream<parallel_t> skip1_add_out_stream1;
    hls::stream<parallel_t> skip1_add_out_stream2;
#pragma HLS STREAM variable = skip1_add_out_stream1 depth = 4
#pragma HLS STREAM variable = skip1_add_out_stream2 depth = 4
    /*SKIP2*/
    hls::stream<parallel_t> skip2_stream1;
    hls::stream<parallel_t> skip2_stream2;
    hls::stream<parallel_t> skip2_out_stream1;
    hls::stream<parallel_t> skip2_out_stream2;
#pragma HLS STREAM variable = skip2_stream1 depth = N_NUM
#pragma HLS STREAM variable = skip2_stream2 depth = N_NUM
#pragma HLS STREAM variable = skip2_out_stream1 depth = 4
#pragma HLS STREAM variable = skip2_out_stream2 depth = 4
    /*MLP1*/
    hls::stream<int> mlp1_out_stream1;
    hls::stream<int> mlp1_out_stream2;
    hls::stream<int> mlp1_out_stream3;
    hls::stream<int> mlp1_out_stream4;
#pragma HLS STREAM variable = mlp1_out_stream1 depth = 4
#pragma HLS STREAM variable = mlp1_out_stream2 depth = 4
#pragma HLS STREAM variable = mlp1_out_stream3 depth = 4
#pragma HLS STREAM variable = mlp1_out_stream4 depth = 4
    /*GELU*/
    hls::stream<parallel_t> gelu_out_stream1;
    hls::stream<parallel_t> gelu_out_stream2;
    hls::stream<parallel_t> gelu_out_stream3;
    hls::stream<parallel_t> gelu_out_stream4;
    hls::stream<parallel_t> gelu_out_stream5;
    hls::stream<parallel_t> gelu_out_stream6;
    hls::stream<parallel_t> gelu_out_stream7;
    hls::stream<parallel_t> gelu_out_stream8;
#pragma HLS STREAM variable = gelu_out_stream1 depth = 4
#pragma HLS STREAM variable = gelu_out_stream2 depth = 4
#pragma HLS STREAM variable = gelu_out_stream3 depth = 4
#pragma HLS STREAM variable = gelu_out_stream4 depth = 4
#pragma HLS STREAM variable = gelu_out_stream5 depth = 4
#pragma HLS STREAM variable = gelu_out_stream6 depth = 4
#pragma HLS STREAM variable = gelu_out_stream7 depth = 4
#pragma HLS STREAM variable = gelu_out_stream8 depth = 4
    /*MLP2*/
    hls::stream<hls::vector<int, 4>> mlp2_pass1_out_stream;
    hls::stream<parallel_t> mlp2_out_stream1;
    hls::stream<parallel_t> mlp2_out_stream2;
#pragma HLS STREAM variable = mlp2_pass1_out_stream depth = 4
#pragma HLS STREAM variable = mlp2_out_stream1 depth = 4
#pragma HLS STREAM variable = mlp2_out_stream2 depth = 4
    shortcut<N_NUM>(
        in_stream1, in_stream2,
        skip1_stream1, skip1_stream2,
        skip1_out_stream1, skip1_out_stream2);
    LN_pass1(
        skip1_out_stream1, skip1_out_stream2,
        ln1_temp_stream1, ln1_temp_stream2,
        ln1_temp_stream3, ln1_temp_stream4,
        ln1_A_stream, ln1_B_stream,
        ln1_out_scale, ln1_in_scale_mask, ln1_in_scale_base);
    LN_pass2(
        ln1_temp_stream1, ln1_temp_stream2,
        ln1_temp_stream3, ln1_temp_stream4,
        ln1_out_stream1, ln1_out_stream2, ln1_A_stream, ln1_B_stream,
        ln1_weight, ln1_bias, ln1_a_sign);
    shortcut_qkv<N_NUM>(
        ln1_out_stream1, ln1_out_stream2,
        ln1_out_stream1_q, ln1_out_stream2_q,
        ln1_out_stream1_k, ln1_out_stream2_k,
        ln1_out_stream1_v, ln1_out_stream2_v);
    qkv_proj_pass1(q_weight, ln1_out_stream1_q, ln1_out_stream2_q, q_temp_stream);
    qkv_proj_pass2(q_temp_stream, q_stream_n1_stage1, q_stream_n2_stage1, q_overall_scale);
    qkv_proj_pass1(k_weight, ln1_out_stream1_k, ln1_out_stream2_k, k_temp_stream);
    qkv_proj_pass2(k_temp_stream, k_stream_n1_stage1, k_stream_n2_stage1, k_overall_scale);
    qkv_proj_pass1(v_weight, ln1_out_stream1_v, ln1_out_stream2_v, v_temp_stream);
    qkv_proj_pass2(v_temp_stream, v_stream_n1_stage1, v_stream_n2_stage1, v_overall_scale);

    shortcut<N_NUM>(q_stream_n1_stage1, q_stream_n2_stage1, q_stream_n1_stage2, q_stream_n2_stage2, q_stream_n1_ddr, q_stream_n2_ddr);
    shortcut<N_NUM>(q_stream_n1_stage2, q_stream_n2_stage2, q_stream_n1_stage3, q_stream_n2_stage3, q_stream_n1_rpe, q_stream_n2_rpe);
    shortcut<N_NUM>(k_stream_n1_stage1, k_stream_n2_stage1, k_stream_n1_ddr, k_stream_n2_ddr, k_stream_n1_stage2, k_stream_n2_stage2);
    if (R_NUM != 0)
    {

        shortcut<N_NUM>(k_stream_n1_stage2, k_stream_n2_stage2, k_stream_n1_stage3, k_stream_n2_stage3, k_stream_n1_compute, k_stream_n2_compute);
    }
    else
    {
        shortcut_nosense<N_NUM>(k_stream_n1_stage2, k_stream_n2_stage2, k_stream_n1_stage3, k_stream_n2_stage3);
    }

    k_stream_r(reused_k_ptr, k_stream_r1_ddr, k_stream_r2_ddr, k_stream_r1_for_merge, k_stream_r2_for_merge);
    q_stream_r(reused_q_ptr, q_stream_r1_stage1, q_stream_r2_stage1);
    shortcut<R_NUM>(q_stream_r1_stage1, q_stream_r2_stage1, q_stream_r1_stage2, q_stream_r2_stage2, q_stream_r1_compute, q_stream_r2_compute);
    shortcut<R_NUM>(q_stream_r1_stage2, q_stream_r2_stage2, q_stream_r1_ddr, q_stream_r2_ddr, q_stream_r1_rpe, q_stream_r2_rpe);

    merge_k_stream(k_stream_n1_stage3, k_stream_n2_stage3, k_stream_r1_for_merge, k_stream_r2_for_merge, k_stream_full1_stage2, k_stream_full2_stage2);
    save_stream2ddr(q_stream_n1_ddr, q_stream_n2_ddr, q_stream_r1_ddr, q_stream_r2_ddr, keep_mask_onchip, new_q_ptr);
    save_stream2ddr(k_stream_n1_ddr, k_stream_n2_ddr, k_stream_r1_ddr, k_stream_r2_ddr, keep_mask_onchip, new_k_ptr);

    Q_Kt_n_pass1(
        q_stream_n1_stage3, q_stream_n2_stage3,
        k_stream_full1_stage2, k_stream_full2_stage2,
        qkt_stream_n_pass1);
    Q_Kt_n_pass2(
        q_scale, k_scale, qkt_out_scale, attn_scale,
        qkt_stream_n_pass1,
        qkt_stream_n);
    Q_Kt_r_pass1(
        q_stream_r1_compute, q_stream_r2_compute,
        k_stream_n1_compute, k_stream_n2_compute,
        qkt_stream_r_pass1);
    Q_Kt_r_pass2(
        q_scale, k_scale, qkt_out_scale, attn_scale,
        qkt_stream_r_pass1,
        qkt_stream_r);
    relative_position_embedding_n(q_stream_n1_rpe, q_stream_n2_rpe, keep_indices_onchip, y_relative1, x_relative1, bias_stream_n);
    relative_position_embedding_r(q_stream_r1_rpe, q_stream_r2_rpe, keep_indices_onchip, non_keep_indices_onchip, y_relative2, x_relative2, bias_stream_r);
    relative_position_embedding_add<N_NUM * NUM_TOKENS>(qkt_stream_n, bias_stream_n, rpe_stream_n, qkt_scale, rpe_scale);
    relative_position_embedding_add<N_NUM * R_NUM>(qkt_stream_r, bias_stream_r, rpe_stream_r, qkt_scale, rpe_scale);
    softmax_pass1_n(rpe_stream_n, attn_scores_pass1_n, row_max_stream_n);
    softmax_pass2_n(attn_scores_pass1_n, row_max_stream_n, exp_sum_inv_stream_n, exp_x_stream_n);
    softmax_pass3_n(exp_x_stream_n, exp_sum_inv_stream_n, qlog_out_n);
    softmax_pass1_r(rpe_stream_r, attn_scores_pass1_r, row_max_stream_r);
    softmax_pass2_r(attn_scores_pass1_r, row_max_stream_r, exp_sum_inv_stream_r, exp_x_stream_r);
    softmax_pass3_r(exp_x_stream_r, exp_sum_inv_stream_r, qlog_out_r0);
    shortcut_qlog<N_NUM * NUM_TOKENS>(qlog_out_n, qlog_out_n_v, qlog_out_n_ddr);
    prepare_attn_map_n(qlog_out_n_ddr, qkt_stream_n_headsum);
    prepare_attn_map_r1(qlog_out_r0, qlog_out_r, keep_mask_onchip);
    prepare_attn_map_r2(qlog_out_r, qkt_stream_r_headsum);
    save_attn_map(new_attn_map, qkt_stream_n_headsum, qkt_stream_r_headsum, keep_mask_onchip);
    matmul_v(
        qlog_out_n_v,
        v_stream_n1_stage1, v_stream_n2_stage1,
        v_out_stream1, v_out_stream2,
        v_scale, v_out_scale);
    qkv_proj_pass1(proj_weight, v_out_stream1, v_out_stream2, proj_out_temp_stream);
    qkv_proj_pass2(proj_out_temp_stream, proj_out_stream1, proj_out_stream2, proj_overall_scale);
    add_shortcut(
        proj_out_stream1, proj_out_stream2,
        skip1_stream1, skip1_stream2,
        skip1_add_out_stream1, skip1_add_out_stream2,
        skip1_add_overall_scale);

    shortcut<N_NUM>(
        skip1_add_out_stream1, skip1_add_out_stream2,
        skip2_out_stream1, skip2_out_stream2,
        skip2_stream1, skip2_stream2);

    LN_pass1(
        skip2_out_stream1, skip2_out_stream2,
        ln2_temp_stream1, ln2_temp_stream2,
        ln2_temp_stream3, ln2_temp_stream4,
        ln2_A_stream, ln2_B_stream,
        ln2_out_scale, ln2_in_scale_mask,
        ln2_in_scale_base);
    LN_pass2(
        ln2_temp_stream1, ln2_temp_stream2,
        ln2_temp_stream3, ln2_temp_stream4,
        ln2_out_stream1, ln2_out_stream2,
        ln2_A_stream, ln2_B_stream,
        ln2_weight, ln2_bias, ln2_a_sign);
    mlp1(mlp1_weight, ln2_out_stream1, ln2_out_stream2, mlp1_out_stream1, mlp1_out_stream2, mlp1_out_stream3, mlp1_out_stream4);
    gelu(
        mlp1_out_stream1, mlp1_out_stream2,
        mlp1_out_stream3, mlp1_out_stream4,
        gelu_out_stream1, gelu_out_stream2,
        gelu_out_stream3, gelu_out_stream4,
        gelu_out_stream5, gelu_out_stream6,
        gelu_out_stream7, gelu_out_stream8,
        mlp1_output_scale, mlp1_input_overall_scale);
    mlp2_pass1(
        mlp2_weight,
        gelu_out_stream1, gelu_out_stream2,
        gelu_out_stream3, gelu_out_stream4,
        gelu_out_stream5, gelu_out_stream6,
        gelu_out_stream7, gelu_out_stream8,
        mlp2_pass1_out_stream);
    mlp2_pass2(mlp2_pass1_out_stream, mlp2_out_stream1, mlp2_out_stream2, mlp2_overall_scale);
    add_shortcut(
        mlp2_out_stream1, mlp2_out_stream2,
        skip2_stream1, skip2_stream2,
        out_stream1, out_stream2,
        skip2_add_overall_scale);
}

void mlp_proj_top(
    ap_int<72> proj_weight[TOKEN_DIM][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> mlp1_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    ap_int<72> mlp2_weight[TOKEN_DIM][4][ceildiv(TOKEN_DIM, 9)],
    hls::stream<parallel_t> &in_stream1,
    hls::stream<parallel_t> &in_stream2,
    hls::stream<parallel_t> &out_stream1,
    hls::stream<parallel_t> &out_stream2,

    ap_fixed<16, 2> proj_overall_scale,
    ap_fixed<32, 10> mlp1_input_overall_scale,
    ap_fixed<32, 10> mlp1_output_scale,
    ap_fixed<16, 2> mlp2_overall_scale)
{
#pragma HLS ARRAY_PARTITION variable = proj_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 3
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 2
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 3
#pragma HLS DATAFLOW

    /*PROJ*/
    hls::stream<int> proj_out_temp_stream;
    hls::stream<parallel_t> proj_out_stream1;
    hls::stream<parallel_t> proj_out_stream2;
    /*MLP1*/
    hls::stream<int> mlp1_out_stream1;
    hls::stream<int> mlp1_out_stream2;
    hls::stream<int> mlp1_out_stream3;
    hls::stream<int> mlp1_out_stream4;
    /*GELU*/
    hls::stream<parallel_t> gelu_out_stream1;
    hls::stream<parallel_t> gelu_out_stream2;
    hls::stream<parallel_t> gelu_out_stream3;
    hls::stream<parallel_t> gelu_out_stream4;
    hls::stream<parallel_t> gelu_out_stream5;
    hls::stream<parallel_t> gelu_out_stream6;
    hls::stream<parallel_t> gelu_out_stream7;
    hls::stream<parallel_t> gelu_out_stream8;
    /*MLP2*/
    hls::stream<hls::vector<int, 4>> mlp2_pass1_out_stream;

    qkv_proj_pass1(proj_weight, in_stream1, in_stream2, proj_out_temp_stream);
    qkv_proj_pass2(proj_out_temp_stream, proj_out_stream1, proj_out_stream2, proj_overall_scale);
    mlp1(mlp1_weight, proj_out_stream1, proj_out_stream2, mlp1_out_stream1, mlp1_out_stream2, mlp1_out_stream3, mlp1_out_stream4);
    gelu(
        mlp1_out_stream1, mlp1_out_stream2,
        mlp1_out_stream3, mlp1_out_stream4,
        gelu_out_stream1, gelu_out_stream2,
        gelu_out_stream3, gelu_out_stream4,
        gelu_out_stream5, gelu_out_stream6,
        gelu_out_stream7, gelu_out_stream8,
        mlp1_output_scale, mlp1_input_overall_scale);
    mlp2_pass1(
        mlp2_weight,
        gelu_out_stream1, gelu_out_stream2,
        gelu_out_stream3, gelu_out_stream4,
        gelu_out_stream5, gelu_out_stream6,
        gelu_out_stream7, gelu_out_stream8,
        mlp2_pass1_out_stream);
    mlp2_pass2(mlp2_pass1_out_stream, out_stream1, out_stream2, mlp2_overall_scale);
}