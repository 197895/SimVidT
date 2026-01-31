#include "common.h"

void qkv_proj_pass1_v5(
    ap_int<72> weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
    ap_int<8> in_array[2][QKV_PROJ_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 3
    ap_int<8> input_array[2][4][QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 3

    int result_array[2][QKV_PROJ_TOKEN_NUM * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = result_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array complete dim = 2

    for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)
    load_input:
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            parallel_t input_vec1 = input_stream1[token].read();
            parallel_t input_vec2 = input_stream2[token].read();
            for (int num = 0; num < QKV_PROJ_TOKEN_NUM; num++)
            {
#pragma HLS UNROLL
                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    in_array[token][num][k] = input_vec1[k];
                    in_array[token][num][PARALLEL_DIM + k] = input_vec2[k];
                }
            }
        }
    reorganize_data:
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            for (int token_idx = 0; token_idx < QKV_PROJ_TOKEN_NUM; token_idx++)
            {
#pragma HLS UNROLL
                for (int dim_idx = 0; dim_idx < TOKEN_DIM; dim_idx++)
                {
#pragma HLS UNROLL
                    int linear_idx = token_idx * TOKEN_DIM + dim_idx;
                    int part = linear_idx / QKV_PROJ_DSP;
                    int offset = linear_idx % QKV_PROJ_DSP;
                    input_array[token][part][offset] = in_array[token][token_idx][dim_idx];
                }
            }
        }
    linear_main_loop:
        for (int j = 0; j < QKV_PROJ_INNER_LOOP_COUNT / 4; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = QKV_PROJ_INNER_LOOP_COUNT / 4 max = QKV_PROJ_INNER_LOOP_COUNT / 4
#pragma HLS PIPELINE II = 4
        part_loop:
            for (int part = 0; part < 4; part++)
            {
#pragma HLS PIPELINE II = 1
                ap_int<8> weight_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1
            load_weight:
                for (int k = 0; k < ceildiv(QKV_PROJ_DSP, 9); k++)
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
                        if (k * 9 + e >= QKV_PROJ_DSP)
                            break;
                        weight_array[k * 9 + e] = array_temp[e];
                    }
                }

            compute_linear:
                int result1_array[QKV_PROJ_DSP];
                int result2_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = result1_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result2_array complete dim = 1
                dual_dot_product_int8_array<QKV_PROJ_DSP>(
                    input_array[0][part], input_array[1][part],
                    weight_array,
                    result1_array, result2_array);
                // Store results back to result_array

                for (int dim_idx = 0; dim_idx < QKV_PROJ_DSP; dim_idx++)
                {
#pragma HLS UNROLL
                    result_array[0][part * QKV_PROJ_DSP + dim_idx] = result1_array[dim_idx];
                    result_array[1][part * QKV_PROJ_DSP + dim_idx] = result2_array[dim_idx];
                }
            }
            hls::vector<int, QKV_PROJ_TOKEN_NUM> out_vec1;
            hls::vector<int, QKV_PROJ_TOKEN_NUM> out_vec2;
        token_sum:
            for (int token_idx = 0; token_idx < QKV_PROJ_TOKEN_NUM; token_idx++)
            {
#pragma HLS UNROLL
                int sum1 = 0;
                int sum2 = 0;
                for (int dim_idx = 0; dim_idx < TOKEN_DIM; dim_idx++)
                {
#pragma HLS UNROLL
                    sum1 += result_array[0][token_idx * TOKEN_DIM + dim_idx];
                    sum2 += result_array[1][token_idx * TOKEN_DIM + dim_idx];
                }
                out_vec1[token_idx] = sum1;
                out_vec2[token_idx] = sum2;
            }
        stream_output:
            out_stream[0].write(out_vec1);
            out_stream[1].write(out_vec2);
        }
    }
}


void qkv_proj_pass1_v6(
    ap_int<72> weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2


    ap_int<8> input_array[2][4][QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 3
    parallel_t input_vec1;
    parallel_t input_vec2;
    
    for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)
    load_input:
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            
            input_vec1 = input_stream1[token].read();
            input_vec2 = input_stream2[token].read();
        }

    
    fill_synthetic_input:
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            for (int part = 0; part < 4; part++)
            {
#pragma HLS UNROLL
                for (int dsp_d = 0; dsp_d < QKV_PROJ_DSP; dsp_d++)
                {
#pragma HLS UNROLL
                                        input_array[token][part][dsp_d] = input_vec1[token + part + dsp_d];
                }
            }
        }

        linear_main_loop:
        for (int j = 0; j < QKV_PROJ_INNER_LOOP_COUNT / 4; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = QKV_PROJ_INNER_LOOP_COUNT / 4 max = QKV_PROJ_INNER_LOOP_COUNT / 4
#pragma HLS PIPELINE II = 4

                        hls::vector<int, QKV_PROJ_TOKEN_NUM> out_vec1 = {0};
            hls::vector<int, QKV_PROJ_TOKEN_NUM> out_vec2 = {0};
            for (int idx = 0; idx < QKV_PROJ_TOKEN_NUM; idx++)
            {
#pragma HLS UNROLL
                out_vec1[idx] = 0;
                out_vec2[idx] = 0;
            }

        part_loop:
            for (int part = 0; part < 4; part++)
            {
#pragma HLS PIPELINE II = 1
                                ap_int<8> weight_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1
            load_weight:
                for (int k = 0; k < ceildiv(QKV_PROJ_DSP, 9); k++)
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
                        if (k * 9 + e >= QKV_PROJ_DSP)
                            break;
                        weight_array[k * 9 + e] = array_temp[e];
                    }
                }

            compute_linear:
                int result1_array[QKV_PROJ_DSP];
                int result2_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = result1_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result2_array complete dim = 1

                                dual_dot_product_int8_array<QKV_PROJ_DSP>(
                    input_array[0][part], input_array[1][part],
                    weight_array,
                    result1_array, result2_array);

                                                int partial_sum1 = 0;
                int partial_sum2 = 0;
                for (int dim_idx = 0; dim_idx < QKV_PROJ_DSP; dim_idx++)
                {
#pragma HLS UNROLL
                    partial_sum1 += result1_array[dim_idx];
                    partial_sum2 += result2_array[dim_idx];
                }

                                                for (int token_idx = 0; token_idx < 2; token_idx++)
                {
#pragma HLS UNROLL
                    out_vec1[token_idx] = partial_sum1;
                    out_vec2[token_idx] = partial_sum2;
                }
            stream_output:
                out_stream[0].write(out_vec1);
                out_stream[1].write(out_vec2);
            }

                    }
    }
}
void qkv_proj_pass1_v7(
    ap_int<72> weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2

        // ap_int<8> input_array[2][4][QKV_PROJ_DSP];  <-- REMOVED

    parallel_t input_vec1;
    parallel_t input_vec2;

    for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

            load_input:
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            input_vec1 = input_stream1[token].read();
            input_vec2 = input_stream2[token].read();
        }

    linear_main_loop:
        for (int j = 0; j < QKV_PROJ_INNER_LOOP_COUNT / 4; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = QKV_PROJ_INNER_LOOP_COUNT / 4 max = QKV_PROJ_INNER_LOOP_COUNT / 4
#pragma HLS PIPELINE II = 4
                                    int overall_sum1[2] = {0, 0};
            int overall_sum2[2] = {0, 0};
#pragma HLS ARRAY_PARTITION variable = overall_sum1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = overall_sum2 complete dim = 1

        part_loop:
            for (int part = 0; part < 4; part++)
            {
#pragma HLS PIPELINE II = 1 
                                                ap_int<8> local_input_chunk[2][QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = local_input_chunk complete dim = 0

                                for (int dsp_d = 0; dsp_d < QKV_PROJ_DSP; dsp_d++)
                {
#pragma HLS UNROLL
                                                            local_input_chunk[0][dsp_d] = input_vec1[0 + part + dsp_d];
                    local_input_chunk[1][dsp_d] = input_vec1[1 + part + dsp_d];
                }

                                ap_int<8> weight_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1
            load_weight:
                for (int k = 0; k < ceildiv(QKV_PROJ_DSP, 9); k++)
                {
#pragma HLS UNROLL
                    ap_int<72> storage_temp = weight[j * 4 + part][k];                     for (int e = 0; e < 9; e++)
                    {
#pragma HLS UNROLL
                        if (k * 9 + e < QKV_PROJ_DSP)
                        {
                            weight_array[k * 9 + e] = storage_temp.range(e * 8 + 7, e * 8);
                        }
                    }
                }

                                int result1_array[QKV_PROJ_DSP];
                int result2_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = result1_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result2_array complete dim = 1

                dual_dot_product_int8_array<QKV_PROJ_DSP>(
                    local_input_chunk[0], local_input_chunk[1],                     weight_array,
                    result1_array, result2_array);

                                int partial_sum1 = 0;
                int partial_sum2 = 0;
                for (int dim_idx = 0; dim_idx < QKV_PROJ_DSP; dim_idx++)
                {
#pragma HLS UNROLL
                    partial_sum1 += result1_array[dim_idx];
                    partial_sum2 += result2_array[dim_idx];
                }

                                overall_sum1[0] += partial_sum1;
                overall_sum1[1] += partial_sum1;                 overall_sum2[0] += partial_sum2;
                overall_sum2[1] += partial_sum2;
            } // end part_loop

                                    hls::vector<int, QKV_PROJ_TOKEN_NUM> out_vec1;
            hls::vector<int, QKV_PROJ_TOKEN_NUM> out_vec2;
            for (int token_idx = 0; token_idx < QKV_PROJ_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL
                if (token_idx < 2)
                {
                    out_vec1[token_idx] = overall_sum1[token_idx];
                    out_vec2[token_idx] = overall_sum2[token_idx];
                }
                else
                {
                    out_vec1[token_idx] = 0;
                    out_vec2[token_idx] = 0;
                }
            }

            out_stream[0].write(out_vec1);
            out_stream[1].write(out_vec2);
        } // end linear_main_loop
    } // end outer for i
}

void qkv_proj_pass1_v8(
    ap_int<72> weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2

    for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

    linear_main_loop:
        for (int j = 0; j < QKV_PROJ_INNER_LOOP_COUNT / 4; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = QKV_PROJ_INNER_LOOP_COUNT / 4 max = QKV_PROJ_INNER_LOOP_COUNT / 4

                        parallel_t input_vec_a_0 = input_stream1[0].read();
            parallel_t input_vec_a_1 = input_stream1[1].read();
            parallel_t input_vec_b_0 = input_stream2[0].read();
            parallel_t input_vec_b_1 = input_stream2[1].read();

        part_loop:
            for (int part = 0; part < 4; part++)
            {
#pragma HLS PIPELINE II = 1 
                ap_int<8> local_input_chunk[2][QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = local_input_chunk complete dim = 0
                ap_int<8> local_weight_chunk[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = local_weight_chunk complete dim = 0
                int local_result1_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result1_array complete dim = 1
                int local_result2_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result2_array complete dim = 1

                                for (int k = 0; k < QKV_PROJ_DSP; ++k)
                {
#pragma HLS UNROLL
                    if (k < PARALLEL_DIM)
                    {

                        local_input_chunk[0][k] = input_vec_a_0[k];
                        local_input_chunk[1][k] = input_vec_a_1[k];
                    }
                    else if (k < 2 * PARALLEL_DIM)
                    {
                        local_input_chunk[0][k] = input_vec_b_0[k - PARALLEL_DIM];
                        local_input_chunk[1][k] = input_vec_b_1[k - PARALLEL_DIM];
                    }
                    else
                    {
                        local_input_chunk[0][k] = part + k;
                        local_input_chunk[1][k] = part - k;
                    }
                }

                                for (int k = 0; k < ceildiv(QKV_PROJ_DSP, 9); k++)
                {
#pragma HLS UNROLL
                    ap_int<72> storage_temp = weight[j * 4 + part][k];
                    for (int e = 0; e < 9; e++)
                    {
#pragma HLS UNROLL
                        if (k * 9 + e < QKV_PROJ_DSP)
                        {
                            local_weight_chunk[k * 9 + e] = storage_temp.range(e * 8 + 7, e * 8);
                        }
                    }
                }

                                dual_dot_product_int8_array<QKV_PROJ_DSP>(
                    local_input_chunk[0], local_input_chunk[1],
                    local_weight_chunk,
                    local_result1_array, local_result2_array);

                                int local_sum1 = reduce_sum<QKV_PROJ_DSP>(local_result1_array);
                int local_sum2 = reduce_sum<QKV_PROJ_DSP>(local_result2_array);

                                                                out_stream[0].write(local_sum1);
                out_stream[1].write(local_sum2);
                // *****************************************************

            } // end part_loop

            
        } // end linear_main_loop
    } // end outer for i
}

void qkv_proj_pass1_v9(
    ap_int<72> weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2

    parallel_t input_vec_a_0;
    parallel_t input_vec_a_1;
    parallel_t input_vec_b_0;
    parallel_t input_vec_b_1;
    ap_int<8> local_input_chunk[2][QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = local_input_chunk complete dim = 0
    ap_int<8> local_weight_chunk[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = local_weight_chunk complete dim = 0
    int local_result1_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result1_array complete dim = 1
    int local_result2_array[QKV_PROJ_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result2_array complete dim = 1
    for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

    linear_main_loop:
        for (int j = 0; j < QKV_PROJ_INNER_LOOP_COUNT; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = QKV_PROJ_INNER_LOOP_COUNT max = QKV_PROJ_INNER_LOOP_COUNT
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = 1
            bool is_output = j % QKV_PROJ_TOKEN_NUM == 0;
            if (is_output)
            {
                                input_vec_a_0 = input_stream1[0].read();
                input_vec_a_1 = input_stream1[1].read();
                input_vec_b_0 = input_stream2[0].read();
                input_vec_b_1 = input_stream2[1].read();
                for (int k = 0; k < QKV_PROJ_DSP; ++k)
                {
#pragma HLS UNROLL
                    if (k < PARALLEL_DIM)
                    {

                        local_input_chunk[0][k] = input_vec_a_0[k];
                        local_input_chunk[1][k] = input_vec_a_1[k];
                    }
                    else if (k < 2 * PARALLEL_DIM)
                    {
                        local_input_chunk[0][k] = input_vec_b_0[k - PARALLEL_DIM];
                        local_input_chunk[1][k] = input_vec_b_1[k - PARALLEL_DIM];
                    }
                    else
                    {
                        local_input_chunk[0][k] = k;
                        local_input_chunk[1][k] = k;
                    }
                }
            }

                        for (int k = 0; k < ceildiv(QKV_PROJ_DSP, 9); k++)
            {
#pragma HLS UNROLL
                ap_int<72> storage_temp = weight[j][k];
                for (int e = 0; e < 9; e++)
                {
#pragma HLS UNROLL
                    if (k * 9 + e < QKV_PROJ_DSP)
                    {
                        local_weight_chunk[k * 9 + e] = storage_temp.range(e * 8 + 7, e * 8);
                    }
                }
            }

                        dual_dot_product_int8_array<QKV_PROJ_DSP>(
                local_input_chunk[0], local_input_chunk[1],
                local_weight_chunk,
                local_result1_array, local_result2_array);
            int local_sum1 = reduce_sum<QKV_PROJ_DSP>(local_result1_array);
            int local_sum2 = reduce_sum<QKV_PROJ_DSP>(local_result2_array);
            if (is_output)
            {
                out_stream[0].write(local_sum1);
                out_stream[1].write(local_sum2);
            }

        } // end linear_main_loop
    } // end outer for i
}

void qkv_proj_pass2_v5(
    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> in_stream[2],
    hls::stream<parallel_t> out_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream2[PARALLEL_TOKEN_NUM],
    ap_fixed<32, 10> overall_scale)
{
        const int VEC_PER_LINE = ceildiv(TOKEN_DIM, QKV_PROJ_TOKEN_NUM);
        const int CHUNKS = TOKEN_DIM / PARALLEL_DIM;

        int8_t buf0[TOKEN_DIM];
    int8_t buf1[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = buf0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = buf1 complete dim = 1

        for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                for (int v = 0; v < VEC_PER_LINE; v++)
        {
#pragma HLS PIPELINE II = 1
                        hls::vector<int, QKV_PROJ_TOKEN_NUM> vec0 = in_stream[0].read();
            hls::vector<int, QKV_PROJ_TOKEN_NUM> vec1 = in_stream[1].read();

                        int requant_tmp0[QKV_PROJ_TOKEN_NUM];
            int requant_tmp1[QKV_PROJ_TOKEN_NUM];
            int8_t qval0[QKV_PROJ_TOKEN_NUM];
            int8_t qval1[QKV_PROJ_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = requant_tmp0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = requant_tmp1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = qval0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = qval1 complete dim = 1

                        for (int k = 0; k < QKV_PROJ_TOKEN_NUM; k++)
            {
#pragma HLS UNROLL
                #pragma HLS BIND_OP variable = requant_tmp0 op = mul impl = dsp latency = 3
                requant_tmp0[k] = vec0[k] * overall_scale;
                qval0[k] = clip_to_int8(requant_tmp0[k]);

#pragma HLS BIND_OP variable = requant_tmp1 op = mul impl = dsp latency = 3
                requant_tmp1[k] = vec1[k] * overall_scale;
                qval1[k] = clip_to_int8(requant_tmp1[k]);
            }

                        for (int k = 0; k < QKV_PROJ_TOKEN_NUM; k++)
            {
#pragma HLS UNROLL
                int pos = v * QKV_PROJ_TOKEN_NUM + k;
                if (pos < TOKEN_DIM)
                {
                    buf0[pos] = qval0[k];
                    buf1[pos] = qval1[k];
                }
            }
        } 
        parallel_t out_vec0[2];
        parallel_t out_vec1[2];
#pragma HLS ARRAY_PARTITION variable = out_vec0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = out_vec1 complete dim = 1

        for (int e = 0; e < PARALLEL_DIM; e++)
        {
#pragma HLS UNROLL
            out_vec0[0][e] = buf0[e];
            out_vec1[0][e] = buf0[e + PARALLEL_DIM];
            out_vec0[1][e] = buf1[e];
            out_vec1[1][e] = buf1[e + PARALLEL_DIM];
        }
        out_stream1[0].write(out_vec0[0]);
        out_stream2[0].write(out_vec1[0]);
        out_stream1[1].write(out_vec0[1]);
        out_stream2[1].write(out_vec1[1]);

    } // end for i
}

void qkv_proj_pass2_v9(
    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> in_stream[2],
    hls::stream<parallel_t> out_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream2[PARALLEL_TOKEN_NUM],
    ap_fixed<32, 10> overall_scale)
{
        const int VEC_PER_LINE = ceildiv(TOKEN_DIM, QKV_PROJ_TOKEN_NUM);
        const int CHUNKS = TOKEN_DIM / PARALLEL_DIM;

        int8_t buf0[TOKEN_DIM];
    int8_t buf1[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = buf0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = buf1 complete dim = 1

        for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                for (int v = 0; v < Q_KT_N_INNER_LOOP_COUNT; v++)
        {
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = 1
                        hls::vector<int, QKV_PROJ_TOKEN_NUM> vec0 = in_stream[0].read();
            hls::vector<int, QKV_PROJ_TOKEN_NUM> vec1 = in_stream[1].read();

                        int requant_tmp0[QKV_PROJ_TOKEN_NUM];
            int requant_tmp1[QKV_PROJ_TOKEN_NUM];
            int8_t qval0[QKV_PROJ_TOKEN_NUM];
            int8_t qval1[QKV_PROJ_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = requant_tmp0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = requant_tmp1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = qval0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = qval1 complete dim = 1

                        for (int k = 0; k < QKV_PROJ_TOKEN_NUM; k++)
            {
#pragma HLS UNROLL
                #pragma HLS BIND_OP variable = requant_tmp0 op = mul impl = dsp latency = 3
                requant_tmp0[k] = vec0[k] * overall_scale;
                qval0[k] = clip_to_int8(requant_tmp0[k]);

#pragma HLS BIND_OP variable = requant_tmp1 op = mul impl = dsp latency = 3
                requant_tmp1[k] = vec1[k] * overall_scale;
                qval1[k] = clip_to_int8(requant_tmp1[k]);
            }

                        for (int k = 0; k < QKV_PROJ_TOKEN_NUM; k++)
            {
#pragma HLS UNROLL
                int pos = v * QKV_PROJ_TOKEN_NUM + k;
                if (pos < TOKEN_DIM)
                {
                    buf0[pos] = qval0[k];
                    buf1[pos] = qval1[k];
                }
            }
        } 
        parallel_t out_vec0[2];
        parallel_t out_vec1[2];
#pragma HLS ARRAY_PARTITION variable = out_vec0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = out_vec1 complete dim = 1

        for (int e = 0; e < PARALLEL_DIM; e++)
        {
#pragma HLS UNROLL
            out_vec0[0][e] = buf0[e];
            out_vec1[0][e] = buf0[e + PARALLEL_DIM];
            out_vec0[1][e] = buf1[e];
            out_vec1[1][e] = buf1[e + PARALLEL_DIM];
        }
        out_stream1[0].write(out_vec0[0]);
        out_stream2[0].write(out_vec1[0]);
        out_stream1[1].write(out_vec0[1]);
        out_stream2[1].write(out_vec1[1]);

    } // end for i
}

void mlp1_pass1_v5(
    ap_int<72> weight[ceildiv((TOKEN_DIM * (4 * TOKEN_DIM)), MLP_DSP)][ceildiv(MLP_DSP, 9)],
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
    hls::stream<hls::vector<int, MLP1_TOKEN_NUM>> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2

    ap_int<8> in_array[2][MLP1_TOKEN_NUM][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 3

    ap_int<8> input_array[2][4][MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 3

    int result_array[2][MLP1_TOKEN_NUM * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = result_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array complete dim = 2

    for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)
    load_input:
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            parallel_t input_vec1 = input_stream1[token].read();
            parallel_t input_vec2 = input_stream2[token].read();
            for (int num = 0; num < MLP1_TOKEN_NUM; num++)
            {
#pragma HLS UNROLL
                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    in_array[token][num][k] = input_vec1[k];
                    in_array[token][num][PARALLEL_DIM + k] = input_vec2[k];
                }
            }
        }

    reorganize_data:
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            for (int token_idx = 0; token_idx < MLP1_TOKEN_NUM; token_idx++)
            {
#pragma HLS UNROLL
                for (int dim_idx = 0; dim_idx < TOKEN_DIM; dim_idx++)
                {
#pragma HLS UNROLL
                    int linear_idx = token_idx * TOKEN_DIM + dim_idx;
                    int part = linear_idx / MLP_DSP;
                    int offset = linear_idx % MLP_DSP;
                    input_array[token][part][offset] = in_array[token][token_idx][dim_idx];
                }
            }
        }

    linear_main_loop:
        for (int j = 0; j < QKV_PROJ_INNER_LOOP_COUNT / 4; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = QKV_PROJ_INNER_LOOP_COUNT / 4 max = QKV_PROJ_INNER_LOOP_COUNT / 4
#pragma HLS PIPELINE II = 4
        part_loop:
            for (int part = 0; part < 4; part++)
            {
#pragma HLS PIPELINE II = 1
                ap_int<8> weight_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1

            load_weight:
                for (int k = 0; k < ceildiv(MLP_DSP, 9); k++)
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
                        if (k * 9 + e >= MLP_DSP)
                            break;
                        weight_array[k * 9 + e] = array_temp[e];
                    }
                }

            compute_linear:
                int result1_array[MLP_DSP];
                int result2_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = result1_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result2_array complete dim = 1

                dual_dot_product_int8_array<MLP_DSP>(
                    input_array[0][part], input_array[1][part],
                    weight_array,
                    result1_array, result2_array);

                // Store results back to result_array
                for (int dim_idx = 0; dim_idx < MLP_DSP; dim_idx++)
                {
#pragma HLS UNROLL
                    result_array[0][part * MLP_DSP + dim_idx] = result1_array[dim_idx];
                    result_array[1][part * MLP_DSP + dim_idx] = result2_array[dim_idx];
                }
            } // end part_loop

            hls::vector<int, MLP1_TOKEN_NUM> out_vec1;
            hls::vector<int, MLP1_TOKEN_NUM> out_vec2;
        token_sum:
            for (int token_idx = 0; token_idx < MLP1_TOKEN_NUM; token_idx++)
            {
#pragma HLS UNROLL
                int sum1 = 0;
                int sum2 = 0;
                for (int dim_idx = 0; dim_idx < TOKEN_DIM; dim_idx++)
                {
#pragma HLS UNROLL
                    sum1 += result_array[0][token_idx * TOKEN_DIM + dim_idx];
                    sum2 += result_array[1][token_idx * TOKEN_DIM + dim_idx];
                }
                out_vec1[token_idx] = sum1;
                out_vec2[token_idx] = sum2;
            }

        stream_output:
            out_stream[0].write(out_vec1);
            out_stream[1].write(out_vec2);

        } // end linear_main_loop
    } // end outer for i
}

void mlp1_pass1_v5_resource_model(
    ap_int<72> weight[ceildiv((TOKEN_DIM * (4 * TOKEN_DIM)), MLP_DSP)][ceildiv(MLP_DSP, 9)],
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
        hls::stream<int> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2

    for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

    linear_main_loop:
        for (int j = 0; j < QKV_PROJ_INNER_LOOP_COUNT / 4; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = QKV_PROJ_INNER_LOOP_COUNT / 4 max = QKV_PROJ_INNER_LOOP_COUNT / 4

                        parallel_t input_vec_a_1 = input_stream1[0].read();
            parallel_t input_vec_a_2 = input_stream1[1].read();
            parallel_t input_vec_b_1 = input_stream2[0].read();
            parallel_t input_vec_b_2 = input_stream2[1].read();

        part_loop:
            for (int part = 0; part < 4; part++)
            {
#pragma HLS PIPELINE II = 1 
                ap_int<8> local_input_chunk[2][MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_input_chunk complete dim = 0
                ap_int<8> local_weight_chunk[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_weight_chunk complete dim = 0
                int local_result1_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result1_array complete dim = 1
                int local_result2_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result2_array complete dim = 1

                                for (int k = 0; k < MLP_DSP; ++k)
                {
#pragma HLS UNROLL
                    if (k < PARALLEL_DIM)
                    {

                        local_input_chunk[0][k] = input_vec_a_1[k];
                        local_input_chunk[1][k] = input_vec_a_2[k];
                    }
                    else if (k < 2 * PARALLEL_DIM)
                    {
                        local_input_chunk[0][k] = input_vec_b_1[k - PARALLEL_DIM];
                        local_input_chunk[1][k] = input_vec_b_2[k - PARALLEL_DIM];
                    }
                    else
                    {
                        local_input_chunk[0][k] = part + k;
                        local_input_chunk[1][k] = part - k;
                    }
                }

                                for (int k = 0; k < ceildiv(MLP_DSP, 9); k++)
                {
#pragma HLS UNROLL
                    ap_int<72> storage_temp = weight[j * 4 + part][k];
                    for (int e = 0; e < 9; e++)
                    {
#pragma HLS UNROLL
                        if (k * 9 + e < MLP_DSP)
                        {
                            local_weight_chunk[k * 9 + e] = storage_temp.range(e * 8 + 7, e * 8);
                        }
                    }
                }

                                dual_dot_product_int8_array<MLP_DSP>(
                    local_input_chunk[0], local_input_chunk[1],
                    local_weight_chunk,
                    local_result1_array, local_result2_array);

                                int local_sum1 = reduce_sum<MLP_DSP>(local_result1_array);
                int local_sum2 = reduce_sum<MLP_DSP>(local_result2_array);

                                                                out_stream[0].write(local_sum1);
                out_stream[1].write(local_sum2);
                // *****************************************************

            } // end part_loop

            
        } // end linear_main_loop
    } // end outer for i
}

void mlp1_pass1_v9_resource_model(
    ap_int<72> weight[ceildiv((TOKEN_DIM * (4 * TOKEN_DIM)), MLP_DSP)][ceildiv(MLP_DSP, 9)],
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
        hls::stream<int> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2

    parallel_t input_vec_a_1;
    parallel_t input_vec_a_2;
    parallel_t input_vec_b_1;
    parallel_t input_vec_b_2;
    for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

    linear_main_loop:
        for (int j = 0; j < MLP_INNER_LOOP_COUNT; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = MLP_INNER_LOOP_COUNT max = MLP_INNER_LOOP_COUNT
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = 1
            if (j % MLP1_TOKEN_NUM == 0)
            {
                                input_vec_a_1 = input_stream1[0].read();
                input_vec_a_2 = input_stream1[1].read();
                input_vec_b_1 = input_stream2[0].read();
                input_vec_b_2 = input_stream2[1].read();
            }
        part_loop:
            ap_int<8> local_input_chunk[2][MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_input_chunk complete dim = 0
            ap_int<8> local_weight_chunk[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_weight_chunk complete dim = 0
            int local_result1_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result1_array complete dim = 1
            int local_result2_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result2_array complete dim = 1

                        for (int k = 0; k < MLP_DSP; ++k)
            {
#pragma HLS UNROLL
                if (k < PARALLEL_DIM)
                {

                    local_input_chunk[0][k] = input_vec_a_1[k];
                    local_input_chunk[1][k] = input_vec_a_2[k];
                }
                else if (k < 2 * PARALLEL_DIM)
                {
                    local_input_chunk[0][k] = input_vec_b_1[k - PARALLEL_DIM];
                    local_input_chunk[1][k] = input_vec_b_2[k - PARALLEL_DIM];
                }
                else
                {
                    local_input_chunk[0][k] = k;
                    local_input_chunk[1][k] = k;
                }
            }

                        for (int k = 0; k < ceildiv(MLP_DSP, 9); k++)
            {
#pragma HLS UNROLL
                ap_int<72> storage_temp = weight[j][k];
                for (int e = 0; e < 9; e++)
                {
#pragma HLS UNROLL
                    if (k * 9 + e < MLP_DSP)
                    {
                        local_weight_chunk[k * 9 + e] = storage_temp.range(e * 8 + 7, e * 8);
                    }
                }
            }

                        dual_dot_product_int8_array<MLP_DSP>(
                local_input_chunk[0], local_input_chunk[1],
                local_weight_chunk,
                local_result1_array, local_result2_array);

                        int local_sum1 = reduce_sum<MLP_DSP>(local_result1_array);
            int local_sum2 = reduce_sum<MLP_DSP>(local_result2_array);

            if (j % MLP1_TOKEN_NUM == 0)
            {
                out_stream[0].write(local_sum1);
                out_stream[1].write(local_sum2);
            }

            
        } // end linear_main_loop
    } // end outer for i
}

void mlp2_pass1_v5_resource_model(
    ap_int<72> weight[ceildiv((4 * TOKEN_DIM * TOKEN_DIM), MLP_DSP)][ceildiv(MLP_DSP, 9)],
    hls::stream<parallel_t> input_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream3[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream4[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream5[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream6[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream7[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream8[PARALLEL_TOKEN_NUM],
        hls::stream<int> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2

    for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)

    linear_main_loop:
        for (int j = 0; j < ceildiv(MLP_INNER_LOOP_COUNT, 16); j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(MLP_INNER_LOOP_COUNT, 16) max = ceildiv(MLP_INNER_LOOP_COUNT, 16)

                        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
            {
#pragma HLS UNROLL
                input_stream1[token].read();
                input_stream2[token].read();
                input_stream3[token].read();
                input_stream4[token].read();
                input_stream5[token].read();
                input_stream6[token].read();
                input_stream7[token].read();
                input_stream8[token].read();
            }

        part_loop:
            for (int part = 0; part < 16; part++)
            {
#pragma HLS PIPELINE II = 1
                // *****************************************************

                ap_int<8> local_input_chunk[2][MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_input_chunk complete dim = 0
                ap_int<8> local_weight_chunk[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_weight_chunk complete dim = 0
                int local_result1_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result1_array complete dim = 1
                int local_result2_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result2_array complete dim = 1

                                for (int k = 0; k < MLP_DSP; k++)
                {
#pragma HLS UNROLL
                    local_input_chunk[0][k] = part + k;
                    local_input_chunk[1][k] = part - k;
                }

                                int weight_idx = (j * 16 + part);
                for (int k = 0; k < ceildiv(MLP_DSP, 9); k++)
                {
#pragma HLS UNROLL
                    ap_int<72> storage_temp = weight[weight_idx][k];
                    for (int e = 0; e < 9; e++)
                    {
#pragma HLS UNROLL
                        if (k * 9 + e < MLP_DSP)
                        {
                            local_weight_chunk[k * 9 + e] = storage_temp.range(e * 8 + 7, e * 8);
                        }
                    }
                }

                                dual_dot_product_int8_array<MLP_DSP>(
                    local_input_chunk[0], local_input_chunk[1],
                    local_weight_chunk,
                    local_result1_array, local_result2_array);

                                int local_sum1 = reduce_sum<MLP_DSP>(local_result1_array);
                int local_sum2 = reduce_sum<MLP_DSP>(local_result2_array);

                                out_stream[0].write(local_sum1);
                out_stream[1].write(local_sum2);

            } // end part_loop

        } // end linear_main_loop
    } // end outer for i
}

void mlp2_pass1_v9_resource_model(
    ap_int<72> weight[ceildiv((4 * TOKEN_DIM * TOKEN_DIM), MLP_DSP)][ceildiv(MLP_DSP, 9)],
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
    hls::stream<parallel_t> input_stream3[2],
    hls::stream<parallel_t> input_stream4[2],
    hls::stream<parallel_t> input_stream5[2],
    hls::stream<parallel_t> input_stream6[2],
    hls::stream<parallel_t> input_stream7[2],
    hls::stream<parallel_t> input_stream8[2],
        hls::stream<int> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2
    parallel_t input_vec_a_1;
    parallel_t input_vec_a_2;
    parallel_t input_vec_a_3;
    parallel_t input_vec_a_4;
    parallel_t input_vec_a_5;
    parallel_t input_vec_a_6;
    parallel_t input_vec_a_7;
    parallel_t input_vec_a_8;
    parallel_t input_vec_b_1;
    parallel_t input_vec_b_2;
    parallel_t input_vec_b_3;
    parallel_t input_vec_b_4;
    parallel_t input_vec_b_5;
    parallel_t input_vec_b_6;
    parallel_t input_vec_b_7;
    parallel_t input_vec_b_8;
    for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

    linear_main_loop:
        for (int j = 0; j < MLP_INNER_LOOP_COUNT; j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = MLP_INNER_LOOP_COUNT max = MLP_INNER_LOOP_COUNT
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
            if (j % MLP2_TOKEN_NUM == 0)
            {
                input_vec_a_1 = input_stream1[0].read();
                input_vec_a_2 = input_stream2[0].read();
                input_vec_a_3 = input_stream3[0].read();
                input_vec_a_4 = input_stream4[0].read();
                input_vec_a_5 = input_stream5[0].read();
                input_vec_a_6 = input_stream6[0].read();
                input_vec_a_7 = input_stream7[0].read();
                input_vec_a_8 = input_stream8[0].read();
                input_vec_b_1 = input_stream1[1].read();
                input_vec_b_2 = input_stream2[1].read();
                input_vec_b_3 = input_stream3[1].read();
                input_vec_b_4 = input_stream4[1].read();
                input_vec_b_5 = input_stream5[1].read();
                input_vec_b_6 = input_stream6[1].read();
                input_vec_b_7 = input_stream7[1].read();
                input_vec_b_8 = input_stream8[1].read();
            }

            ap_int<8> local_input_chunk[2][MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_input_chunk complete dim = 0
            ap_int<8> local_weight_chunk[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_weight_chunk complete dim = 0
            int local_result1_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result1_array complete dim = 1
            int local_result2_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = local_result2_array complete dim = 1

            for (int k = 0; k < MLP_DSP; k++)
            {
#pragma HLS UNROLL
                if (k < PARALLEL_DIM)
                {
                    local_input_chunk[0][k] = input_vec_a_1[k];
                    local_input_chunk[1][k] = input_vec_b_1[k];
                }
                else if (k < 2 * PARALLEL_DIM)
                {
                    local_input_chunk[0][k] = input_vec_a_2[k - PARALLEL_DIM];
                    local_input_chunk[1][k] = input_vec_b_2[k - PARALLEL_DIM];
                }
                else if (k < 3 * PARALLEL_DIM)
                {
                    local_input_chunk[0][k] = input_vec_a_3[k - 2 * PARALLEL_DIM];
                    local_input_chunk[1][k] = input_vec_b_3[k - 2 * PARALLEL_DIM];
                }
                else if (k < 4 * PARALLEL_DIM)
                {
                    local_input_chunk[0][k] = input_vec_a_4[k - 3 * PARALLEL_DIM];
                    local_input_chunk[1][k] = input_vec_b_4[k - 3 * PARALLEL_DIM];
                }
                else if (k < 5 * PARALLEL_DIM)
                {
                    local_input_chunk[0][k] = input_vec_a_5[k - 4 * PARALLEL_DIM];
                    local_input_chunk[1][k] = input_vec_b_5[k - 4 * PARALLEL_DIM];
                }
                else if (k < 6 * PARALLEL_DIM)
                {
                    local_input_chunk[0][k] = input_vec_a_6[k - 5 * PARALLEL_DIM];
                    local_input_chunk[1][k] = input_vec_b_6[k - 5 * PARALLEL_DIM];
                }
                else if (k < 7 * PARALLEL_DIM)
                {
                    local_input_chunk[0][k] = input_vec_a_7[k - 6 * PARALLEL_DIM];
                    local_input_chunk[1][k] = input_vec_b_7[k - 6 * PARALLEL_DIM];
                }
                else if (k < 8 * PARALLEL_DIM)
                {
                    local_input_chunk[0][k] = input_vec_a_8[k - 7 * PARALLEL_DIM];
                    local_input_chunk[1][k] = input_vec_b_8[k - 7 * PARALLEL_DIM];
                }
            }

                        int weight_idx = (j);
            for (int k = 0; k < ceildiv(MLP_DSP, 9); k++)
            {
#pragma HLS UNROLL
                ap_int<72> storage_temp = weight[weight_idx][k];
                for (int e = 0; e < 9; e++)
                {
#pragma HLS UNROLL
                    if (k * 9 + e < MLP_DSP)
                    {
                        local_weight_chunk[k * 9 + e] = storage_temp.range(e * 8 + 7, e * 8);
                    }
                }
            }

                        dual_dot_product_int8_array<MLP_DSP>(
                local_input_chunk[0], local_input_chunk[1],
                local_weight_chunk,
                local_result1_array, local_result2_array);

                        int local_sum1 = reduce_sum<MLP_DSP>(local_result1_array);
            int local_sum2 = reduce_sum<MLP_DSP>(local_result2_array);

                        out_stream[0].write(local_sum1);
            out_stream[1].write(local_sum2);

        } // end linear_main_loop
    } // end outer for i
}

void mlp2_pass1_v5(
    ap_int<72> weight[ceildiv((4 * TOKEN_DIM * TOKEN_DIM), MLP_DSP)][ceildiv(MLP_DSP, 9)],
    hls::stream<parallel_t> input_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream2[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream3[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream4[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream5[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream6[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream7[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> input_stream8[PARALLEL_TOKEN_NUM],
    hls::stream<hls::vector<int, MLP2_TOKEN_NUM>> out_stream[2])
{
#pragma HLS ARRAY_PARTITION variable = weight complete dim = 2

        ap_int<8> in_array[2][MLP2_TOKEN_NUM][4 * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 3

        ap_int<8> input_array[2][16][MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 2
#pragma HLS ARRAY_PARTITION variable = input_array complete dim = 3

        int result_array[2][MLP2_TOKEN_NUM * TOKEN_DIM * 4];
#pragma HLS ARRAY_PARTITION variable = result_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array complete dim = 2

        for (int i = 0; i < ceildiv(N_NUM, PARALLEL_TOKEN_NUM); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, PARALLEL_TOKEN_NUM) max = ceildiv(N_NUM, PARALLEL_TOKEN_NUM)

        load_input:
        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
                        parallel_t v1 = input_stream1[token].read();
            parallel_t v2 = input_stream2[token].read();
            parallel_t v3 = input_stream3[token].read();
            parallel_t v4 = input_stream4[token].read();
            parallel_t v5 = input_stream5[token].read();
            parallel_t v6 = input_stream6[token].read();
            parallel_t v7 = input_stream7[token].read();
            parallel_t v8 = input_stream8[token].read();

                                                for (int num = 0; num < MLP2_TOKEN_NUM; num++)
            {
#pragma HLS UNROLL
                                                int base = num * (4 * TOKEN_DIM / MLP2_TOKEN_NUM);
                                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    int idx = base + k;
                    if (idx < 4 * TOKEN_DIM)
                        in_array[token][num][idx] = v1[k];
                }
                                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    int idx = base + PARALLEL_DIM + k;
                    if (idx < 4 * TOKEN_DIM)
                        in_array[token][num][idx] = v2[k];
                }
                                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    int idx = base + 2 * PARALLEL_DIM + k;
                    if (idx < 4 * TOKEN_DIM)
                        in_array[token][num][idx] = v3[k];
                }
                                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    int idx = base + 3 * PARALLEL_DIM + k;
                    if (idx < 4 * TOKEN_DIM)
                        in_array[token][num][idx] = v4[k];
                }
                                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    int idx = base + 4 * PARALLEL_DIM + k;
                    if (idx < 4 * TOKEN_DIM)
                        in_array[token][num][idx] = v5[k];
                }
                                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    int idx = base + 5 * PARALLEL_DIM + k;
                    if (idx < 4 * TOKEN_DIM)
                        in_array[token][num][idx] = v6[k];
                }
                                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    int idx = base + 6 * PARALLEL_DIM + k;
                    if (idx < 4 * TOKEN_DIM)
                        in_array[token][num][idx] = v7[k];
                }
                                for (int k = 0; k < PARALLEL_DIM; k++)
                {
#pragma HLS UNROLL
                    int idx = base + 7 * PARALLEL_DIM + k;
                    if (idx < 4 * TOKEN_DIM)
                        in_array[token][num][idx] = v8[k];
                }
            } // end num
        } // end load_input

        reorganize_data:
        for (int token = 0; token < PARALLEL_TOKEN_NUM; token++)
        {
#pragma HLS UNROLL
            for (int token_idx = 0; token_idx < MLP2_TOKEN_NUM; token_idx++)
            {
#pragma HLS UNROLL
                for (int dim_idx = 0; dim_idx < 4 * TOKEN_DIM; dim_idx++)
                {
#pragma HLS UNROLL
                    int linear_idx = token_idx * (4 * TOKEN_DIM) + dim_idx;
                    int part = linear_idx / MLP_DSP; // part in [0,15]
                    int offset = linear_idx % MLP_DSP;
                    input_array[token][part][offset] = in_array[token][token_idx][dim_idx];
                }
            }
        }

        linear_main_loop:
        for (int j = 0; j < ceildiv(MLP_INNER_LOOP_COUNT, 16); j++)
        {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(MLP_INNER_LOOP_COUNT, 16) max = ceildiv(MLP_INNER_LOOP_COUNT, 16)
#pragma HLS PIPELINE II = 16
        part_loop:
            for (int part = 0; part < 16; part++)
            {
#pragma HLS PIPELINE II = 1
                ap_int<8> weight_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = weight_array complete dim = 1

            load_weight:
                for (int k = 0; k < ceildiv(MLP_DSP, 9); k++)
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
                        if (k * 9 + e >= MLP_DSP)
                            break;
                        weight_array[k * 9 + e] = array_temp[e];
                    }
                }

            compute_linear:
                int result1_array[MLP_DSP];
                int result2_array[MLP_DSP];
#pragma HLS ARRAY_PARTITION variable = result1_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result2_array complete dim = 1

                                dual_dot_product_int8_array<MLP_DSP>(
                    input_array[0][part], input_array[1][part],
                    weight_array,
                    result1_array, result2_array);

                                for (int dim_idx = 0; dim_idx < MLP_DSP; dim_idx++)
                {
#pragma HLS UNROLL
                                        result_array[0][part * MLP_DSP + dim_idx] = result1_array[dim_idx];
                    result_array[1][part * MLP_DSP + dim_idx] = result2_array[dim_idx];
                }
            } // end part_loop

                        hls::vector<int, MLP2_TOKEN_NUM> out_vec1;
            hls::vector<int, MLP2_TOKEN_NUM> out_vec2;
        token_sum:
            for (int token_idx = 0; token_idx < MLP2_TOKEN_NUM; token_idx++)
            {
#pragma HLS UNROLL
                int sum1 = 0;
                int sum2 = 0;
                for (int dim_idx = 0; dim_idx < 4 * TOKEN_DIM; dim_idx++)
                {
#pragma HLS UNROLL
                    sum1 += result_array[0][token_idx * (4 * TOKEN_DIM) + dim_idx];
                    sum2 += result_array[1][token_idx * (4 * TOKEN_DIM) + dim_idx];
                }
                out_vec1[token_idx] = sum1;
                out_vec2[token_idx] = sum2;
            }

        stream_output:
            out_stream[0].write(out_vec1);
            out_stream[1].write(out_vec2);

        } // end linear_main_loop
    } // end outer for i
}


void mlp2_pass2_v5(
    hls::stream<hls::vector<int, MLP1_TOKEN_NUM>> in_stream[2],
    hls::stream<parallel_t> out_stream1[PARALLEL_TOKEN_NUM],
    hls::stream<parallel_t> out_stream2[PARALLEL_TOKEN_NUM],
    ap_fixed<16, 4> overall_scale)
{
            const int VEC_PER_LINE = ceildiv(TOKEN_DIM, MLP1_TOKEN_NUM);

            int8_t line_buf0[TOKEN_DIM];
    int8_t line_buf1[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = line_buf0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = line_buf1 complete dim = 1

        for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                    stitch_and_quant_loop:
        for (int v = 0; v < VEC_PER_LINE; v++)
        {
#pragma HLS PIPELINE II = 1
                        hls::vector<int, MLP1_TOKEN_NUM> vec0 = in_stream[0].read();
            hls::vector<int, MLP1_TOKEN_NUM> vec1 = in_stream[1].read();

                quantize_elements_in_vec:
            for (int k = 0; k < MLP1_TOKEN_NUM; k++)
            {
#pragma HLS UNROLL
                int pos = v * MLP1_TOKEN_NUM + k;
                if (pos < TOKEN_DIM)
                {
                    int requant_tmp0, requant_tmp1;

                    #pragma HLS BIND_OP variable = requant_tmp0 op = mul impl = dsp latency = 4
                    requant_tmp0 = vec0[k] * overall_scale;
                    line_buf0[pos] = clip_to_int8(requant_tmp0);

                    #pragma HLS BIND_OP variable = requant_tmp1 op = mul impl = dsp latency = 4
                    requant_tmp1 = vec1[k] * overall_scale;
                    line_buf1[pos] = clip_to_int8(requant_tmp1);
                }
            }
        } 
                    output_packing_loop:
        for (int p_tok = 0; p_tok < 2; ++p_tok)
        {
#pragma HLS UNROLL
            parallel_t out_vec0;
            parallel_t out_vec1;

        pack_elements:
            for (int e = 0; e < PARALLEL_DIM; e++)
            {
#pragma HLS UNROLL
                int offset = p_tok * PARALLEL_DIM;
                out_vec0[e] = line_buf0[offset + e];
                out_vec1[e] = line_buf1[offset + e];
            }
                        out_stream1[p_tok].write(out_vec0);
            out_stream2[p_tok].write(out_vec1);
        }
    } // end for i
}
void mlp2_pass2_v9(
    hls::stream<hls::vector<int, MLP1_TOKEN_NUM>> in_stream[2],
    hls::stream<parallel_t> out_stream1[2],
    hls::stream<parallel_t> out_stream2[2],
    ap_fixed<16, 4> overall_scale)
{
            const int VEC_PER_LINE = ceildiv(TOKEN_DIM, MLP1_TOKEN_NUM);

            int8_t line_buf0[TOKEN_DIM];
    int8_t line_buf1[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = line_buf0 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = line_buf1 complete dim = 1

        for (int i = 0; i < ceildiv(N_NUM, 2); i++)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                    stitch_and_quant_loop:
        for (int v = 0; v < Q_KT_N_INNER_LOOP_COUNT; v++)
        {
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = 1
                        hls::vector<int, MLP1_TOKEN_NUM> vec0 = in_stream[0].read();
            hls::vector<int, MLP1_TOKEN_NUM> vec1 = in_stream[1].read();

                quantize_elements_in_vec:
            for (int k = 0; k < MLP1_TOKEN_NUM; k++)
            {
#pragma HLS UNROLL
                int pos = v * MLP1_TOKEN_NUM + k;
                if (pos < TOKEN_DIM)
                {
                    int requant_tmp0, requant_tmp1;

                    #pragma HLS BIND_OP variable = requant_tmp0 op = mul impl = dsp latency = 4
                    requant_tmp0 = vec0[k] * overall_scale;
                    line_buf0[pos] = clip_to_int8(requant_tmp0);

                    #pragma HLS BIND_OP variable = requant_tmp1 op = mul impl = dsp latency = 4
                    requant_tmp1 = vec1[k] * overall_scale;
                    line_buf1[pos] = clip_to_int8(requant_tmp1);
                }
            }
        } 
                    output_packing_loop:
        for (int p_tok = 0; p_tok < 2; ++p_tok)
        {
#pragma HLS UNROLL
            parallel_t out_vec0;
            parallel_t out_vec1;

        pack_elements:
            for (int e = 0; e < PARALLEL_DIM; e++)
            {
#pragma HLS UNROLL
                int offset = p_tok * PARALLEL_DIM;
                out_vec0[e] = line_buf0[offset + e];
                out_vec1[e] = line_buf1[offset + e];
            }
                        out_stream1[p_tok].write(out_vec0);
            out_stream2[p_tok].write(out_vec1);
        }
    } // end for i
}

void relative_position_embedding_pass1(
        hls::stream<parallel_t> &q_stream_n1,
    hls::stream<parallel_t> &q_stream_n2,
    const int keep_indices_onchip[N_NUM],
        const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_relative_uram[H][H],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_relative_uram[W][W],
        hls::stream<hls::vector<int, NUM_HEADS>> &x_relative,
    hls::stream<hls::vector<int, NUM_HEADS>> &y_relative)
{
            
            
#pragma HLS ARRAY_PARTITION variable = keep_indices_onchip complete dim = 1

    // ---------------- Process each retained Q (N_NUM) ----------------
    TOKEN_LOOP:
    for (int t = 0; t < N_NUM; ++t)
    {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = N_NUM
        parallel_t q_half1 = q_stream_n1.read();
        parallel_t q_half2 = q_stream_n2.read();

        ap_int<8> q_heads[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_heads complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_heads complete dim = 2

    FILL_Q_HALF1:
        for (int p = 0; p < PARALLEL_DIM; ++p)
        {
#pragma HLS UNROLL
            int gidx = p;
            int head_idx = gidx / HEAD_DIM;
            int dim_idx = gidx % HEAD_DIM;
            q_heads[head_idx][dim_idx] = q_half1[p];
        }
    FILL_Q_HALF2:
        for (int p = 0; p < PARALLEL_DIM; ++p)
        {
#pragma HLS UNROLL
            int gidx = p + PARALLEL_DIM;
            int head_idx = gidx / HEAD_DIM;
            int dim_idx = gidx % HEAD_DIM;
            q_heads[head_idx][dim_idx] = q_half2[p];
        }

        const int q_global_idx = keep_indices_onchip[t];
        const int h_q = q_global_idx / W;
        const int w_q = q_global_idx % W;

    LOOP_K_HW:
        for (int k = 0; k < H; ++k)
        {
#pragma HLS PIPELINE II = NUM_HEADS
#pragma HLS LOOP_TRIPCOUNT min = H max = H
            hls::vector<int8_t, HEAD_DIM> y_rel_vec;
            hls::vector<int8_t, HEAD_DIM> x_rel_vec;
                        storage2vector<72, ceildiv(HEAD_DIM, 9), HEAD_DIM>(y_relative_uram[h_q][k], y_rel_vec);
            storage2vector<72, ceildiv(HEAD_DIM, 9), HEAD_DIM>(x_relative_uram[w_q][k], x_rel_vec);

            ap_int<8> y_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = y_rel_unpacked complete
            ap_int<8> x_rel_unpacked[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = x_rel_unpacked complete

        UNPACK_REL:
            for (int d = 0; d < HEAD_DIM; ++d)
            {
#pragma HLS UNROLL
                y_rel_unpacked[d] = y_rel_vec[d];
                x_rel_unpacked[d] = x_rel_vec[d];
            }

            hls::vector<int, NUM_HEADS> y_out_vec;
            hls::vector<int, NUM_HEADS> x_out_vec;
#pragma HLS ARRAY_PARTITION variable = y_out_vec complete
#pragma HLS ARRAY_PARTITION variable = x_out_vec complete

        LOOP_HEADS:
            for (int hh = 0; hh < NUM_HEADS; ++hh)
            {
#pragma HLS PIPELINE II = 1
                int y_bias = 0;
                int x_bias = 0;
                dual_dot_product_int8<HEAD_DIM>(
                    y_rel_unpacked,
                    x_rel_unpacked,
                    q_heads[hh],
                    y_bias,
                    x_bias);
                y_out_vec[hh] = y_bias;
                x_out_vec[hh] = x_bias;
            }

            x_relative.write(x_out_vec);
            y_relative.write(y_out_vec);
        }
    }
}

void relative_position_embedding_pass1_v9(
        hls::stream<parallel_t> &q_stream_n1,
    hls::stream<parallel_t> &q_stream_n2,
    const int keep_indices_onchip[N_NUM],
        const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_relative_uram[H][H],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_relative_uram[W][W],
        hls::stream<hls::vector<int, NUM_HEADS>> &x_relative,
    hls::stream<hls::vector<int, NUM_HEADS>> &y_relative)
{
            
            
#pragma HLS ARRAY_PARTITION variable = keep_indices_onchip complete dim = 1

    // ---------------- Process each retained Q (N_NUM) ----------------
    TOKEN_LOOP:
    for (int t = 0; t < N_NUM; ++t)
    {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = N_NUM
        parallel_t q_half1 = q_stream_n1.read();
        parallel_t q_half2 = q_stream_n2.read();

        ap_int<8> q_heads[NUM_HEADS][HEAD_DIM * 2];
#pragma HLS ARRAY_PARTITION variable = q_heads complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_heads complete dim = 2

    FILL_Q_HALF1:
        for (int p = 0; p < PARALLEL_DIM; ++p)
        {
#pragma HLS UNROLL
            int gidx = p;
            int head_idx = gidx / HEAD_DIM;
            int dim_idx = gidx % HEAD_DIM;
            q_heads[head_idx][dim_idx] = q_half1[p];
        }
    FILL_Q_HALF2:
        for (int p = 0; p < PARALLEL_DIM; ++p)
        {
#pragma HLS UNROLL
            int gidx = p + PARALLEL_DIM;
            int head_idx = gidx / HEAD_DIM;
            int dim_idx = gidx % HEAD_DIM;
            q_heads[head_idx][dim_idx] = q_half2[p];
        }

        const int q_global_idx = keep_indices_onchip[t];
        const int h_q = q_global_idx / W;
        const int w_q = q_global_idx % W;

    LOOP_K_HW:
        for (int k = 0; k < H / 2; ++k)
        {
#pragma HLS PIPELINE II = NUM_HEADS
#pragma HLS LOOP_TRIPCOUNT min = H / 2 max = H / 2
            hls::vector<int8_t, HEAD_DIM> y_rel_vec;
            hls::vector<int8_t, HEAD_DIM> x_rel_vec;
                        storage2vector<72, ceildiv(HEAD_DIM, 9), HEAD_DIM>(y_relative_uram[h_q][k], y_rel_vec);
            storage2vector<72, ceildiv(HEAD_DIM, 9), HEAD_DIM>(x_relative_uram[w_q][k], x_rel_vec);

            ap_int<8> y_rel_unpacked[HEAD_DIM * 2];
#pragma HLS ARRAY_PARTITION variable = y_rel_unpacked complete
            ap_int<8> x_rel_unpacked[HEAD_DIM * 2];
#pragma HLS ARRAY_PARTITION variable = x_rel_unpacked complete

        UNPACK_REL:
            for (int d = 0; d < HEAD_DIM; ++d)
            {
#pragma HLS UNROLL
                y_rel_unpacked[d] = y_rel_vec[d];
                y_rel_unpacked[d + HEAD_DIM] = y_rel_vec[d];
                x_rel_unpacked[d] = x_rel_vec[d];
                x_rel_unpacked[d + HEAD_DIM] = x_rel_vec[d];
            }

            hls::vector<int, NUM_HEADS> y_out_vec;
            hls::vector<int, NUM_HEADS> x_out_vec;
#pragma HLS ARRAY_PARTITION variable = y_out_vec complete
#pragma HLS ARRAY_PARTITION variable = x_out_vec complete

        LOOP_HEADS:
            for (int hh = 0; hh < NUM_HEADS; ++hh)
            {
#pragma HLS PIPELINE II = 1
                int y_bias = 0;
                int x_bias = 0;
                dual_dot_product_int8<HEAD_DIM * 2>(
                    y_rel_unpacked,
                    x_rel_unpacked,
                    q_heads[hh],
                    y_bias,
                    x_bias);
                y_out_vec[hh] = y_bias;
                x_out_vec[hh] = x_bias;
            }

            x_relative.write(x_out_vec);
            y_relative.write(y_out_vec);
        }
    }
}

void Q_Kt_nxn_pass1_v5(
        hls::stream<parallel_t> q_stream1[2],
    hls::stream<parallel_t> q_stream2[2],
    hls::stream<parallel_t> k_stream1[2],
    hls::stream<parallel_t> k_stream2[2],
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_N>> out_stream[2])
{
    
        static hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> k_matrix_cache[N_NUM][2];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 3
    // =================================================================================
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
            hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> temp_storage1;
            hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> temp_storage2;
            vector2storage<72, ceildiv(PARALLEL_DIM, 9), PARALLEL_DIM>(temp_vec1, temp_storage1);
            vector2storage<72, ceildiv(PARALLEL_DIM, 9), PARALLEL_DIM>(temp_vec2, temp_storage2);
            k_matrix_cache[i + token][0] = temp_storage1;
            k_matrix_cache[i + token][1] = temp_storage2;
        }
    }

    // =================================================================================
        // =================================================================================
query_loop:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

        ap_int<8> q_array[2][ATTN_K_NUM_N * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 2
        ap_int<8> k_array[ATTN_K_NUM_N * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 1
        int result_array1[ATTN_K_NUM_N * TOKEN_DIM];
        int result_array2[ATTN_K_NUM_N * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = result_array1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array2 complete dim = 1
    load_q:
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            for (int k_token = 0; k_token < ATTN_K_NUM_N; k_token++)
            {
#pragma HLS UNROLL
                parallel_t q_vec1 = q_stream1[token].read();
                parallel_t q_vec2 = q_stream2[token].read();

                for (int p = 0; p < PARALLEL_DIM; p++)
                {
#pragma HLS UNROLL
                    q_array[token][k_token * TOKEN_DIM + p] = q_vec1[p];
                    q_array[token][k_token * TOKEN_DIM + p + PARALLEL_DIM] = q_vec2[p];
                }
            }
        }

    key_loop:
        for (int j = 0; j < N_NUM / ATTN_K_NUM_N; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM / ATTN_K_NUM_N max = N_NUM / ATTN_K_NUM_N
#pragma HLS PIPELINE II = 1

        load_k:
            for (int token = 0; token < ATTN_K_NUM_N; token++)
            {
#pragma HLS UNROLL
                hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> k_chunk_uram1 = k_matrix_cache[j * ATTN_K_NUM_N + token][0];
                hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> k_chunk_uram2 = k_matrix_cache[j * ATTN_K_NUM_N + token][1];
                parallel_t k_chunk1;
                parallel_t k_chunk2;
                storage2vector<72, ceildiv(PARALLEL_DIM, 9), PARALLEL_DIM>(k_chunk_uram1, k_chunk1);
                storage2vector<72, ceildiv(PARALLEL_DIM, 9), PARALLEL_DIM>(k_chunk_uram2, k_chunk2);
                for (int t = 0; t < PARALLEL_DIM; t++)
                {
#pragma HLS UNROLL
                    k_array[token * TOKEN_DIM + t] = k_chunk1[t];
                    k_array[token * TOKEN_DIM + t + PARALLEL_DIM] = k_chunk2[t];
                }
            }

        compute_linear:
            dual_dot_product_int8_array_II<ATTN_K_NUM_N * TOKEN_DIM, ATTN_II_N>(
                q_array[0], q_array[1],
                k_array,
                result_array1, result_array2);

            hls::vector<int, NUM_HEADS * ATTN_K_NUM_N> token_sum_total[2];
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 1
        token_sum:
            for (int k_token = 0; k_token < ATTN_K_NUM_N; k_token++)
            {
#pragma HLS UNROLL
                for (int head = 0; head < NUM_HEADS; head++)
                {
#pragma HLS UNROLL
                    int sum1 = 0;
                    int sum2 = 0;
                    for (int dim = 0; dim < HEAD_DIM; dim++)
                    {
#pragma HLS UNROLL
                        int idx = k_token * TOKEN_DIM + head * HEAD_DIM + dim;
                        sum1 += result_array1[idx];
                        sum2 += result_array2[idx];
                    }
                    token_sum_total[0][k_token * NUM_HEADS + head] = sum1;
                    token_sum_total[1][k_token * NUM_HEADS + head] = sum2;
                }
            }
        stream_output:
            for (int t = 0; t < 2; t++)
            {
#pragma HLS UNROLL
                out_stream[t].write(token_sum_total[t]);
            }
        }
    }
}

void Q_Kt_nxn_pass1_v9(
        hls::stream<parallel_t> q_stream1[2],
    hls::stream<parallel_t> q_stream2[2],
    hls::stream<parallel_t> k_stream1[2],
    hls::stream<parallel_t> k_stream2[2],
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_N>> out_stream[2])
{

    static ap_int<72> k_matrix_cache[Q_KT_N_INNER_LOOP_COUNT][ceildiv(Q_KT_N_DSP, 9)];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = bram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
    // =================================================================================
        // =================================================================================
load_k_matrix_cache:
    for (int i = 0; i < ceildiv(Q_KT_N_INNER_LOOP_COUNT, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(Q_KT_N_INNER_LOOP_COUNT, 2) max = ceildiv(Q_KT_N_INNER_LOOP_COUNT, 2)
#pragma HLS PIPELINE II = 1
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            parallel_t temp_vec1 = k_stream1[token].read();
            parallel_t temp_vec2 = k_stream2[token].read();
            ap_int<72> temp_storage1[ceildiv(Q_KT_N_DSP, 9)];
            ap_int<72> temp_storage2[ceildiv(Q_KT_N_DSP, 9)];
#pragma HLS ARRAY_PARTITION variable = temp_storage1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = temp_storage2 complete dim = 1

            vector2storage<72, ceildiv(Q_KT_N_DSP, 9), PARALLEL_DIM>(temp_vec1, temp_storage1);
            vector2storage<72, ceildiv(Q_KT_N_DSP, 9), PARALLEL_DIM>(temp_vec2, temp_storage2);
            for (int k = 0; k < ceildiv(Q_KT_N_DSP, 9); k++)
            {
#pragma HLS UNROLL
                if (k < PARALLEL_DIM)
                {
                    k_matrix_cache[i][k] = temp_storage1[k];
                }
                else if (k < 2 * PARALLEL_DIM)
                {
                    k_matrix_cache[i][k] = temp_storage2[k - PARALLEL_DIM];
                }
                else
                {
                    k_matrix_cache[i][k] = 0;
                }
            }
        }
    }

    ap_int<8> q_array[2][Q_KT_N_DSP];
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 2
    ap_int<8> k_array[Q_KT_N_DSP];
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 2
    int result_array1[Q_KT_N_DSP];
    int result_array2[Q_KT_N_DSP];
#pragma HLS ARRAY_PARTITION variable = result_array1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array2 complete dim = 1
    parallel_t q_vec1;
    parallel_t q_vec2;
    ap_int<8> q_vec_all[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_vec_all complete dim = 1

query_loop:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

    key_loop:
        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_N_INNER_LOOP_COUNT max = Q_KT_N_INNER_LOOP_COUNT
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = 1

            if (j == 0)
            {
            load_q:

                for (int token = 0; token < 2; token++)
                {
#pragma HLS UNROLL
                    q_vec1 = q_stream1[token].read();
                    q_vec2 = q_stream2[token].read();
                fill_q_vec_all:
                    for (int p = 0; p < PARALLEL_DIM; p++)
                    {
#pragma HLS UNROLL
                        q_vec_all[p] = q_vec1[p];
                        q_vec_all[p + PARALLEL_DIM] = q_vec2[p];
                    }
                    for (int k = 0; k < Q_KT_N_DSP; k++)
                    {
#pragma HLS UNROLL
                        int p = Q_KT_N_DSP % TOKEN_DIM;
                        q_array[token][k] = q_vec_all[p];
                    }
                }
            }

        load_k:
            ap_int<72> k_chunk_uram[ceildiv(Q_KT_N_DSP, 9)];
#pragma HLS ARRAY_PARTITION variable = k_chunk_uram complete dim = 1
            for (int k = 0; k < ceildiv(Q_KT_N_DSP, 9); k++)
            {
#pragma HLS UNROLL
                k_chunk_uram[k] = k_matrix_cache[j][k];
            }

            storage2vector<72, ceildiv(Q_KT_N_DSP, 9), Q_KT_N_DSP>(k_chunk_uram, k_array);

        compute_linear:
            dual_dot_product_int8_array_II<Q_KT_N_DSP, 1>(
                q_array[0], q_array[1],
                k_array,
                result_array1, result_array2);

            hls::vector<int, NUM_HEADS * ATTN_K_NUM_N> token_sum_total[2];
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 1
        token_sum:
            for (int k_token = 0; k_token < ATTN_K_NUM_N; k_token++)
            {
#pragma HLS UNROLL
                for (int head = 0; head < NUM_HEADS; head++)
                {
#pragma HLS UNROLL
                    int sum1 = 0;
                    int sum2 = 0;
                    for (int dim = 0; dim < HEAD_DIM; dim++)
                    {
#pragma HLS UNROLL
                        int idx = k_token * TOKEN_DIM + head * HEAD_DIM + dim;
                        if (idx < Q_KT_N_DSP)
                        {
                            sum1 += result_array1[idx];
                            sum2 += result_array2[idx];
                        }
                    }
                    token_sum_total[0][k_token * NUM_HEADS + head] = sum1;
                    token_sum_total[1][k_token * NUM_HEADS + head] = sum2;
                }
            }
        stream_output:
            for (int t = 0; t < 2; t++)
            {
#pragma HLS UNROLL
                out_stream[t].write(token_sum_total[t]);
            }
        }
    }
}
void Q_Kt_nxr_pass1_v9(
        hls::stream<parallel_t> q_stream1[2],
    hls::stream<parallel_t> q_stream2[2],
    hls::stream<parallel_t> k_stream1[2],
    hls::stream<parallel_t> k_stream2[2],
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_R>> out_stream[2])
{

    static ap_int<72> k_matrix_cache[Q_KT_R_INNER_LOOP_COUNT][2][ceildiv(Q_KT_R_DSP, 9)];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = bram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 3
    // =================================================================================
        // =================================================================================
load_k_matrix_cache:
    for (int i = 0; i < ceildiv(Q_KT_R_INNER_LOOP_COUNT, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(Q_KT_R_INNER_LOOP_COUNT, 2) max = ceildiv(Q_KT_R_INNER_LOOP_COUNT, 2)
#pragma HLS PIPELINE II = 1
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            parallel_t temp_vec1 = k_stream1[token].read();
            parallel_t temp_vec2 = k_stream2[token].read();
            int8_t temp_vec1_array[Q_KT_R_DSP];
            int8_t temp_vec2_array[Q_KT_R_DSP];
#pragma HLS ARRAY_PARTITION variable = temp_vec1_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = temp_vec2_array complete dim = 1
        fill_temp_vec1_array:
            for (int p = 0; p < Q_KT_R_DSP; p++)
            {
#pragma HLS UNROLL
                int vec_idx = p % PARALLEL_DIM;
                temp_vec1_array[p] = temp_vec1[vec_idx];
            }
            ap_int<72> temp_storage1[ceildiv(Q_KT_R_DSP, 9)];
            ap_int<72> temp_storage2[ceildiv(Q_KT_R_DSP, 9)];
#pragma HLS ARRAY_PARTITION variable = temp_storage1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = temp_storage2 complete dim = 1

            vector2storage<72, ceildiv(Q_KT_R_DSP, 9), Q_KT_R_DSP>(temp_vec1_array, temp_storage1);
            vector2storage<72, ceildiv(Q_KT_R_DSP, 9), Q_KT_R_DSP>(temp_vec2_array, temp_storage2);
            for (int k = 0; k < ceildiv(Q_KT_R_DSP, 9); k++)
            {
#pragma HLS UNROLL
                if (k < PARALLEL_DIM)
                {
                    k_matrix_cache[i][token][k] = temp_storage1[k];
                }
                else if (k < 2 * PARALLEL_DIM)
                {
                    k_matrix_cache[i][token][k] = temp_storage2[k - PARALLEL_DIM];
                }
                else
                {
                    k_matrix_cache[i][token][k] = temp_storage1[k];
                }
            }
        }
    }
#if ATTN_K_NUM_R_FOR_PREPROC > 0
    ap_int<4> q_array[2][Q_KT_R_DSP];
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 2
    ap_int<4> k_array[2][Q_KT_R_DSP];
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 2
    ap_int<8> k_array_int8[2][Q_KT_R_DSP];
#pragma HLS ARRAY_PARTITION variable = k_array_int8 complete dim = 2

    int result_array1[Q_KT_R_DSP];
    int result_array2[Q_KT_R_DSP];
    int result_array3[Q_KT_R_DSP];
    int result_array4[Q_KT_R_DSP];
#pragma HLS ARRAY_PARTITION variable = result_array1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array2 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array3 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array4 complete dim = 1
    parallel_t q_vec1[2];
    parallel_t q_vec2[2];
#pragma HLS ARRAY_PARTITION variable = q_vec1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_vec2 complete dim = 1
    ap_int<8> q_vec_all[2][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_vec_all complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_vec_all complete dim = 2

query_loop:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

    key_loop:
        for (int j = 0; j < Q_KT_R_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_R_INNER_LOOP_COUNT max = Q_KT_R_INNER_LOOP_COUNT
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = 1

            if (j == 0)
            {
            load_q:

                for (int token = 0; token < 2; token++)
                {
#pragma HLS UNROLL
                    q_vec1[token] = q_stream1[token].read();
                    q_vec2[token] = q_stream2[token].read();
                fill_q_vec_all:
                    for (int p = 0; p < PARALLEL_DIM; p++)
                    {
#pragma HLS UNROLL
                        q_vec_all[token][p] = q_vec1[token][p];
                        q_vec_all[token][p + PARALLEL_DIM] = q_vec2[token][p];
                    }
                    for (int k = 0; k < Q_KT_R_DSP; k++)
                    {
#pragma HLS UNROLL
                        int p = k % TOKEN_DIM;
                        q_array[token][k] = q_vec_all[token][p].range(3, 0);
                    }
                }
            }

        load_k:
            ap_int<72> k_chunk_uram[2][ceildiv(Q_KT_R_DSP, 9)];
#pragma HLS ARRAY_PARTITION variable = k_chunk_uram complete dim = 1
            for (int token = 0; token < 2; token++)
            {
#pragma HLS UNROLL
                for (int k = 0; k < ceildiv(Q_KT_R_DSP, 9); k++)
                {
#pragma HLS UNROLL
                    k_chunk_uram[token][k] = k_matrix_cache[j][token][k];
                }
            }

            storage2vector<72, ceildiv(Q_KT_R_DSP, 9), Q_KT_R_DSP>(k_chunk_uram[0], k_array_int8[0]);
            storage2vector<72, ceildiv(Q_KT_R_DSP, 9), Q_KT_R_DSP>(k_chunk_uram[1], k_array_int8[1]);
            for (int dsp = 0; dsp < Q_KT_R_DSP; dsp++)
            {
#pragma HLS UNROLL
                k_array[0][dsp] = k_array_int8[0][dsp].range(3, 0);
                k_array[1][dsp] = k_array_int8[1][dsp].range(3, 0);
            }
        compute_linear:
            quad_dot_product_int4_array<Q_KT_R_DSP>(
                q_array[0], q_array[1],
                k_array[0], k_array[1],
                result_array1, result_array2,
                result_array3, result_array4);

            hls::vector<int, NUM_HEADS * ATTN_K_NUM_R> token_sum_total[2];
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 1
        token_sum:
            for (int k_token = 0; k_token < ATTN_K_NUM_R; k_token++)
            {
#pragma HLS UNROLL
                for (int head = 0; head < NUM_HEADS; head++)
                {
#pragma HLS UNROLL
                    int sum1 = 0;
                    int sum2 = 0;
                    int sum3 = 0;
                    int sum4 = 0;
                    for (int dim = 0; dim < HEAD_DIM; dim++)
                    {
#pragma HLS UNROLL
                        int idx = k_token * TOKEN_DIM + head * HEAD_DIM + dim;
                        if (idx < Q_KT_R_DSP)
                        {
                            sum1 += result_array1[idx];
                            sum2 += result_array2[idx];
                            sum3 += result_array3[idx];
                            sum4 += result_array4[idx];
                        }
                    }
                    token_sum_total[0][k_token * NUM_HEADS + head] = sum1 + sum3;
                    token_sum_total[1][k_token * NUM_HEADS + head] = sum2 + sum4;
                }
            }
        stream_output:
            for (int t = 0; t < 2; t++)
            {
#pragma HLS UNROLL
                out_stream[t].write(token_sum_total[t]);
            }
        }
    }
#endif
}
void Q_Kt_nxr_pass1_v10(
        hls::stream<parallel_t> q_stream1[2],
    hls::stream<parallel_t> q_stream2[2],
    hls::stream<parallel_t> k_stream1[2],
    hls::stream<parallel_t> k_stream2[2],
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_R>> out_stream[2])
{

        static ap_int<72> k_matrix_cache[Q_KT_R_INNER_LOOP_COUNT][2][ceildiv(Q_KT_R_DSP, 9)];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = bram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 3

    // =================================================================================
        // =================================================================================
load_k_matrix_cache:
    for (int i = 0; i < ceildiv(Q_KT_R_INNER_LOOP_COUNT, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(Q_KT_R_INNER_LOOP_COUNT, 2) max = ceildiv(Q_KT_R_INNER_LOOP_COUNT, 2)
#pragma HLS PIPELINE II = 1
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            parallel_t temp_vec1 = k_stream1[token].read();
            parallel_t temp_vec2 = k_stream2[token].read();

                                    for (int k = 0; k < ceildiv(Q_KT_R_DSP, 9); k++)
            {
#pragma HLS UNROLL
                                ap_int<72> val = 0;
                                if (k < PARALLEL_DIM)
                {
                    val = (ap_int<72>)temp_vec1[k];
                }
                else
                {
                    val = (ap_int<72>)temp_vec2[k % PARALLEL_DIM];
                }
                k_matrix_cache[i][token][k] = val;
            }
        }
    }

#if ATTN_K_NUM_R_FOR_PREPROC > 0
    ap_int<4> q_array[2][Q_KT_R_DSP];
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 2
    ap_int<4> k_array[2][Q_KT_R_DSP];
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 2

        ap_int<72> k_chunk_uram[2][ceildiv(Q_KT_R_DSP, 9)];
#pragma HLS ARRAY_PARTITION variable = k_chunk_uram complete dim = 1

    int result_array1[Q_KT_R_DSP];
    int result_array2[Q_KT_R_DSP];
    int result_array3[Q_KT_R_DSP];
    int result_array4[Q_KT_R_DSP];
#pragma HLS ARRAY_PARTITION variable = result_array1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array2 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array3 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array4 complete dim = 1

    parallel_t q_vec1[2];
    parallel_t q_vec2[2];
#pragma HLS ARRAY_PARTITION variable = q_vec1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_vec2 complete dim = 1

query_loop:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

    key_loop:
        for (int j = 0; j < Q_KT_R_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_R_INNER_LOOP_COUNT max = Q_KT_R_INNER_LOOP_COUNT
#pragma HLS LOOP_FLATTEN
#pragma HLS PIPELINE II = 1

            if (j == 0)
            {
            load_q:
                for (int token = 0; token < 2; token++)
                {
#pragma HLS UNROLL
                    q_vec1[token] = q_stream1[token].read();
                    q_vec2[token] = q_stream2[token].read();

                                        for (int k = 0; k < Q_KT_R_DSP; k++)
                    {
#pragma HLS UNROLL
                                                                        int p = k % PARALLEL_DIM;
                        q_array[token][k] = (q_vec1[token][p] ^ q_vec2[token][p]);
                    }
                }
            }

        load_k:
            for (int token = 0; token < 2; token++)
            {
#pragma HLS UNROLL
                for (int k = 0; k < ceildiv(Q_KT_R_DSP, 9); k++)
                {
#pragma HLS UNROLL
                    k_chunk_uram[token][k] = k_matrix_cache[j][token][k];
                }
            }

                                                for (int dsp = 0; dsp < Q_KT_R_DSP; dsp++)
            {
#pragma HLS UNROLL
                int chunk_idx = dsp % ceildiv(Q_KT_R_DSP, 9);
                                k_array[0][dsp] = (ap_int<4>)k_chunk_uram[0][chunk_idx];
                k_array[1][dsp] = (ap_int<4>)k_chunk_uram[1][chunk_idx];
            }

        compute_linear:
                        quad_dot_product_int4_array<Q_KT_R_DSP>(
                q_array[0], q_array[1],
                k_array[0], k_array[1],
                result_array1, result_array2,
                result_array3, result_array4);

            hls::vector<int, NUM_HEADS * ATTN_K_NUM_R> token_sum_total[2];
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 1

        token_sum:
            for (int k_token = 0; k_token < ATTN_K_NUM_R; k_token++)
            {
#pragma HLS UNROLL
                for (int head = 0; head < NUM_HEADS; head++)
                {
#pragma HLS UNROLL
                    int sum1 = 0;
                    int sum2 = 0;
                    int sum3 = 0;
                    int sum4 = 0;
                    for (int dim = 0; dim < HEAD_DIM; dim++)
                    {
#pragma HLS UNROLL
                        int idx = k_token * TOKEN_DIM + head * HEAD_DIM + dim;
                        if (idx < Q_KT_R_DSP)
                        {
                                                                                                                                            sum1 ^= result_array1[idx];
                            sum2 ^= result_array2[idx];
                            sum3 ^= result_array3[idx];
                            sum4 ^= result_array4[idx];
                        }
                    }
                                        token_sum_total[0][k_token * NUM_HEADS + head] = sum1 ^ sum3;
                    token_sum_total[1][k_token * NUM_HEADS + head] = sum2 ^ sum4;
                }
            }
        stream_output:
            for (int t = 0; t < 2; t++)
            {
#pragma HLS UNROLL
                out_stream[t].write(token_sum_total[t]);
            }
        }
    }
#endif
}
void Q_Kt_nxn_pass2_v9(
    float q_scale, float k_scale, float out_scale, float attn_scale,
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_N>> in_stream[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_N>> out_stream[2])
{
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 10> overall_scale_fixed = overall_scale;
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)
    key_loop:
        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_N_INNER_LOOP_COUNT max = Q_KT_N_INNER_LOOP_COUNT
#pragma HLS PIPELINE II = 1
            for (int token = 0; token < 2; token++)
            {
#pragma HLS UNROLL
                hls::vector<int, NUM_HEADS * ATTN_K_NUM_N> qkt_vec_in = in_stream[token].read();
                hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_N> qkt_vec_out;
                for (int k = 0; k < ATTN_K_NUM_N; k++)
                {
#pragma HLS UNROLL

                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        int dot_prod_corrected = qkt_vec_in[NUM_HEADS * k + h];
                        qkt_vec_out[NUM_HEADS * k + h] = dot_prod_corrected * overall_scale_fixed;
                    }
                }
                out_stream[token].write(qkt_vec_out);
            }
        }
    }
}

void Q_Kt_nxn_pass2_v5(
    float q_scale, float k_scale, float out_scale, float attn_scale,
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_N>> in_stream[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_N>> out_stream[2])
{
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 10> overall_scale_fixed = overall_scale;
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)
    key_loop:
        for (int j = 0; j < N_NUM / ATTN_K_NUM_N; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM / ATTN_K_NUM_N max = N_NUM / ATTN_K_NUM_N
#pragma HLS PIPELINE II = 1
            for (int token = 0; token < 2; token++)
            {
#pragma HLS UNROLL
                hls::vector<int, NUM_HEADS * ATTN_K_NUM_N> qkt_vec_in = in_stream[token].read();
                hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_N> qkt_vec_out;
                for (int k = 0; k < ATTN_K_NUM_N; k++)
                {
#pragma HLS UNROLL

                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        int dot_prod_corrected = qkt_vec_in[NUM_HEADS * k + h];
                        qkt_vec_out[NUM_HEADS * k + h] = dot_prod_corrected * overall_scale_fixed;
                    }
                }
                out_stream[token].write(qkt_vec_out);
            }
        }
    }
}

void Q_Kt_nxr_pass1_v5(
        hls::stream<parallel_t> q_stream1[2],
    hls::stream<parallel_t> q_stream2[2],
    hls::stream<parallel_t> k_stream1[2],
    hls::stream<parallel_t> k_stream2[2],
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_R>> out_stream[2])
{
    
        static hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> k_matrix_cache[N_NUM][2];
#pragma HLS BIND_STORAGE variable = k_matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_matrix_cache complete dim = 3
    // =================================================================================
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
            hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> temp_storage1;
            hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> temp_storage2;
            vector2storage<72, ceildiv(PARALLEL_DIM, 9), PARALLEL_DIM>(temp_vec1, temp_storage1);
            vector2storage<72, ceildiv(PARALLEL_DIM, 9), PARALLEL_DIM>(temp_vec2, temp_storage2);
            k_matrix_cache[i + token][0] = temp_storage1;
            k_matrix_cache[i + token][1] = temp_storage2;
        }
    }
#if ATTN_K_NUM_R_FOR_PREPROC > 0
    // =================================================================================
        // =================================================================================
query_loop:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

        ap_int<8> q_array[2][ATTN_K_NUM_R * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_array complete dim = 2
        ap_int<8> k_array[ATTN_K_NUM_R * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = k_array complete dim = 1
        int result_array1[ATTN_K_NUM_R * TOKEN_DIM];
        int result_array2[ATTN_K_NUM_R * TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = result_array1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = result_array2 complete dim = 1

    load_q:
        for (int token = 0; token < 2; token++)
        {
#pragma HLS UNROLL
            for (int k_token = 0; k_token < ATTN_K_NUM_R; k_token++)
            {
#pragma HLS UNROLL
                parallel_t q_vec1 = q_stream1[token].read();
                parallel_t q_vec2 = q_stream2[token].read();

                for (int p = 0; p < PARALLEL_DIM; p++)
                {
#pragma HLS UNROLL
                    q_array[token][k_token * TOKEN_DIM + p] = q_vec1[p];
                    q_array[token][k_token * TOKEN_DIM + p + PARALLEL_DIM] = q_vec2[p];
                }
            }
        }

    key_loop:
        for (int j = 0; j < R_NUM / ATTN_K_NUM_R; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM / ATTN_K_NUM_R max = R_NUM / ATTN_K_NUM_R
#pragma HLS PIPELINE II = ATTN_II_R

        load_k:
            for (int token = 0; token < ATTN_K_NUM_R; token++)
            {
#pragma HLS UNROLL
                hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> k_chunk_uram1 = k_matrix_cache[j * ATTN_K_NUM_N + token][0];
                hls::vector<ap_int<72>, ceildiv(PARALLEL_DIM, 9)> k_chunk_uram2 = k_matrix_cache[j * ATTN_K_NUM_N + token][1];
                parallel_t k_chunk1;
                parallel_t k_chunk2;
                storage2vector<72, ceildiv(PARALLEL_DIM, 9), PARALLEL_DIM>(k_chunk_uram1, k_chunk1);
                storage2vector<72, ceildiv(PARALLEL_DIM, 9), PARALLEL_DIM>(k_chunk_uram2, k_chunk2);
                for (int t = 0; t < PARALLEL_DIM; t++)
                {
#pragma HLS UNROLL
                    k_array[token * TOKEN_DIM + t] = k_chunk1[t];
                    k_array[token * TOKEN_DIM + t + PARALLEL_DIM] = k_chunk2[t];
                }
            }

        compute_linear:
            dual_dot_product_int8_array_II<ATTN_K_NUM_R * TOKEN_DIM, ATTN_II_R>(
                q_array[0], q_array[1],
                k_array,
                result_array1, result_array2);

            hls::vector<int, NUM_HEADS * ATTN_K_NUM_R> token_sum_total[2];
#pragma HLS ARRAY_PARTITION variable = token_sum_total complete dim = 1
        token_sum:
            for (int k_token = 0; k_token < ATTN_K_NUM_R; k_token++)
            {
#pragma HLS UNROLL
                for (int head = 0; head < NUM_HEADS; head++)
                {
#pragma HLS UNROLL
                    int sum1 = 0;
                    int sum2 = 0;
                    for (int dim = 0; dim < HEAD_DIM; dim++)
                    {
#pragma HLS UNROLL
                        int idx = k_token * TOKEN_DIM + head * HEAD_DIM + dim;
                        sum1 += result_array1[idx];
                        sum2 += result_array2[idx];
                    }
                    token_sum_total[0][k_token * NUM_HEADS + head] = sum1;
                    token_sum_total[1][k_token * NUM_HEADS + head] = sum2;
                }
            }
        stream_output:
            for (int t = 0; t < 2; t++)
            {
#pragma HLS UNROLL
                out_stream[t].write(token_sum_total[t]);
            }
        }
    }
#endif
}

void Q_Kt_nxr_pass2_v9(
    float q_scale, float k_scale, float out_scale, float attn_scale,
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_R>> in_stream[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_R>> out_stream[2])
{
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 10> overall_scale_fixed = overall_scale;
#if ATTN_K_NUM_R_FOR_PREPROC > 0
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)
    key_loop:
        for (int j = 0; j < Q_KT_R_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_R_INNER_LOOP_COUNT max = Q_KT_R_INNER_LOOP_COUNT
#pragma HLS PIPELINE II = 1
            for (int token = 0; token < 2; token++)
            {
#pragma HLS UNROLL
                hls::vector<int, NUM_HEADS * ATTN_K_NUM_R> qkt_vec_in = in_stream[token].read();
                hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_R> qkt_vec_out;
                for (int k = 0; k < ATTN_K_NUM_R; k++)
                {
#pragma HLS UNROLL

                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        int dot_prod_corrected = qkt_vec_in[NUM_HEADS * k + h];
                        qkt_vec_out[NUM_HEADS * k + h] = dot_prod_corrected * overall_scale_fixed;
                    }
                }
                out_stream[token].write(qkt_vec_out);
            }
        }
    }
#endif
}
void Q_Kt_nxr_pass2_v5(
    float q_scale, float k_scale, float out_scale, float attn_scale,
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_R>> in_stream[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_R>> out_stream[2])
{
    const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
    const ap_fixed<32, 10> overall_scale_fixed = overall_scale;
#if ATTN_K_NUM_R_FOR_PREPROC > 0
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)
    key_loop:
        for (int j = 0; j < R_NUM / ATTN_K_NUM_R; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = R_NUM / ATTN_K_NUM_R max = R_NUM / ATTN_K_NUM_R
#pragma HLS PIPELINE II = 1
            for (int token = 0; token < 2; token++)
            {
#pragma HLS UNROLL
                hls::vector<int, NUM_HEADS * ATTN_K_NUM_R> qkt_vec_in = in_stream[token].read();
                hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_R> qkt_vec_out;
                for (int k = 0; k < ATTN_K_NUM_R; k++)
                {
#pragma HLS UNROLL

                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        int dot_prod_corrected = qkt_vec_in[NUM_HEADS * k + h];
                        qkt_vec_out[NUM_HEADS * k + h] = dot_prod_corrected * overall_scale_fixed;
                    }
                }
                out_stream[token].write(qkt_vec_out);
            }
        }
    }
#endif
}

void LN_pass1(
    hls::stream<parallel_t> in1[2],
    hls::stream<parallel_t> in2[2],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> out1[2],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> out2[2],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> out3[2],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> out4[2],
    hls::stream<ap_fixed<32, 10>> common_factor_A_stream[2],
    hls::stream<ap_fixed<32, 10>> common_factor_B_stream[2],
    const float out_scale,
    const ap_uint<4> in_scale_mask[TOKEN_DIM],
    const float in_scale_base)
{
#pragma HLS ARRAY_PARTITION variable = in_scale_mask complete dim = 1

process_token_groups_loop:
    for (int i = 0; i < N_NUM / 2; i += 2)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM / 2 max = N_NUM / 2

    process_parallel_tokens:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
        {
#pragma HLS UNROLL
                        int8_t in_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = in_array complete dim = 1
            int16_t x_q_array[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = x_q_array complete dim = 1

                        parallel_t in_vec1 = in1[token_idx].read();
            parallel_t in_vec2 = in2[token_idx].read();
            for (int p = 0; p < PARALLEL_DIM; p++)
            {
#pragma HLS UNROLL
                in_array[p] = in_vec1[p];
                in_array[p + PARALLEL_DIM] = in_vec2[p];
            }

                        for (int j = 0; j < TOKEN_DIM; j++)
            {
#pragma HLS UNROLL
                x_q_array[j] = in_array[j] << in_scale_mask[j];
            }

                        int32_t sum_x_q = 0;
            int64_t sum_sq_x_q = 0;
            constexpr int chunk = 192;
            for (int part = 0; part < chunk; part++)
            {
#pragma HLS PIPELINE II = 1
                for (int j = 0; j < TOKEN_DIM / chunk; j++)
                {
#pragma HLS UNROLL
                    int16_t val = x_q_array[part * TOKEN_DIM / chunk + j];
                    sum_x_q += val;
                    sum_sq_x_q += (int64_t)val * val;
                }
            }

                        float mean_x_q = (float)sum_x_q / TOKEN_DIM * in_scale_base;
            float var_val = (float)(TOKEN_DIM * sum_sq_x_q - (int64_t)sum_x_q * sum_x_q);
            const float epsilon = 1e-5f;
            float std_x_q = (in_scale_base / TOKEN_DIM) * hls::sqrt(var_val > 0 ? var_val : 0) + epsilon;

                        float inv_std_x_q = 1.0f / std_x_q;
            ap_fixed<32, 10> common_factor_A = in_scale_base * inv_std_x_q / out_scale;
            ap_fixed<32, 10> common_factor_B = mean_x_q * inv_std_x_q / out_scale;

            common_factor_A_stream[token_idx].write(common_factor_A);
            common_factor_B_stream[token_idx].write(common_factor_B);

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
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> in1[2],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> in2[2],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> in3[2],
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> in4[2],
    hls::stream<parallel_t> out1[2],
    hls::stream<parallel_t> out2[2],
    hls::stream<ap_fixed<32, 10>> common_factor_A_stream[2],
    hls::stream<ap_fixed<32, 10>> common_factor_B_stream[2],
    const ap_fixed<32, 10> weight[TOKEN_DIM],
    const ap_fixed<32, 10> bias[TOKEN_DIM],
    const ap_uint<1> a_sign[TOKEN_DIM])
{

process_token_groups_loop:
    for (int i = 0; i < N_NUM; i += 2)
    {
#pragma HLS LOOP_TRIPCOUNT min = N_NUM / 2 max = N_NUM / 2

                ap_fixed<32, 10> common_factor_A[2];
        ap_fixed<32, 10> common_factor_B[2];
        int16_t x_q_cache[2][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = common_factor_A complete dim = 1
#pragma HLS ARRAY_PARTITION variable = common_factor_B complete dim = 1
#pragma HLS ARRAY_PARTITION variable = x_q_cache complete dim = 1
#pragma HLS ARRAY_PARTITION variable = x_q_cache cyclic factor = 16 dim = 2 // Example partition

        load_and_reconstruct:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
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

                int8_t out_array[2][TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_array complete dim = 1
#pragma HLS ARRAY_PARTITION variable = out_array cyclic factor = 16 dim = 2 // Match partitioning of x_q_cache

    channel_loop:         constexpr int chunk = 192;
        for (int token_idx = 0; token_idx < 2; ++token_idx)
        {
#pragma HLS UNROLL
            for (int part = 0; part < chunk; part++)
            {
#pragma HLS PIPELINE II = 1
                for (int j = 0; j < TOKEN_DIM / chunk; j++)
                {
#pragma HLS UNROLL
                    
                    ap_fixed<32, 10> A_j = common_factor_A[token_idx] * weight[part * (TOKEN_DIM / chunk) + j];
                    ap_int<9> M;
                    ap_uint<5> N;
                    get_MN(hls::abs(A_j), M, N);
                    ap_fixed<32, 10> B_1 = bias[part * (TOKEN_DIM / chunk) + j];
                    ap_fixed<32, 10> B_2 = common_factor_B[token_idx] * weight[part * (TOKEN_DIM / chunk) + j];

                    int B_int = (B_1 - B_2).to_int() << N;
                    ap_int<9> M_signed = (a_sign[part * (TOKEN_DIM / chunk) + j] == 1) ? M : (ap_int<9>)(-M);

                    int numerator = M_signed * x_q_cache[token_idx][part * (TOKEN_DIM / chunk) + j] + B_int;
                    int x_q_out_temp = (numerator) >> N;
                    out_array[token_idx][part * (TOKEN_DIM / chunk) + j] = clip_to_int8(x_q_out_temp);
                }
            }
        }

            write_output:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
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

void softmax_pass1_nxn_v3(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_out[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[2])
{

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                hls::vector<int8_t, NUM_HEADS> row_max[2];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

        INIT_ROW_MAX:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
        {
#pragma HLS UNROLL
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                row_max[token_idx][h] = -128; // SCHAR_MIN
            }
        }

        LOOP_KEYS:
        for (int j = 0; j < N_NUM; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N_NUM max = N_NUM

                PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < 2; ++token_idx)
            {
#pragma HLS UNROLL
                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();

                                attn_scores_out[token_idx].write(in_vec);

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

        WRITE_ROW_MAX:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
        {
#pragma HLS UNROLL

            row_max_stream[token_idx].write(row_max[token_idx]);
        }
    }
}

void softmax_pass1_nxn_v9(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_out[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[2])
{

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                hls::vector<int8_t, NUM_HEADS> row_max[2];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

        INIT_ROW_MAX:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
        {
#pragma HLS UNROLL
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                row_max[token_idx][h] = -128; // SCHAR_MIN
            }
        }

        LOOP_KEYS:
        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_N_INNER_LOOP_COUNT max = Q_KT_N_INNER_LOOP_COUNT

                PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < 2; ++token_idx)
            {
#pragma HLS UNROLL
                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();

                                attn_scores_out[token_idx].write(in_vec);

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

        WRITE_ROW_MAX:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
        {
#pragma HLS UNROLL

            row_max_stream[token_idx].write(row_max[token_idx]);
        }
    }
}

void softmax_pass1_nxr_v9(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_out[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[2])
{

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                hls::vector<int8_t, NUM_HEADS> row_max[2];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

        INIT_ROW_MAX:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
        {
#pragma HLS UNROLL
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                row_max[token_idx][h] = -128; // SCHAR_MIN
            }
        }

        LOOP_KEYS:
        for (int j = 0; j < Q_KT_R_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_R_INNER_LOOP_COUNT max = Q_KT_R_INNER_LOOP_COUNT

                PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL

                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();
                if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx >= R_NUM)
                    continue;                                 attn_scores_out[token_idx].write(in_vec);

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

                hls::vector<int8_t, NUM_HEADS> row_max[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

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
                if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx >= R_NUM)
                    continue;                                 attn_scores_out[token_idx].write(in_vec);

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

        WRITE_ROW_MAX:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            row_max_stream[token_idx].write(row_max[token_idx]);
        }
    }
}

void softmax_pass2_nxn_v9(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[2])
{
#pragma HLS INTERFACE ap_fifo port = attn_scores_in
#pragma HLS INTERFACE ap_fifo port = row_max_stream
#pragma HLS INTERFACE ap_fifo port = exp_sum_inv_stream
#pragma HLS INTERFACE ap_fifo port = exp_x_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control
        hls::vector<int8_t, NUM_HEADS> row_max[2];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1
        hls::vector<ap_ufixed<32, bitcount(NUM_TOKENS)>, NUM_HEADS> exp_sum[2];
#pragma HLS ARRAY_PARTITION variable = exp_sum complete dim = 1

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

            LOOP_KEYS:
        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_N_INNER_LOOP_COUNT max = Q_KT_N_INNER_LOOP_COUNT

            if (j == 0)
            {

            READ_ROW_MAX:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL
                    if (i * 2 + token_idx >= N_NUM)
                        break;
                    row_max[token_idx] = row_max_stream[token_idx].read();
                }

            INIT_EXP_SUM:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL
                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        exp_sum[token_idx][h] = 0;
                    }
                }
            }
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

void softmax_pass2_nxn_v10(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[2])
{
#pragma HLS INTERFACE ap_fifo port = attn_scores_in
#pragma HLS INTERFACE ap_fifo port = row_max_stream
#pragma HLS INTERFACE ap_fifo port = exp_sum_inv_stream
#pragma HLS INTERFACE ap_fifo port = exp_x_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control

        hls::vector<int8_t, NUM_HEADS> row_max[2];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

                    ap_uint<32> exp_sum_xor_acc[2][NUM_HEADS];
#pragma HLS ARRAY_PARTITION variable = exp_sum_xor_acc complete dim = 1
#pragma HLS ARRAY_PARTITION variable = exp_sum_xor_acc complete dim = 2

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

            LOOP_KEYS:
        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_N_INNER_LOOP_COUNT max = Q_KT_N_INNER_LOOP_COUNT

                        if (j == 0)
            {
            READ_ROW_MAX:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL
                    if (i * 2 + token_idx >= N_NUM)
                        break; 
                                        row_max[token_idx] = row_max_stream[token_idx].read();
                }

            INIT_EXP_SUM:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL
                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        exp_sum_xor_acc[token_idx][h] = 0;
                    }
                }
            }

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL

                                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();
                hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec;

                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                                                            // int8_t shift_x = in_vec[h] - row_max[token_idx][h];
                    int8_t xor_diff = in_vec[h] ^ row_max[token_idx][h];

                                                                                                    ap_ufixed<32, 1> exp_bits;

                                        exp_bits.range(31, 0) = (ap_uint<32>)xor_diff;

                                        exp_x_vec[h] = exp_bits;

                                                                                exp_sum_xor_acc[token_idx][h] ^= exp_bits.range(31, 0);
                }
                                exp_x_stream[token_idx].write(exp_x_vec);
            }
        }

            WRITE_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv;
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                                                                                ap_uint<32> raw_bits = ~exp_sum_xor_acc[token_idx][h];

                                exp_sum_inv[h].range(31, 0) = raw_bits;
            }
                        exp_sum_inv_stream[token_idx].write(exp_sum_inv);
        }
    }
}

void softmax_pass2_nxn_v11(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[2])
{
#pragma HLS INTERFACE ap_fifo port = attn_scores_in
#pragma HLS INTERFACE ap_fifo port = row_max_stream
#pragma HLS INTERFACE ap_fifo port = exp_sum_inv_stream
#pragma HLS INTERFACE ap_fifo port = exp_x_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control

        hls::vector<int8_t, NUM_HEADS> row_max[2];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

                    ap_int<32> exp_sum[2][NUM_HEADS];
#pragma HLS ARRAY_PARTITION variable = exp_sum complete dim = 1
#pragma HLS ARRAY_PARTITION variable = exp_sum complete dim = 2

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

            LOOP_KEYS:
        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_N_INNER_LOOP_COUNT max = Q_KT_N_INNER_LOOP_COUNT

            if (j == 0)
            {
            READ_ROW_MAX:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL
                    if (i * 2 + token_idx >= N_NUM)
                        break;
                    row_max[token_idx] = row_max_stream[token_idx].read();
                }

            INIT_EXP_SUM:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL
                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        exp_sum[token_idx][h] = 0;
                    }
                }
            }

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
            {
#pragma HLS UNROLL

                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();
                hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec;

                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                                                            int8_t shift_x = in_vec[h] - row_max[token_idx][h];

                                                                                                    ap_int<32> pseudo_exp = 0;
                    pseudo_exp.range(31, 24) = shift_x;                        pseudo_exp.range(23, 0) = shift_x * 3;                                         if (pseudo_exp < 0)
                        pseudo_exp = -pseudo_exp;

                                        ap_ufixed<32, 1> exp_x_cast;
                    exp_x_cast.range(31, 0) = pseudo_exp;
                    exp_x_vec[h] = exp_x_cast;

                                                                                                    exp_sum[token_idx][h] += pseudo_exp;
                }
                exp_x_stream[token_idx].write(exp_x_vec);
            }
        }

            WRITE_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv;
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                                                                                ap_int<32> raw_inv = 0x7FFFFFFF - exp_sum[token_idx][h];

                ap_ufixed<32, 0> inv_out;
                inv_out.range(31, 0) = raw_inv;                 exp_sum_inv[h] = inv_out;
            }
            exp_sum_inv_stream[token_idx].write(exp_sum_inv);
        }
    }
}
void softmax_pass2_nxr_v9(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[2])
{
#pragma HLS INTERFACE ap_fifo port = attn_scores_in
#pragma HLS INTERFACE ap_fifo port = row_max_stream
#pragma HLS INTERFACE ap_fifo port = exp_sum_inv_stream
#pragma HLS INTERFACE ap_fifo port = exp_x_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control
    hls::vector<int8_t, NUM_HEADS> row_max[2];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1
    hls::vector<ap_ufixed<32, bitcount(NUM_TOKENS)>, NUM_HEADS> exp_sum[2];
#pragma HLS ARRAY_PARTITION variable = exp_sum complete dim = 1
LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

        
            LOOP_KEYS:
        for (int j = 0; j < Q_KT_R_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_R_INNER_LOOP_COUNT max = Q_KT_R_INNER_LOOP_COUNT
            if (j == 0)
            {

            READ_ROW_MAX:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL

                    row_max[token_idx] = row_max_stream[token_idx].read();
                }

                
            INIT_EXP_SUM:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL
                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        exp_sum[token_idx][h] = 0;
                    }
                }
            }
        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < 2; ++token_idx)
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

void softmax_pass2_nxr_v10(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> attn_scores_in[2],
    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[2])
{
#pragma HLS INTERFACE ap_fifo port = attn_scores_in
#pragma HLS INTERFACE ap_fifo port = row_max_stream
#pragma HLS INTERFACE ap_fifo port = exp_sum_inv_stream
#pragma HLS INTERFACE ap_fifo port = exp_x_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control

        hls::vector<int8_t, NUM_HEADS> row_max[2];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

                    ap_int<32> exp_sum[2][NUM_HEADS];
#pragma HLS ARRAY_PARTITION variable = exp_sum complete dim = 1
#pragma HLS ARRAY_PARTITION variable = exp_sum complete dim = 2

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

            LOOP_KEYS:
        for (int j = 0; j < Q_KT_R_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_R_INNER_LOOP_COUNT max = Q_KT_R_INNER_LOOP_COUNT

                        if (j == 0)
            {
            READ_ROW_MAX:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL
                                        row_max[token_idx] = row_max_stream[token_idx].read();
                }

            INIT_EXP_SUM:
                for (int token_idx = 0; token_idx < 2; ++token_idx)
                {
#pragma HLS UNROLL
                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                        exp_sum[token_idx][h] = 0;
                    }
                }
            }

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < 2; ++token_idx)
            {
#pragma HLS UNROLL

                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in[token_idx].read();
                hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec;

                                if (i * ATTN_PARALLEL_TOKEN_NUM + token_idx < N_NUM)
                {
                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
#pragma HLS UNROLL
                                                                        int8_t shift_x = in_vec[h] - row_max[token_idx][h];

                                                                                                                        ap_int<32> pseudo_exp = (ap_int<32>)shift_x;
                        if (pseudo_exp < 0)
                            pseudo_exp = -pseudo_exp;

                                                pseudo_exp = pseudo_exp << 4;

                                                                        ap_ufixed<32, 1> exp_x_cast;
                        exp_x_cast.range(31, 0) = pseudo_exp;
                        exp_x_vec[h] = exp_x_cast;

                                                                                                exp_sum[token_idx][h] += pseudo_exp;
                    }
                }
                exp_x_stream[token_idx].write(exp_x_vec);
            }
        }

            WRITE_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv;
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                                                                                ap_int<32> raw_inv = 0x7FFFFFFF - exp_sum[token_idx][h];

                ap_ufixed<32, 0> inv_cast;
                inv_cast.range(31, 0) = raw_inv;                 exp_sum_inv[h] = inv_cast;
            }
            exp_sum_inv_stream[token_idx].write(exp_sum_inv);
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

                hls::vector<int8_t, NUM_HEADS> row_max[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = row_max complete dim = 1

    READ_ROW_MAX:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            row_max[token_idx] = row_max_stream[token_idx].read();
        }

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
void softmax_pass3_nxn_v9(
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[2],
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_stream[2])
{
#pragma HLS INTERFACE ap_fifo port = exp_x_stream
#pragma HLS INTERFACE ap_fifo port = exp_sum_inv_stream
#pragma HLS INTERFACE ap_fifo port = qlog_out_stream
#pragma HLS INTERFACE s_axilite port = return bundle = control

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv[2];
#pragma HLS ARRAY_PARTITION variable = exp_sum_inv complete dim = 1

    READ_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
        {
#pragma HLS UNROLL

            exp_sum_inv[token_idx] = exp_sum_inv_stream[token_idx].read();
        }

            LOOP_KEYS:

        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_N_INNER_LOOP_COUNT max = Q_KT_N_INNER_LOOP_COUNT

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < 2; ++token_idx)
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

void softmax_pass3_nxr_v9(
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_stream[2],
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_stream[2],
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_stream[2])
{

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv[2];
#pragma HLS ARRAY_PARTITION variable = exp_sum_inv complete dim = 1

    READ_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
        {
#pragma HLS UNROLL

            exp_sum_inv[token_idx] = exp_sum_inv_stream[token_idx].read();
        }

            LOOP_KEYS:

        for (int j = 0; j < Q_KT_R_INNER_LOOP_COUNT; ++j)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_R_INNER_LOOP_COUNT max = Q_KT_R_INNER_LOOP_COUNT

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < 2; ++token_idx)
            {
#pragma HLS UNROLL
                hls::vector<ap_ufixed<32, 1>, NUM_HEADS> exp_x_vec = exp_x_stream[token_idx].read();
                if (i * 2 + token_idx >= N_NUM)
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

                hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = exp_sum_inv complete dim = 1

    READ_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            exp_sum_inv[token_idx] = exp_sum_inv_stream[token_idx].read();
        }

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

                hls::vector<ap_ufixed<32, 0>, NUM_HEADS> exp_sum_inv[ATTN_PARALLEL_TOKEN_NUM];
#pragma HLS ARRAY_PARTITION variable = exp_sum_inv complete dim = 1

    READ_EXP_SUM_INV:
        for (int token_idx = 0; token_idx < ATTN_PARALLEL_TOKEN_NUM; ++token_idx)
        {
#pragma HLS UNROLL

            exp_sum_inv[token_idx] = exp_sum_inv_stream[token_idx].read();
        }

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


void softmax_pass1_window(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_in,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_out,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &row_max_stream)
{
#pragma HLS INLINE off

    // =================================================================================
        // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

        // =================================================================================
                // =================================================================================
    row_loop_in_window:
        for (int q_in_win = 0; q_in_win < TOKENS_PER_WINDOW; ++q_in_win)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

                        hls::vector<int8_t, NUM_HEADS> row_max;
#pragma HLS ARRAY_PARTITION variable = row_max complete

        init_row_max:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                row_max[h] = -128;             }

            // =================================================================================
                        // =================================================================================
        col_loop_in_row:
            for (int k_in_win = 0; k_in_win < TOKENS_PER_WINDOW; ++k_in_win)
            {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

                                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in.read();

                                attn_scores_out.write(in_vec);

                            update_max:
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    if (in_vec[h] > row_max[h])
                    {
                        row_max[h] = in_vec[h];
                    }
                }
            }

                        row_max_stream.write(row_max);
        }
    }
}


void softmax_pass2_window(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &attn_scores_in,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &row_max_stream,
    hls::stream<hls::vector<softmax_t, NUM_HEADS>> &exp_sum_inv_stream,     hls::stream<hls::vector<softmax_t, NUM_HEADS>> &exp_x_stream)
{
#pragma HLS INLINE off

    // =================================================================================
        // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

        // =================================================================================
                // =================================================================================
    row_loop_in_window:
        for (int q_in_win = 0; q_in_win < TOKENS_PER_WINDOW; ++q_in_win)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

                        hls::vector<int8_t, NUM_HEADS> row_max = row_max_stream.read();

                                    hls::vector<softmax_acc_t, NUM_HEADS> exp_sum;
#pragma HLS ARRAY_PARTITION variable = exp_sum complete

        init_exp_sum:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                exp_sum[h] = 0;
            }

            // =================================================================================
                        // =================================================================================
        col_loop_in_row:
            for (int k_in_win = 0; k_in_win < TOKENS_PER_WINDOW; ++k_in_win)
            {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

                hls::vector<int8_t, NUM_HEADS> in_vec = attn_scores_in.read();
                hls::vector<softmax_t, NUM_HEADS> exp_x_vec; 
            compute_exp_and_sum:
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                                                            ap_int<9> diff = in_vec[h] - row_max[h];

                                                            softmax_t exp_x = hls::exp((softmax_t)diff);

                                        exp_x_vec[h] = exp_x;

                                        exp_sum[h] += exp_x;
                }
                exp_x_stream.write(exp_x_vec);
            }

            // =================================================================================
                        // =================================================================================
            hls::vector<softmax_t, NUM_HEADS> exp_sum_inv;
        compute_recip:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                                exp_sum_inv[h] = hls::recip(exp_sum[h]);
            }
            exp_sum_inv_stream.write(exp_sum_inv);
        }
    }
}

void softmax_pass3_window(
    hls::stream<hls::vector<softmax_t, NUM_HEADS>> &exp_x_stream,
    hls::stream<hls::vector<softmax_t, NUM_HEADS>> &exp_sum_inv_stream,
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &attn_out_stream)
{
#pragma HLS INLINE off

    // =================================================================================
        // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

        // =================================================================================
                // =================================================================================
    row_loop_in_window:
        for (int q_in_win = 0; q_in_win < TOKENS_PER_WINDOW; ++q_in_win)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

                        hls::vector<softmax_t, NUM_HEADS> exp_sum_inv = exp_sum_inv_stream.read();

            // =================================================================================
                        // =================================================================================
        col_loop_in_row:
            for (int k_in_win = 0; k_in_win < TOKENS_PER_WINDOW; ++k_in_win)
            {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

                                hls::vector<softmax_t, NUM_HEADS> exp_x_vec = exp_x_stream.read();

                                hls::vector<uint8_t, NUM_HEADS> attn_vec_out;

            normalize_and_quantize:
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                                        softmax_t prob = exp_x_vec[h] * exp_sum_inv[h];

                    int qlog = log_round(prob);
                    attn_vec_out[h] = clip_to_uint8(qlog);
                }

                                attn_out_stream.write(attn_vec_out);
            }
        }
    }
}

void matmul_v_window(
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> &qlog_out_stream,
    hls::stream<parallel_t> &v_stream1,
    hls::stream<parallel_t> &v_stream2,
    hls::stream<parallel_t> &out_stream1,
    hls::stream<parallel_t> &out_stream2,
    const float v_scale,
    const float out_scale)
{
#pragma HLS INLINE off

        const ap_fixed<16, 2> overall_scale_fixed = v_scale / out_scale;

            static int8_t v_window_cache[TOKENS_PER_WINDOW][NUM_HEADS][HEAD_DIM];
#pragma HLS BIND_STORAGE variable = v_window_cache type = RAM_T2P impl = bram
#pragma HLS ARRAY_PARTITION variable = v_window_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = v_window_cache complete dim = 3

    // =================================================================================
        // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

            load_v_window:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1
            parallel_t v_half1 = v_stream1.read();
            parallel_t v_half2 = v_stream2.read();

                        for (int p = 0; p < PARALLEL_DIM; ++p)
            {
#pragma HLS UNROLL
                v_window_cache[i][p / HEAD_DIM][p % HEAD_DIM] = v_half1[p];
                int g_idx = p + PARALLEL_DIM;
                v_window_cache[i][g_idx / HEAD_DIM][g_idx % HEAD_DIM] = v_half2[p];
            }
        }

            row_loop_in_window:         for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

                        ap_fixed<24, 8> acc[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 0

        init_acc:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; ++d)
                {
#pragma HLS UNROLL
                    acc[h][d] = 0;
                }
            }

                    col_loop_in_row:             for (int j = 0; j < TOKENS_PER_WINDOW; ++j)
            {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

                                hls::vector<uint8_t, NUM_HEADS> qlog_vec = qlog_out_stream.read();

            accumulate_av:
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                                        ap_uint<5> shift_amount = qlog_vec[h];                     for (int d = 0; d < HEAD_DIM; ++d)
                    {
#pragma HLS UNROLL
                                                int8_t v_val = v_window_cache[j][h][d];
                                                ap_fixed<16, 8> shifted_v = (ap_fixed<16, 8>)v_val >> shift_amount;
                                                acc[h][d] += shifted_v;
                    }
                }
            }

                        int8_t out_array_flat[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = out_array_flat complete dim = 1

        quantize_output:
            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; ++d)
                {
#pragma HLS UNROLL
                    ap_fixed<24, 8> scaled_acc = acc[h][d] * overall_scale_fixed;
                                        out_array_flat[h * HEAD_DIM + d] = clip_to_int8(scaled_acc.to_int());
                }
            }

                        parallel_t out_half1, out_half2;
        pack_output:
            for (int k = 0; k < PARALLEL_DIM; k++)
            {
#pragma HLS UNROLL
                out_half1[k] = out_array_flat[k];
                out_half2[k] = out_array_flat[k + PARALLEL_DIM];
            }
            out_stream1.write(out_half1);
            out_stream2.write(out_half2);
        }
    }
}

void matmul_v_v9(
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_n[2],
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_r[2],
    hls::stream<parallel_t> v_stream_n1[2],
    hls::stream<parallel_t> v_stream_n2[2],
    hls::stream<parallel_t> out_stream_n1[2],
    hls::stream<parallel_t> out_stream_n2[2],
    const float v_scale,
    const float out_scale)
{

    const ap_fixed<16, 2> overall_scale_fixed = v_scale / out_scale;

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

        ap_fixed<24, 8> acc[2][NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 1
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 2
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 3

    INIT_ACC:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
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

        LOOP_KEYS:
        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT / 2; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_N_INNER_LOOP_COUNT max = Q_KT_N_INNER_LOOP_COUNT
#pragma HLS PIPELINE II = 1

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < 2; ++token_idx)
            {
#pragma HLS UNROLL
                // ====================================================================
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

                                hls::vector<uint8_t, NUM_HEADS> qlog_n_vec = qlog_out_n[token_idx].read();
                hls::vector<uint8_t, NUM_HEADS> qlog_r_vec = qlog_out_r[token_idx].read();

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

        QUANTIZE_AND_OUTPUT:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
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

void matmul_v_v10(
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_n[2],
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_r[2],
    hls::stream<parallel_t> v_stream_n1[2],
    hls::stream<parallel_t> v_stream_n2[2],
    hls::stream<parallel_t> out_stream_n1[2],
    hls::stream<parallel_t> out_stream_n2[2],
    const float v_scale,
    const float out_scale)
{
        // const ap_fixed<16, 2> overall_scale_fixed = v_scale / out_scale;

LOOP_QUERY_GROUPS:
    for (int i = 0; i < ceildiv(N_NUM, 2); ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = ceildiv(N_NUM, 2) max = ceildiv(N_NUM, 2)

                                int16_t acc[2][NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 1
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 2
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 3

    INIT_ACC:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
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

    LOOP_KEYS:
        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT / 2; ++j)
        {
#pragma HLS LOOP_TRIPCOUNT min = Q_KT_N_INNER_LOOP_COUNT max = Q_KT_N_INNER_LOOP_COUNT
#pragma HLS PIPELINE II = 1

        PROCESS_PARALLEL_TOKENS:
            for (int token_idx = 0; token_idx < 2; ++token_idx)
            {
#pragma HLS UNROLL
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

                                hls::vector<uint8_t, NUM_HEADS> qlog_n_vec = qlog_out_n[token_idx].read();
                hls::vector<uint8_t, NUM_HEADS> qlog_r_vec = qlog_out_r[token_idx].read();

                                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    for (int d = 0; d < HEAD_DIM; ++d)
                    {
#pragma HLS UNROLL
                                                                                                                        
                        int8_t val = v_vec[h][d];

                                                                                                int8_t qlog_xor_op = val ^ (int8_t)qlog_n_vec[h] ^ (int8_t)qlog_r_vec[h];

                                                acc[token_idx][h][d] += qlog_xor_op;
                    }
                }
            }
        }

        QUANTIZE_AND_OUTPUT:
        for (int token_idx = 0; token_idx < 2; ++token_idx)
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
                                                            out_vec[h * HEAD_DIM + p] = (int8_t)(acc[token_idx][h][p]);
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

                                hls::vector<uint8_t, NUM_HEADS> qlog_n_vec = qlog_out_n[token_idx].read();
                hls::vector<uint8_t, NUM_HEADS> qlog_r_vec = qlog_out_r[token_idx].read();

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
    #pragma HLS INLINE off

            static storage_uram_t matrix_cache[NUM_TOKENS][2];
#pragma HLS BIND_STORAGE variable = matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = matrix_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = matrix_cache complete dim = 3

    // =================================================================================
        // =================================================================================
load_matrix_cache:
    for (int i = 0; i < NUM_TOKENS; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
                parallel_t temp_vec1 = in_stream1.read();
        parallel_t temp_vec2 = in_stream2.read();

                storage_uram_t temp_storage1;
        storage_uram_t temp_storage2;

                vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec1, temp_storage1);
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec2, temp_storage2);

                matrix_cache[i][0] = temp_storage1;
        matrix_cache[i][1] = temp_storage2;
    }

    // =================================================================================
        // =================================================================================
reorder_and_stream_out:
        for (int wy = 0; wy < NUM_WINDOWS_Y; ++wy)
    {
        for (int wx = 0; wx < NUM_WINDOWS_X; ++wx)
        {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS_X max = NUM_WINDOWS_X
                        for (int y = 0; y < H_WINDOW; ++y)
            {
                for (int x = 0; x < W_WINDOW; ++x)
                {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN

                                        int global_y = wy * H_WINDOW + y;
                    int global_x = wx * W_WINDOW + x;

                                        int linear_idx = global_y * W + global_x;

                                        storage_uram_t data_chunk1 = matrix_cache[linear_idx][0];
                    storage_uram_t data_chunk2 = matrix_cache[linear_idx][1];

                                        parallel_t out_vec1;
                    parallel_t out_vec2;

                                        storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(data_chunk1, out_vec1);
                    storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(data_chunk2, out_vec2);

                                        out_stream1.write(out_vec1);
                    out_stream2.write(out_vec2);
                }
            }
        }
    }
}


void reorder_window_to_row(
    hls::stream<parallel_t> &in_stream1,
    hls::stream<parallel_t> &in_stream2,
    hls::stream<parallel_t> &out_stream1,
    hls::stream<parallel_t> &out_stream2)
{
#pragma HLS INLINE off

            static storage_uram_t matrix_cache[NUM_TOKENS][2];
#pragma HLS BIND_STORAGE variable = matrix_cache type = RAM_T2P impl = uram
#pragma HLS ARRAY_PARTITION variable = matrix_cache complete dim = 2

    // =================================================================================
        // =================================================================================
load_matrix_cache_window_major:
        for (int i = 0; i < NUM_TOKENS; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
                parallel_t temp_vec1 = in_stream1.read();
        parallel_t temp_vec2 = in_stream2.read();

                storage_uram_t temp_storage1;
        storage_uram_t temp_storage2;

                vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec1, temp_storage1);
        vector2storage<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(temp_vec2, temp_storage2);

                matrix_cache[i][0] = temp_storage1;
        matrix_cache[i][1] = temp_storage2;
    }

    // =================================================================================
        // =================================================================================
reorder_and_stream_out_row_major:
        for (int global_y = 0; global_y < H; ++global_y)
    {
                for (int global_x = 0; global_x < W; ++global_x)
        {
#pragma HLS LOOP_TRIPCOUNT min = NUM_TOKENS max = NUM_TOKENS
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN

                                    const int wy = global_y / H_WINDOW;
            const int wx = global_x / W_WINDOW;

                        const int y_in_win = global_y % H_WINDOW;
            const int x_in_win = global_x % W_WINDOW;

                        const int window_start_idx = (wy * NUM_WINDOWS_X + wx) * TOKENS_PER_WINDOW;

                        const int idx_in_window = y_in_win * W_WINDOW + x_in_win;

                        const int linear_window_idx = window_start_idx + idx_in_window;

                                    storage_uram_t data_chunk1 = matrix_cache[linear_window_idx][0];
            storage_uram_t data_chunk2 = matrix_cache[linear_window_idx][1];

                        parallel_t out_vec1;
            parallel_t out_vec2;

                        storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(data_chunk1, out_vec1);
            storage2vector<STORAGE_BITWIDTH, STORAGE_ARRAY_SIZE, PARALLEL_DIM>(data_chunk2, out_vec2);

                        out_stream1.write(out_vec1);
            out_stream2.write(out_vec2);
        }
    }
}


void Q_Kt_window_pass1(
    hls::stream<parallel_t> &q_stream1,
    hls::stream<parallel_t> &q_stream2,
    hls::stream<parallel_t> &k_stream1,
    hls::stream<parallel_t> &k_stream2,
    hls::stream<hls::vector<int32_t, NUM_HEADS>> &out_stream)
{

            static storage_uram_t k_window_cache[TOKENS_PER_WINDOW][2];
#pragma HLS BIND_STORAGE variable = k_window_cache type = RAM_T2P impl = bram
#pragma HLS ARRAY_PARTITION variable = k_window_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = k_window_cache complete dim = 3

    // =================================================================================
        // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

        // =================================================================================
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
                // =================================================================================
    query_loop_in_window:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        { #pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW

                        ap_int<8> q_token_unpacked[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = q_token_unpacked complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q_token_unpacked complete dim = 2

                        parallel_t q_vec1 = q_stream1.read();
            parallel_t q_vec2 = q_stream2.read();
            ap_int<8> q_array_flat[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_array_flat complete dim = 1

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
                    q_token_unpacked[h][d] = q_array_flat[h * HEAD_DIM + d];
                }
            }

        key_loop_in_window:
            for (int j = 0; j < TOKENS_PER_WINDOW; ++j)
            { #pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1

                                ap_int<8> k_token_unpacked[NUM_HEADS][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable = k_token_unpacked complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k_token_unpacked complete dim = 2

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

                                out_stream.write(dot_products);
            }
        }
    }
}


void Q_Kt_window_pass2(
    float q_scale,
    float k_scale,
    float out_scale,
    float attn_scale,
    hls::stream<hls::vector<int32_t, NUM_HEADS>> &in_stream,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &out_stream)
{
#pragma HLS INLINE off

        const float overall_scale = (q_scale * k_scale * attn_scale) / out_scale;
        const softmax_t overall_scale_fixed = overall_scale;

                const int total_iterations = NUM_WINDOWS * TOKENS_PER_WINDOW * TOKENS_PER_WINDOW;

scaling_loop:
    for (int i = 0; i < total_iterations; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = total_iterations max = total_iterations
#pragma HLS PIPELINE II = 1

                hls::vector<int32_t, NUM_HEADS> qkt_vec_in = in_stream.read();

                hls::vector<int8_t, NUM_HEADS> qkt_vec_out;

    head_scale_loop:
        for (int h = 0; h < NUM_HEADS; ++h)
        {
#pragma HLS UNROLL
                        int32_t dot_prod_corrected = qkt_vec_in[h];
            qkt_vec_out[h] = dot_prod_corrected * overall_scale_fixed;
        }

                out_stream.write(qkt_vec_out);
    }
}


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

void gelu_v9(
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
    for (int i = 0; i < N_NUM / 2; i++)
    {

    dim_outer_loop:
        for (int j = 0; j < Q_KT_N_INNER_LOOP_COUNT; j += 1)
        {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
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

// void relative_position_embedding_window(
//     hls::stream<parallel_t> &q_stream1,
//     hls::stream<parallel_t> &q_stream2,
//     const axi_bus_t *y_relative_gmem,
//     const axi_bus_t *x_relative_gmem,
//     hls::stream<hls::vector<int32_t, NUM_HEADS>> &bias_stream)
// {
// #pragma HLS INTERFACE m_axi port = y_relative_gmem offset = slave bundle = gmem0 depth = 2048 // (14*14*64)/8/32
// #pragma HLS INTERFACE m_axi port = x_relative_gmem offset = slave bundle = gmem1 depth = 2048 // (14*14*64)/8/32
// #pragma HLS INLINE off

//     static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> y_relative_bram[H_WINDOW][H_WINDOW];
// #pragma HLS BIND_STORAGE variable = y_relative_bram type = RAM_T2P impl = BRAM
// #pragma HLS ARRAY_PARTITION variable = y_relative_bram complete dim = 3

//     static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> x_relative_bram[W_WINDOW][W_WINDOW];
// #pragma HLS BIND_STORAGE variable = x_relative_bram type = RAM_T2P impl = BRAM
// #pragma HLS ARRAY_PARTITION variable = x_relative_bram complete dim = 3

// LOAD_Y_REL_WINDOW:
//     for (int i = 0; i < H_WINDOW; ++i)
//     {
//         for (int j = 0; j < H_WINDOW; ++j)
//         {
// #pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
// #pragma HLS LOOP_FLATTEN
//             hls::vector<int8_t, HEAD_DIM> temp_y_vec;
//             for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k)
//             {
// #pragma HLS PIPELINE II = 1
//                 int axi_addr = (i * H_WINDOW + j) * (HEAD_DIM / ELEMENT_PER_AXI) + k;
//                 axi_bus_t axi_word = y_relative_gmem[axi_addr];
//                 for (int l = 0; l < ELEMENT_PER_AXI; ++l)
//                 {
// #pragma HLS UNROLL
//                     temp_y_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
//                 }
//             }
//             vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_y_vec, y_relative_bram[i][j]);
//         }
//     }

// LOAD_X_REL_WINDOW:
//     for (int i = 0; i < W_WINDOW; ++i)
//     {
//         for (int j = 0; j < W_WINDOW; ++j)
//         {
// #pragma HLS PIPELINE II = (HEAD_DIM / ELEMENT_PER_AXI)
// #pragma HLS LOOP_FLATTEN
//             hls::vector<int8_t, HEAD_DIM> temp_x_vec;
//             for (int k = 0; k < HEAD_DIM / ELEMENT_PER_AXI; ++k)
//             {
// #pragma HLS PIPELINE II = 1
//                 int axi_addr = (i * W_WINDOW + j) * (HEAD_DIM / ELEMENT_PER_AXI) + k;
//                 axi_bus_t axi_word = x_relative_gmem[axi_addr];
//                 for (int l = 0; l < ELEMENT_PER_AXI; ++l)
//                 {
// #pragma HLS UNROLL
//                     temp_x_vec[k * ELEMENT_PER_AXI + l] = axi_word[l];
//                 }
//             }
//             vector2storage<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(temp_x_vec, x_relative_bram[i][j]);
//         }
//     }

//     static ap_int<8> q_window_cache[TOKENS_PER_WINDOW][NUM_HEADS][HEAD_DIM];
// #pragma HLS BIND_STORAGE variable = q_window_cache type = RAM_T2P impl = bram
// #pragma HLS ARRAY_PARTITION variable = q_window_cache complete dim = 2
// #pragma HLS ARRAY_PARTITION variable = q_window_cache complete dim = 3

//     // =================================================================================
//     // =================================================================================
// window_loop:
//     for (int win = 0; win < NUM_WINDOWS; ++win)
//     {
// #pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

//     load_q_window:
//         for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
//         {
// #pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
// #pragma HLS PIPELINE II = 1
//             parallel_t q_vec1 = q_stream1.read();
//             parallel_t q_vec2 = q_stream2.read();
//             ap_int<8> q_array_flat[TOKEN_DIM];
// #pragma HLS ARRAY_PARTITION variable = q_array_flat complete dim = 0

//             for (int p = 0; p < PARALLEL_DIM; p++)
//             {
// #pragma HLS UNROLL
//                 q_array_flat[p] = q_vec1[p];
//                 q_array_flat[p + PARALLEL_DIM] = q_vec2[p];
//             }
//             for (int h = 0; h < NUM_HEADS; h++)
//             {
// #pragma HLS UNROLL
//                 for (int d = 0; d < HEAD_DIM; d++)
//                 {
// #pragma HLS UNROLL
//                     q_window_cache[i][h][d] = q_array_flat[h * HEAD_DIM + d];
//                 }
//             }
//         }

//     rpe_compute_loop:
//         for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
// #pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
//             for (int j = 0; j < TOKENS_PER_WINDOW; ++j)
// #pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
// #pragma HLS PIPELINE II = 1

//                 const int y_q = i / W_WINDOW;
//                 const int x_q = i % W_WINDOW;
//                 const int y_k = j / W_WINDOW;
//                 const int x_k = j % W_WINDOW;

//                 hls::vector<int8_t, HEAD_DIM> y_rel_vec, x_rel_vec;
//                 storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(y_relative_bram[y_q][y_k], y_rel_vec);
//                 storage2vector<72, RELATIVE_ARRAY_SIZE, HEAD_DIM>(x_relative_bram[x_q][x_k], x_rel_vec);

//                 hls::vector<int32_t, NUM_HEADS> total_bias;
//             head_bias_loop:
//                 for (int h = 0; h < NUM_HEADS; ++h)
//                 {
// #pragma HLS UNROLL
//                     int32_t y_bias = 0;
//                     int32_t x_bias = 0;
//                 dot_prod_dim_loop:
//                     for (int d = 0; d < HEAD_DIM; ++d)
//                     {
// #pragma HLS UNROLL
//                         // Q[h][d] * RPE_y[d]
//                         y_bias += q_window_cache[i][h][d] * y_rel_vec[d];
//                         // Q[h][d] * RPE_x[d]
//                         x_bias += q_window_cache[i][h][d] * x_rel_vec[d];
//                     }
//                     total_bias[h] = y_bias + x_bias;
//                 }

//                 bias_stream.write(total_bias);
//             }
//         }
//     }
// }
void relative_position_embedding_window(
        hls::stream<parallel_t> &q_stream1,
    hls::stream<parallel_t> &q_stream2,
        const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_relative_bram[H_WINDOW][H_WINDOW],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_relative_bram[W_WINDOW][W_WINDOW],
        hls::stream<hls::vector<int32_t, NUM_HEADS>> &bias_stream)
{
   
    #pragma HLS ARRAY_PARTITION variable = y_relative_bram complete dim = 3
#pragma HLS ARRAY_PARTITION variable = x_relative_bram complete dim = 3

        static ap_int<8> q_window_cache[TOKENS_PER_WINDOW][NUM_HEADS][HEAD_DIM];
#pragma HLS BIND_STORAGE variable = q_window_cache type = RAM_T2P impl = bram
#pragma HLS ARRAY_PARTITION variable = q_window_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = q_window_cache complete dim = 3

    // =================================================================================
        // =================================================================================
window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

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

            rpe_compute_loop:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        { #pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
            for (int j = 0; j < TOKENS_PER_WINDOW; ++j)
            { #pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1

                const int y_q = i / W_WINDOW;
                const int x_q = i % W_WINDOW;
                const int y_k = j / H_WINDOW;                 const int x_k = j % W_WINDOW;

                                hls::vector<int8_t, HEAD_DIM> y_rel_vec, x_rel_vec;
                storage2vector<72, ceildiv(HEAD_DIM, 9), HEAD_DIM>(y_relative_bram[y_q][y_k], y_rel_vec);
                storage2vector<72, ceildiv(HEAD_DIM, 9), HEAD_DIM>(x_relative_bram[x_q][x_k], x_rel_vec);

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
                        y_bias += q_window_cache[i][h][d] * y_rel_vec[d];
                        x_bias += q_window_cache[i][h][d] * x_rel_vec[d];
                    }
                    total_bias[h] = y_bias + x_bias;
                }

                bias_stream.write(total_bias);
            }
        }
    }
}



void relative_position_embedding_window_v2(
    hls::stream<parallel_t> &q_stream1,
    hls::stream<parallel_t> &q_stream2,
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_relative_bram[H_WINDOW][H_WINDOW],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_relative_bram[W_WINDOW][W_WINDOW],
    hls::stream<hls::vector<int32_t, NUM_HEADS>> &bias_stream)
{
#pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable = y_relative_bram complete dim = 2
#pragma HLS ARRAY_PARTITION variable = x_relative_bram complete dim = 2

        static ap_int<8> q_window_cache[TOKENS_PER_WINDOW][NUM_HEADS][HEAD_DIM];
#pragma HLS BIND_STORAGE variable = q_window_cache type = RAM_T2P impl = bram
#pragma HLS ARRAY_PARTITION variable = q_window_cache complete dim = 2
#pragma HLS ARRAY_PARTITION variable = q_window_cache complete dim = 3

window_loop:
    for (int win = 0; win < NUM_WINDOWS; ++win)
    {
#pragma HLS LOOP_TRIPCOUNT min = NUM_WINDOWS max = NUM_WINDOWS

    load_q_window:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1
            parallel_t q_vec1 = q_stream1.read();
            parallel_t q_vec2 = q_stream2.read();

                        ap_int<8> q_array_flat[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = q_array_flat complete dim = 1

            for (int p = 0; p < PARALLEL_DIM; ++p)
            {
#pragma HLS UNROLL
                q_array_flat[p] = q_vec1[p];
                q_array_flat[p + PARALLEL_DIM] = q_vec2[p];
            }

            for (int h = 0; h < NUM_HEADS; ++h)
            {
#pragma HLS UNROLL
                for (int d = 0; d < HEAD_DIM; ++d)
                {
#pragma HLS UNROLL
                    q_window_cache[i][h][d] = q_array_flat[h * HEAD_DIM + d];
                }
            }
        }

    rpe_compute_loop:
        for (int i = 0; i < TOKENS_PER_WINDOW; ++i)
        {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
            for (int j = 0; j < TOKENS_PER_WINDOW; ++j)
            {
#pragma HLS LOOP_TRIPCOUNT min = TOKENS_PER_WINDOW max = TOKENS_PER_WINDOW
#pragma HLS PIPELINE II = 1

                                const int y_q = i / W_WINDOW;
                const int x_q = i % W_WINDOW;
                const int y_k = j / W_WINDOW;                 const int x_k = j % W_WINDOW;

                                hls::vector<int8_t, HEAD_DIM> y_rel_vec, x_rel_vec;
                storage2vector<72, ceildiv(HEAD_DIM, 9), HEAD_DIM>(y_relative_bram[y_q][y_k], y_rel_vec);
                storage2vector<72, ceildiv(HEAD_DIM, 9), HEAD_DIM>(x_relative_bram[x_q][x_k], x_rel_vec);

                                hls::vector<int32_t, NUM_HEADS> total_bias;
#pragma HLS ARRAY_PARTITION variable = total_bias complete

            head_bias_loop:
                for (int h = 0; h < NUM_HEADS; ++h)
                {
#pragma HLS UNROLL
                    int32_t y_acc = 0;
                    int32_t x_acc = 0;

                dim_loop:
                    for (int d = 0; d < HEAD_DIM; ++d)
                    {
#pragma HLS UNROLL
                                                ap_int<8> qv = q_window_cache[i][h][d];
                        ap_int<8> ry = y_rel_vec[d];
                        ap_int<8> rx = x_rel_vec[d];

                                                                        ap_uint<2> sh_y = (ap_uint<2>)(ry & 0x3);
                        ap_uint<2> sh_x = (ap_uint<2>)(rx & 0x3);

                                                                        int16_t mix_y = (int16_t)((int16_t)qv << sh_y) + (int16_t)(qv ^ ry);
                        int16_t mix_x = (int16_t)((int16_t)qv << sh_x) + (int16_t)(qv ^ rx);

                                                y_acc += (int32_t)mix_y;
                        x_acc += (int32_t)mix_x;
                    }

                    total_bias[h] = y_acc + x_acc;
                }

                bias_stream.write(total_bias);
            }
        }
    }
}



template <int N>
void relative_position_embedding_add_global(
    hls::stream<hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_N>> &qkt_stream,
    hls::stream<hls::vector<int, NUM_HEADS>> &x_relative_stream,
    hls::stream<hls::vector<int, NUM_HEADS>> &y_relative_stream,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &output_stream,
    const float S_qkt,
    const float S_bias)
{
            const float S_intermediate = (S_qkt > S_bias) ? S_qkt : S_bias;
    const float inv_S_intermediate = 1.0f / S_intermediate;

        const float S_out = (S_intermediate > S_bias) ? S_intermediate : S_bias;
    const float inv_S_out = 1.0f / S_out;

LOOP_ADD_BIAS:
    for (int i = 0; i < N; ++i)
    {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N max = N

                hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_N> qkt_vec = qkt_stream.read();
        hls::vector<int, NUM_HEADS> x_bias_vec = x_relative_stream.read();
        hls::vector<int, NUM_HEADS> y_bias_vec = y_relative_stream.read();

        hls::vector<int8_t, NUM_HEADS> output_vec;
#pragma HLS ARRAY_PARTITION variable = output_vec complete

    LOOP_HEADS:
        for (int h = 0; h < NUM_HEADS; ++h)
        {
#pragma HLS UNROLL

            
                        float qkt_float = (float)qkt_vec[h] * S_qkt;
            float x_bias_float = (float)x_bias_vec[h] * S_bias;

                        float sum1_float = qkt_float + x_bias_float;

            
                                    float y_bias_float = (float)y_bias_vec[h] * S_bias;
            float sum2_float = sum1_float + y_bias_float;

                        float requantized_float = sum2_float * inv_S_out;

                        int32_t rounded_val = roundf(requantized_float);
            output_vec[h] = clip_to_int8(rounded_val);         }

                output_stream.write(output_vec);
    }
}

void relative_position_embedding_add_window(
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &qkt_stream,
    hls::stream<hls::vector<int32_t, NUM_HEADS>> &bias_stream,
    hls::stream<hls::vector<int8_t, NUM_HEADS>> &output_stream,
    const float S_qkt,
    const float S_bias)
{
#pragma HLS INLINE off

            const float S_out = (S_qkt > S_bias) ? S_qkt : S_bias;
    const float inv_S_out = 1.0f / S_out;

            const int total_iterations = NUM_WINDOWS * TOKENS_PER_WINDOW * TOKENS_PER_WINDOW;

LOOP_ADD_BIAS:
    for (int i = 0; i < total_iterations; ++i)
    {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = total_iterations max = total_iterations

                hls::vector<int8_t, NUM_HEADS> qkt_vec = qkt_stream.read();
        hls::vector<int32_t, NUM_HEADS> bias_vec = bias_stream.read();

        hls::vector<int8_t, NUM_HEADS> output_vec;
#pragma HLS ARRAY_PARTITION variable = output_vec complete

    LOOP_HEADS:
        for (int h = 0; h < NUM_HEADS; ++h)
        {
#pragma HLS UNROLL
                        float qkt_float = (float)qkt_vec[h] * S_qkt;
                        float bias_float = (float)bias_vec[h] * S_bias;

                        float sum_float = qkt_float + bias_float;

                        float requantized_float = sum_float * inv_S_out;

                                    int32_t rounded_val = roundf(requantized_float);

                        if (rounded_val > 127)
            {
                output_vec[h] = 127;
            }
            else if (rounded_val < -128)
            {
                output_vec[h] = -128;
            }
            else
            {
                output_vec[h] = (int8_t)rounded_val;
            }
        }

                output_stream.write(output_vec);
    }
}


template <int N>
void add_shortcut_rescale(
    hls::stream<parallel_t> &inA_s1, hls::stream<parallel_t> &inA_s2,
    hls::stream<parallel_t> &inB_s1, hls::stream<parallel_t> &inB_s2,
    hls::stream<parallel_t> &out_s1, hls::stream<parallel_t> &out_s2,
    ap_fixed<32, 10> overall_scale)
{
add_loop:
    for (int i = 0; i < N; ++i)
    { #pragma HLS LOOP_TRIPCOUNT min = N max = N
#pragma HLS PIPELINE II = 1

        parallel_t a1 = inA_s1.read();
        parallel_t a2 = inA_s2.read();
        parallel_t b1 = inB_s1.read();
        parallel_t b2 = inB_s2.read();

        int cache_array[TOKEN_DIM];
        int8_t result[TOKEN_DIM];
#pragma HLS ARRAY_PARTITION variable = result complete
#pragma HLS ARRAY_PARTITION variable = cache_array complete

        
        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            cache_array[p] = a1[p] + b1[p];
            cache_array[p + PARALLEL_DIM] = a2[p] + b2[p];
        }

        
        for (int j = 0; j < TOKEN_DIM; j++)
        {
#pragma HLS UNROLL
            // int requant_val = cache_array[j] * overall_scale;
            int requant_val = cache_array[j];
            result[j] = clip_to_int8(requant_val);
        }

                parallel_t out_vec1, out_vec2;

        for (int p = 0; p < PARALLEL_DIM; p++)
        {
#pragma HLS UNROLL
            out_vec1[p] = result[p];
            out_vec2[p] = result[p + PARALLEL_DIM];
        }
        out_s1.write(out_vec1);
        out_s2.write(out_vec2);
    }
}

template <int N>
void split_stream(hls::stream<int> &in, hls::stream<int> &out1, hls::stream<int> &out2)
{
    for (int i = 0; i < N / 2; ++i)
    { #pragma HLS PIPELINE II = 2
        out1.write(in.read());
        out2.write(in.read());
    }
}


template <int N>
void pack_stream_for_mlp2(hls::stream<int> in_stream[2], hls::stream<hls::vector<int, MLP1_TOKEN_NUM>> out_stream[2])
{
    for (int i = 0; i < N / MLP1_TOKEN_NUM; ++i)
    {

        hls::vector<int, MLP1_TOKEN_NUM> vec0, vec1;
        for (int k = 0; k < MLP1_TOKEN_NUM; ++k)
        {
#pragma HLS PIPELINE II = 1
            vec0[k] = in_stream[0].read();
            vec1[k] = in_stream[1].read();
        }
        out_stream[0].write(vec0);
        out_stream[1].write(vec1);
    }
}
template <int N, int HEADS>
void shortcut_rpe_bias(
    hls::stream<hls::vector<int, HEADS>> &in_stream,
    hls::stream<hls::vector<int, HEADS>> &out1_stream,
    hls::stream<hls::vector<int, HEADS>> &out2_stream)
{
    for (int i = 0; i < N; i++)
    {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N max = N
        hls::vector<int, HEADS> temp = in_stream.read();
        out1_stream.write(temp);
        out2_stream.write(temp);
    }
}


template <int N, int HEADS1, int HEADS2>
void passthrough_unpacker(
    hls::stream<hls::vector<int8_t, HEADS1>> &in_stream,
    hls::stream<hls::vector<int8_t, HEADS2>> &out_stream)
{
            for (int i = 0; i < N; ++i)
    { #pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = N max = N
        hls::vector<int8_t, HEADS1> in_vec = in_stream.read();
        hls::vector<int8_t, HEADS2> out_vec;
        for (int h = 0; h < HEADS2; h++)
        {
#pragma HLS UNROLL
            if (h < HEADS1)
                out_vec[h] = in_vec[h];
            else
                out_vec[h] = 0;         }
        out_stream.write(out_vec);
    }
}
template <int N, typename T>
void pad_stream_producer(
    hls::stream<T> &stream)
{
producer_loop_single:
    for (int i = 0; i < N; ++i)
    {
#pragma HLS PIPELINE II = 1
        T temp_vec = 0;
        stream.write(temp_vec);
    }
}
template <int N, typename T>
void pad_stream_sink(
    hls::stream<T> &stream)
{
sink_loop_single:
    for (int i = 0; i < N; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N max = N
#pragma HLS PIPELINE II = 1
        stream.read();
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
void shortcut_2out(
    hls::stream<parallel_t> &input_stream1,
    hls::stream<parallel_t> &input_stream2,
    hls::stream<parallel_t> &stream_outA_1,
    hls::stream<parallel_t> &stream_outA_2,
    hls::stream<parallel_t> &stream_outB_1,
    hls::stream<parallel_t> &stream_outB_2)
{
    for (int i = 0; i < N; ++i)
    {
#pragma HLS PIPELINE II = 1
        parallel_t feature_vec1 = input_stream1.read();
        parallel_t feature_vec2 = input_stream2.read();
        stream_outA_1.write(feature_vec1);
        stream_outA_2.write(feature_vec2);
        stream_outB_1.write(feature_vec1);
        stream_outB_2.write(feature_vec2);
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

// --------------------------------------------------------
// --------------------------------------------------------
void pass1_histogram(hls::stream<int8_t> &in_stream,
                               hls::stream<int> &bucket_stream,
                               hls::stream<int8_t> &data_cache_stream)
{
        int bucket[256];
#pragma HLS BIND_STORAGE variable = bucket type = ram_2p impl = lutram

init_hist:
    for (int i = 0; i < 256; i++)
    {
#pragma HLS PIPELINE II = 1
        bucket[i] = 0;
    }

        int last_idx = -1;
    int last_val = 0;

process_data:
    for (int i = 0; i < LAST_N_NUM; i++)
    {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = bucket inter false

        int8_t val = in_stream.read();

                data_cache_stream.write(val);

                int idx = (int)val + 128; 
                int count;
        if (idx == last_idx)
        {
            count = last_val;
        }
        else
        {
            count = bucket[idx];
        }

        int next_count = count + 1;
        bucket[idx] = next_count;

        last_idx = idx;
        last_val = next_count;
    }

export_hist:
    for (int i = 0; i < 256; i++)
    {
#pragma HLS PIPELINE II = 1
        bucket_stream.write(bucket[i]);
    }
}

// --------------------------------------------------------
// --------------------------------------------------------
void pass2_threshold(hls::stream<int> &bucket_stream,
                             hls::stream<int8_t> &threshold_stream)
{
            int local_bucket[256];

load_bucket:
    for (int i = 0; i < 256; i++)
    {
#pragma HLS PIPELINE II = 1
        local_bucket[i] = bucket_stream.read();
    }

        int count_acc = 0;
    int threshold_idx = 0;
    bool found = false;

calc_thresh:
    for (int i = 255; i >= 0; i--)
    {
#pragma HLS PIPELINE II = 1
        int count = local_bucket[i];
        count_acc += count;

        if (count_acc >= N_NUM && !found)
        {
            threshold_idx = i;
            found = true;
        }
    }

        int8_t threshold = (int8_t)(threshold_idx - 128);
    threshold_stream.write(threshold);
}

// --------------------------------------------------------
// --------------------------------------------------------
void pass3_filter(hls::stream<int8_t> &threshold_stream,
                           hls::stream<int8_t> &data_cache_stream,
                           hls::stream<int> &out_stream)
{
        int8_t threshold = threshold_stream.read();

    int out_cnt = 0;

filter_loop:
    for (int i = 0; i < LAST_N_NUM; i++)
    {
#pragma HLS PIPELINE II = 1

                int8_t val = data_cache_stream.read();

                if (val >= threshold)
        {
                        if (out_cnt < N_NUM)
            {
                out_stream.write(i);
                out_cnt++;
            }
        }
    }
}
void load_input_to_stream(const int8_t* input_array, hls::stream<int8_t>& out_stream) {
    load_loop: for (int i = 0; i < LAST_N_NUM; i++) {
        #pragma HLS PIPELINE II=1
        out_stream.write(input_array[i]);
    }
}

// ========================================================
// ========================================================
void store_stream_to_output(hls::stream<int>& in_stream, int* output_array) {
    store_loop: for (int i = 0; i < N_NUM; i++) {
        #pragma HLS PIPELINE II=1
        output_array[i] = in_stream.read();
    }
}
void find_important_tokens(int8_t input_tokens[LAST_N_NUM], int output_indices[N_NUM]) {
        #pragma HLS INTERFACE ap_memory port=input_tokens
    #pragma HLS INTERFACE ap_memory port=output_indices
    #pragma HLS INTERFACE ap_ctrl_hs port=return

        #pragma HLS DATAFLOW

    // ----------------------------------------------------
        // ----------------------------------------------------
    
    hls::stream<int8_t> s_input_data;
        #pragma HLS STREAM variable=s_input_data depth=2

    hls::stream<int> s_bucket;
        #pragma HLS STREAM variable=s_bucket depth=256

    hls::stream<int8_t> s_cache;
                #pragma HLS STREAM variable=s_cache depth=LAST_N_NUM

    hls::stream<int8_t> s_threshold;
    #pragma HLS STREAM variable=s_threshold depth=2

    hls::stream<int> s_output_indices;
    #pragma HLS STREAM variable=s_output_indices depth=2

    // ----------------------------------------------------
        // ----------------------------------------------------
    
        load_input_to_stream(input_tokens, s_input_data);

        pass1_histogram(s_input_data, s_bucket, s_cache);

        pass2_threshold(s_bucket, s_threshold);

        pass3_filter(s_threshold, s_cache, s_output_indices);

        store_stream_to_output(s_output_indices, output_indices);
}

void load_all_weights(
        hls::stream<ap_axiu<AXIS_DATA_WIDTH, 0, 0, 0>> &weight_stream,

    
        ap_uint<4> ln1_in_scale_mask[TOKEN_DIM],
    ap_fixed<32, 10> ln1_weight[TOKEN_DIM],
    ap_fixed<32, 10> ln1_bias[TOKEN_DIM],
    ap_uint<1> ln1_a_sign[TOKEN_DIM],

        ap_int<72> q_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> k_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> v_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> proj_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],

        hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_rpe_glb[H][H],
    hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_rpe_glb[W][W],
    hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_rpe_win[H_WINDOW][H_WINDOW],
    hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_rpe_win[W_WINDOW][W_WINDOW],

        ap_int<72> mlp1_weight[ceildiv((TOKEN_DIM * (4 * TOKEN_DIM)), MLP_DSP)][ceildiv(MLP_DSP, 9)],
    ap_int<72> mlp2_weight[ceildiv(((4 * TOKEN_DIM) * TOKEN_DIM), MLP_DSP)][ceildiv(MLP_DSP, 9)],

        ap_uint<4> ln2_in_scale_mask[TOKEN_DIM],
    ap_fixed<32, 10> ln2_weight[TOKEN_DIM],
    ap_fixed<32, 10> ln2_bias[TOKEN_DIM],
    ap_uint<1> ln2_a_sign[TOKEN_DIM],

    // last_attn_map
    int8_t last_attn_map[LAST_N_NUM])
{
    const int WEIGHT_BITWIDTH_72 = 72;

            load_1d_array_from_stream<TOKEN_DIM, ap_uint<4>, AXIS_DATA_WIDTH>(weight_stream, ln1_in_scale_mask);
    load_1d_array_from_stream<TOKEN_DIM, ap_fixed<32, 10>, AXIS_DATA_WIDTH>(weight_stream, ln1_weight);
    load_1d_array_from_stream<TOKEN_DIM, ap_fixed<32, 10>, AXIS_DATA_WIDTH>(weight_stream, ln1_bias);
    load_1d_array_from_stream<TOKEN_DIM, ap_uint<1>, AXIS_DATA_WIDTH>(weight_stream, ln1_a_sign);

        const int proj_WEIGHT_ROWS = ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP);
    const int proj_WEIGHT_COLS = ceildiv(QKV_PROJ_DSP, 9);
    load_weights_from_stream<AXIS_DATA_WIDTH, proj_WEIGHT_ROWS, proj_WEIGHT_COLS, WEIGHT_BITWIDTH_72>(weight_stream, q_weight);
    load_weights_from_stream<AXIS_DATA_WIDTH, proj_WEIGHT_ROWS, proj_WEIGHT_COLS, WEIGHT_BITWIDTH_72>(weight_stream, k_weight);
    load_weights_from_stream<AXIS_DATA_WIDTH, proj_WEIGHT_ROWS, proj_WEIGHT_COLS, WEIGHT_BITWIDTH_72>(weight_stream, v_weight);
    load_weights_from_stream<AXIS_DATA_WIDTH, proj_WEIGHT_ROWS, proj_WEIGHT_COLS, WEIGHT_BITWIDTH_72>(weight_stream, proj_weight);

    // =======================================================================
        // =======================================================================
    const int RELATIVE_ARRAY_SIZE = ceildiv(HEAD_DIM, 9);
    const int RPE_ELEMENT_BITS = RELATIVE_ARRAY_SIZE * 72;
    const int WORDS_PER_RPE_ELEMENT = ceildiv(RPE_ELEMENT_BITS, AXIS_DATA_WIDTH);

    LOAD_Y_RPE_GLB:
    for (int i = 0; i < H; ++i)
    {
        for (int j = 0; j < H; ++j)
        {
            ap_uint<RPE_ELEMENT_BITS> buffer = 0;
                        for (int k = 0; k < WORDS_PER_RPE_ELEMENT; ++k)
            {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
                ap_axiu<AXIS_DATA_WIDTH, 0, 0, 0> axi_word = weight_stream.read();
                buffer(k * AXIS_DATA_WIDTH + AXIS_DATA_WIDTH - 1, k * AXIS_DATA_WIDTH) = axi_word.data;
            }

                                    for (int v = 0; v < RELATIVE_ARRAY_SIZE; ++v)
            {
#pragma HLS UNROLL
                                y_rpe_glb[i][j][v] = buffer.range(v * 72 + 71, v * 72);
            }
        }
    }

    LOAD_X_RPE_GLB:
    for (int i = 0; i < W; ++i)
    {
        for (int j = 0; j < W; ++j)
        {
            ap_uint<RPE_ELEMENT_BITS> buffer = 0;
            for (int k = 0; k < WORDS_PER_RPE_ELEMENT; ++k)
            {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
                ap_axiu<AXIS_DATA_WIDTH, 0, 0, 0> axi_word = weight_stream.read();
                buffer(k * AXIS_DATA_WIDTH + AXIS_DATA_WIDTH - 1, k * AXIS_DATA_WIDTH) = axi_word.data;
            }
            for (int v = 0; v < RELATIVE_ARRAY_SIZE; ++v)
            {
#pragma HLS UNROLL
                x_rpe_glb[i][j][v] = buffer.range(v * 72 + 71, v * 72);
            }
        }
    }

    LOAD_Y_RPE_WIN:
    for (int i = 0; i < H_WINDOW; ++i)
    {
        for (int j = 0; j < H_WINDOW; ++j)
        {
            ap_uint<RPE_ELEMENT_BITS> buffer = 0;
            for (int k = 0; k < WORDS_PER_RPE_ELEMENT; ++k)
            {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
                ap_axiu<AXIS_DATA_WIDTH, 0, 0, 0> axi_word = weight_stream.read();
                buffer(k * AXIS_DATA_WIDTH + AXIS_DATA_WIDTH - 1, k * AXIS_DATA_WIDTH) = axi_word.data;
            }
            for (int v = 0; v < RELATIVE_ARRAY_SIZE; ++v)
            {
#pragma HLS UNROLL
                y_rpe_win[i][j][v] = buffer.range(v * 72 + 71, v * 72);
            }
        }
    }

    LOAD_X_RPE_WIN:
    for (int i = 0; i < W_WINDOW; ++i)
    {
        for (int j = 0; j < W_WINDOW; ++j)
        {
            ap_uint<RPE_ELEMENT_BITS> buffer = 0;
            for (int k = 0; k < WORDS_PER_RPE_ELEMENT; ++k)
            {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN
                ap_axiu<AXIS_DATA_WIDTH, 0, 0, 0> axi_word = weight_stream.read();
                buffer(k * AXIS_DATA_WIDTH + AXIS_DATA_WIDTH - 1, k * AXIS_DATA_WIDTH) = axi_word.data;
            }
            for (int v = 0; v < RELATIVE_ARRAY_SIZE; ++v)
            {
#pragma HLS UNROLL
                x_rpe_win[i][j][v] = buffer.range(v * 72 + 71, v * 72);
            }
        }
    }

            const int mlp1_WEIGHT_ROWS = ceildiv((TOKEN_DIM * (4 * TOKEN_DIM)), MLP_DSP);
    const int mlp1_WEIGHT_COLS = ceildiv(MLP_DSP, 9);
    load_weights_from_stream<AXIS_DATA_WIDTH, mlp1_WEIGHT_ROWS, mlp1_WEIGHT_COLS, WEIGHT_BITWIDTH_72>(weight_stream, mlp1_weight);

    const int mlp2_WEIGHT_ROWS = ceildiv(((4 * TOKEN_DIM) * TOKEN_DIM), MLP_DSP);
    const int mlp2_WEIGHT_COLS = ceildiv(MLP_DSP, 9);
    load_weights_from_stream<AXIS_DATA_WIDTH, mlp2_WEIGHT_ROWS, mlp2_WEIGHT_COLS, WEIGHT_BITWIDTH_72>(weight_stream, mlp2_weight);

        load_1d_array_from_stream<TOKEN_DIM, ap_uint<4>, AXIS_DATA_WIDTH>(weight_stream, ln2_in_scale_mask);
    load_1d_array_from_stream<TOKEN_DIM, ap_fixed<32, 10>, AXIS_DATA_WIDTH>(weight_stream, ln2_weight);
    load_1d_array_from_stream<TOKEN_DIM, ap_fixed<32, 10>, AXIS_DATA_WIDTH>(weight_stream, ln2_bias);
    load_1d_array_from_stream<TOKEN_DIM, ap_uint<1>, AXIS_DATA_WIDTH>(weight_stream, ln2_a_sign);

        load_1d_array_from_stream<LAST_N_NUM, int8_t, AXIS_DATA_WIDTH>(weight_stream, last_attn_map);
}

void vitdet_dataflow(
        const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_rpe_glb[H][H],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_rpe_glb[W][W],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_rpe_win[H_WINDOW][H_WINDOW],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_rpe_win[W_WINDOW][W_WINDOW],
    const int keep_indices_onchip[N_NUM],
    const ap_uint<4> ln1_in_scale_mask[TOKEN_DIM],
    const ap_fixed<32, 10> ln1_weight[TOKEN_DIM],
    const ap_fixed<32, 10> ln1_bias[TOKEN_DIM],
    const ap_uint<1> ln1_a_sign[TOKEN_DIM],
    const ap_uint<4> ln2_in_scale_mask[TOKEN_DIM],
    const ap_fixed<32, 10> ln2_weight[TOKEN_DIM],
    const ap_fixed<32, 10> ln2_bias[TOKEN_DIM],
    const ap_uint<1> ln2_a_sign[TOKEN_DIM],
    ap_int<72> q_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> k_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> v_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> proj_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> mlp1_weight[ceildiv((TOKEN_DIM * (4 * TOKEN_DIM)), MLP_DSP)][ceildiv(MLP_DSP, 9)],
    ap_int<72> mlp2_weight[ceildiv(((4 * TOKEN_DIM) * TOKEN_DIM), MLP_DSP)][ceildiv(MLP_DSP, 9)],

        hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
    hls::stream<parallel_t> block_out_stream1[2],
    hls::stream<parallel_t> block_out_stream2[2])
{
#pragma HLS DATAFLOW

        const float ln1_out_scale = 0.1;
    const float ln1_in_scale_base = 0.2;
    const ap_fixed<32, 10> qkv_proj_overall_scale = 0.1231;
    const ap_fixed<32, 10> post_attn_add_scale = 0.5;
    const int loop_count = ceildiv(N_NUM, 2) * 2;
    const int attn_score_loop_count = loop_count;

        const float q_scale_win = 0.125;
    const float k_scale_win = 0.125;
    const float out_scale_win = 1.0;
    const float attn_scale_win = 1.0 / 8.0; // 1.0f / sqrt(D_HEAD)
    const float S_qkt_win = 0.5;
    const float S_bias_win = 0.5;
    const float v_scale_win = 0.125;

        const float q_scale_global = 0.125;
    const float k_scale_global = 0.125;
    const float out_scale_global = 1.0;
    const float attn_scale_global = 1.0 / 8.0; // 1.0f / sqrt(D_HEAD)
    const float S_qkt_global = 0.5;
    const float S_bias_global = 0.5;
    const float v_scale_global = 0.125;

    // =======================================================================
        // =======================================================================
    hls::stream<parallel_t> ln1_in_stream1[2], ln1_in_stream2[2];
    hls::stream<parallel_t> shortcut2_stream1[2], shortcut2_stream2[2];
    hls::stream<parallel_t> shortcut1_stream1[2], shortcut1_stream2[2];
#pragma HLS STREAM variable = ln1_in_stream1 depth = 4
#pragma HLS STREAM variable = ln1_in_stream2 depth = 4
#pragma HLS STREAM variable = shortcut1_stream1 depth = 4
#pragma HLS STREAM variable = shortcut1_stream2 depth = 4

    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_p1_p2_1[2], ln1_p1_p2_2[2], ln1_p1_p2_3[2], ln1_p1_p2_4[2];
#pragma HLS STREAM variable = ln1_p1_p2_1 depth = 4
#pragma HLS STREAM variable = ln1_p1_p2_2 depth = 4
#pragma HLS STREAM variable = ln1_p1_p2_3 depth = 4
#pragma HLS STREAM variable = ln1_p1_p2_4 depth = 4
    hls::stream<ap_fixed<32, 10>> ln1_p1_p2_A[2], ln1_p1_p2_B[2];
#pragma HLS STREAM variable = ln1_p1_p2_A depth = 4
#pragma HLS STREAM variable = ln1_p1_p2_B depth = 4

    hls::stream<parallel_t> ln1_out_stream1[2], ln1_out_stream2[2];
#pragma HLS STREAM variable = ln1_out_stream1 depth = 4
#pragma HLS STREAM variable = ln1_out_stream2 depth = 4

    shortcut_2out<loop_count>(input_stream1[0], input_stream2[0], ln1_in_stream1[0], ln1_in_stream2[0], shortcut1_stream1[0], shortcut1_stream2[0]);
    shortcut_2out<loop_count>(input_stream1[1], input_stream2[1], ln1_in_stream1[1], ln1_in_stream2[1], shortcut1_stream1[1], shortcut1_stream2[1]);

    LN_pass1(ln1_in_stream1, ln1_in_stream2, ln1_p1_p2_1, ln1_p1_p2_2, ln1_p1_p2_3, ln1_p1_p2_4, ln1_p1_p2_A, ln1_p1_p2_B, ln1_out_scale, ln1_in_scale_mask, ln1_in_scale_base);
    LN_pass2(ln1_p1_p2_1, ln1_p1_p2_2, ln1_p1_p2_3, ln1_p1_p2_4, ln1_out_stream1, ln1_out_stream2, ln1_p1_p2_A, ln1_p1_p2_B, ln1_weight, ln1_bias, ln1_a_sign);

    // =======================================================================
    // II. QKV Projection
    // =======================================================================
    hls::stream<parallel_t> q_in_stream1[2], k_in_stream1[2], v_in_stream1[2];
    hls::stream<parallel_t> q_in_stream2[2], k_in_stream2[2], v_in_stream2[2];
#pragma HLS STREAM variable = q_in_stream1 depth = 4
#pragma HLS STREAM variable = k_in_stream1 depth = 4
#pragma HLS STREAM variable = v_in_stream1 depth = 4
#pragma HLS STREAM variable = q_in_stream2 depth = 4
#pragma HLS STREAM variable = k_in_stream2 depth = 4
#pragma HLS STREAM variable = v_in_stream2 depth = 4

    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> q_p1_p2_stream[2], k_p1_p2_stream[2], v_p1_p2_stream[2];
#pragma HLS STREAM variable = q_p1_p2_stream depth = 4
#pragma HLS STREAM variable = k_p1_p2_stream depth = 4
#pragma HLS STREAM variable = v_p1_p2_stream depth = 4

    hls::stream<parallel_t> q_proj_out1[2], q_proj_out2[2];
    hls::stream<parallel_t> k_proj_out1[2], k_proj_out2[2];
    hls::stream<parallel_t> v_proj_out1[2], v_proj_out2[2];
#pragma HLS STREAM variable = q_proj_out1 depth = 4
#pragma HLS STREAM variable = q_proj_out2 depth = 4
#pragma HLS STREAM variable = k_proj_out1 depth = 4
#pragma HLS STREAM variable = k_proj_out2 depth = 4
#pragma HLS STREAM variable = v_proj_out1 depth = 4
#pragma HLS STREAM variable = v_proj_out2 depth = 4

    shortcut_qkv<loop_count>(ln1_out_stream1[0], ln1_out_stream2[0], q_in_stream1[0], q_in_stream2[0], k_in_stream1[0], k_in_stream2[0], v_in_stream1[0], v_in_stream2[0]);
    shortcut_qkv<loop_count>(ln1_out_stream1[1], ln1_out_stream2[1], q_in_stream1[1], q_in_stream2[1], k_in_stream1[1], k_in_stream2[1], v_in_stream1[1], v_in_stream2[1]);

    qkv_proj_pass1_v8(q_weight, q_in_stream1, q_in_stream2, q_p1_p2_stream);
    qkv_proj_pass2_v5(q_p1_p2_stream, q_proj_out1, q_proj_out2, qkv_proj_overall_scale);
    qkv_proj_pass1_v8(k_weight, k_in_stream1, k_in_stream2, k_p1_p2_stream);
    qkv_proj_pass2_v5(k_p1_p2_stream, k_proj_out1, k_proj_out2, qkv_proj_overall_scale);
    qkv_proj_pass1_v8(v_weight, v_in_stream1, v_in_stream2, v_p1_p2_stream);
    qkv_proj_pass2_v5(v_p1_p2_stream, v_proj_out1, v_proj_out2, qkv_proj_overall_scale);

    // =======================================================================
    // III. Attention Block (Conditional Implementation)
    // =======================================================================
    hls::stream<parallel_t> attn_result_stream1[2], attn_result_stream2[2];
#pragma HLS STREAM variable = attn_result_stream1 depth = 4
#pragma HLS STREAM variable = attn_result_stream2 depth = 4

#if IS_WINDOW_BLOCK
        hls::stream<parallel_t> q_for_qkt1[2], q_for_qkt2[2];
    hls::stream<parallel_t> q_for_rpe1[2], q_for_rpe2[2];
#pragma HLS STREAM variable = q_for_qkt1 depth = 4
#pragma HLS STREAM variable = q_for_qkt2 depth = 4
#pragma HLS STREAM variable = q_for_rpe1 depth = 4
#pragma HLS STREAM variable = q_for_rpe2 depth = 4

    hls::stream<hls::vector<int32_t, NUM_HEADS>> qkt_p1_out;
    hls::stream<hls::vector<int8_t, NUM_HEADS>> qkt_p2_out;
#pragma HLS STREAM variable = qkt_p1_out depth = 4
#pragma HLS STREAM variable = qkt_p2_out depth = 4

    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_p1_out, row_max_stream;
#pragma HLS STREAM variable = softmax_p1_out depth = 4
#pragma HLS STREAM variable = row_max_stream depth = 4

    hls::stream<hls::vector<softmax_t, NUM_HEADS>> exp_sum_inv_stream, exp_x_stream;
#pragma HLS STREAM variable = exp_sum_inv_stream depth = 4
#pragma HLS STREAM variable = exp_x_stream depth = 4

    hls::stream<hls::vector<uint8_t, NUM_HEADS>> softmax_out_stream;
#pragma HLS STREAM variable = softmax_out_stream depth = 4

    hls::stream<parallel_t> matmul_v_out1[2], matmul_v_out2[2];
#pragma HLS STREAM variable = matmul_v_out1 depth = 4
#pragma HLS STREAM variable = matmul_v_out2 depth = 4

    shortcut_2out<loop_count>(q_proj_out1[0], q_proj_out2[0], q_for_qkt1[0], q_for_qkt2[0], q_for_rpe1[0], q_for_rpe2[0]);
    shortcut_2out<loop_count>(q_proj_out1[1], q_proj_out2[1], q_for_qkt1[1], q_for_qkt2[1], q_for_rpe1[1], q_for_rpe2[1]);

    Q_Kt_window_pass1(q_for_qkt1[0], q_for_qkt2[0], k_proj_out1[0], k_proj_out2[0], qkt_p1_out);
    Q_Kt_window_pass2(q_scale_win, k_scale_win, out_scale_win, attn_scale_win, qkt_p1_out, qkt_p2_out);

    pad_stream_sink<loop_count>(q_for_qkt1[1], q_for_qkt2[1]);
    pad_stream_sink<loop_count>(k_proj_out1[1], k_proj_out2[1]);
    pad_stream_sink<loop_count>(q_for_rpe1[0], q_for_rpe2[0]);
    pad_stream_sink<loop_count>(q_for_rpe1[1], q_for_rpe2[1]);
    softmax_pass1_window(qkt_p2_out, softmax_p1_out, row_max_stream);
    softmax_pass2_window(softmax_p1_out, row_max_stream, exp_sum_inv_stream, exp_x_stream);
    softmax_pass3_window(exp_x_stream, exp_sum_inv_stream, softmax_out_stream);

    matmul_v_window(softmax_out_stream, v_proj_out1[0], v_proj_out2[0], matmul_v_out1[0], matmul_v_out2[0], v_scale_win, out_scale_win);
    pad_stream_sink<loop_count>(v_proj_out1[1], v_proj_out2[1]);
    shortcut_nosense<loop_count>(matmul_v_out1[0], matmul_v_out2[0], attn_result_stream1[0], attn_result_stream2[0]);
    // shortcut_2out<loop_count>(matmul_v_out1[0], matmul_v_out2[0], attn_result_stream1[0], attn_result_stream2[0], shortcut2_stream1[0], shortcut2_stream2[0]);
    pad_stream_producer<loop_count>(attn_result_stream1[1], attn_result_stream2[1]);
    // pad_stream_producer<loop_count>(shortcut2_stream1[1], shortcut2_stream2[1]);

#else
    // =======================================================================
        // =======================================================================

        // ...

            hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_N>> qkt_nxn_p1_out[2];
    hls::stream<hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_N>> qkt_nxn_p2_out[2];
    hls::stream<hls::vector<int, NUM_HEADS>> rpe_x_bias, rpe_y_bias;
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_nxn_p1_in[2], softmax_nxn_p1_out[2], row_max_n[2];
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_n[2];
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_n[2];
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_n[2];
    // --- pragma for NxN streams ---
#pragma HLS STREAM variable = qkt_nxn_p1_out depth = 4
#pragma HLS STREAM variable = qkt_nxn_p2_out depth = 4
#pragma HLS STREAM variable = rpe_x_bias depth = 4
#pragma HLS STREAM variable = rpe_y_bias depth = 4
#pragma HLS STREAM variable = softmax_nxn_p1_in depth = 4
#pragma HLS STREAM variable = softmax_nxn_p1_out depth = 4
#pragma HLS STREAM variable = row_max_n depth = 4
#pragma HLS STREAM variable = exp_sum_inv_n depth = 4
#pragma HLS STREAM variable = exp_x_n depth = 4
#pragma HLS STREAM variable = qlog_out_n depth = 4

    #if (ATTN_K_NUM_R_FOR_PREPROC > 0)
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_R>> qkt_nxr_p1_out[2];
    hls::stream<hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_R>> qkt_nxr_p2_out[2];
    hls::stream<hls::vector<int, NUM_HEADS>> rpe_x_bias_for_nxn, rpe_y_bias_for_nxn;
    hls::stream<hls::vector<int, NUM_HEADS>> rpe_x_bias_for_nxr, rpe_y_bias_for_nxr;
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_nxr_p1_in[2], softmax_nxr_p1_out[2], row_max_r[2];
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_r[2];
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_r[2];
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_r[2];
    // --- pragma for NxR streams ---
#pragma HLS STREAM variable = qkt_nxr_p1_out depth = 4
#pragma HLS STREAM variable = qkt_nxr_p2_out depth = 4
#pragma HLS STREAM variable = rpe_x_bias_for_nxn depth = 4
#pragma HLS STREAM variable = rpe_y_bias_for_nxn depth = 4
#pragma HLS STREAM variable = rpe_x_bias_for_nxr depth = 4
#pragma HLS STREAM variable = rpe_y_bias_for_nxr depth = 4
#pragma HLS STREAM variable = softmax_nxr_p1_in depth = 4
#pragma HLS STREAM variable = softmax_nxr_p1_out depth = 4
#pragma HLS STREAM variable = row_max_r depth = 4
#pragma HLS STREAM variable = exp_sum_inv_r depth = 4
#pragma HLS STREAM variable = exp_x_r depth = 4
#pragma HLS STREAM variable = qlog_out_r depth = 4
#endif

    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_global1[2], row_max_global2[2];
#pragma HLS STREAM variable = row_max_global1 depth = 4
#pragma HLS STREAM variable = row_max_global2 depth = 4
    hls::stream<parallel_t> matmul_v_out1[2], matmul_v_out2[2];
#pragma HLS STREAM variable = matmul_v_out1 depth = 4
#pragma HLS STREAM variable = matmul_v_out2 depth = 4

                hls::stream<parallel_t> q_for_qkt1[2], q_for_qkt2[2];
    hls::stream<parallel_t> q_for_rpe1[2], q_for_rpe2[2];
#pragma HLS STREAM variable = q_for_qkt1 depth = 4
#pragma HLS STREAM variable = q_for_qkt2 depth = 4
#pragma HLS STREAM variable = q_for_rpe1 depth = 4
#pragma HLS STREAM variable = q_for_rpe2 depth = 4

    shortcut_2out<loop_count>(q_proj_out1[0], q_proj_out2[0], q_for_qkt1[0], q_for_qkt2[0], q_for_rpe1[0], q_for_rpe2[0]);
    shortcut_2out<loop_count>(q_proj_out1[1], q_proj_out2[1], q_for_qkt1[1], q_for_qkt2[1], q_for_rpe1[1], q_for_rpe2[1]);

#if (ATTN_K_NUM_R_FOR_PREPROC > 0)
            hls::stream<parallel_t> k_for_nxn1[2], k_for_nxn2[2];
    hls::stream<parallel_t> k_for_nxr1[2], k_for_nxr2[2];
#pragma HLS STREAM variable = k_for_nxn1 depth = 4
#pragma HLS STREAM variable = k_for_nxn2 depth = 4
#pragma HLS STREAM variable = k_for_nxr1 depth = 4
#pragma HLS STREAM variable = k_for_nxr2 depth = 4
    shortcut_2out<loop_count>(k_proj_out1[0], k_proj_out2[0], k_for_nxn1[0], k_for_nxn2[0], k_for_nxr1[0], k_for_nxr2[0]);
    shortcut_2out<loop_count>(k_proj_out1[1], k_proj_out2[1], k_for_nxn1[1], k_for_nxn2[1], k_for_nxr1[1], k_for_nxr2[1]);

        hls::stream<parallel_t> q_for_nxn1[2], q_for_nxn2[2];
    hls::stream<parallel_t> q_for_nxr1[2], q_for_nxr2[2];
#pragma HLS STREAM variable = q_for_nxn1 depth = 4
#pragma HLS STREAM variable = q_for_nxn2 depth = 4
#pragma HLS STREAM variable = q_for_nxr1 depth = 4
#pragma HLS STREAM variable = q_for_nxr2 depth = 4

    shortcut_2out<loop_count>(q_for_qkt1[0], q_for_qkt2[0], q_for_nxn1[0], q_for_nxn2[0], q_for_nxr1[0], q_for_nxr2[0]);
    shortcut_2out<loop_count>(q_for_qkt1[1], q_for_qkt2[1], q_for_nxn1[1], q_for_nxn2[1], q_for_nxr1[1], q_for_nxr2[1]);

            Q_Kt_nxn_pass1_v5(q_for_nxn1, q_for_nxn2, k_for_nxn1, k_for_nxn2, qkt_nxn_p1_out);
    Q_Kt_nxn_pass2_v5(q_scale_global, k_scale_global, out_scale_global, attn_scale_global, qkt_nxn_p1_out, qkt_nxn_p2_out);

    Q_Kt_nxr_pass1_v5(q_for_nxr1, q_for_nxr2, k_for_nxr1, k_for_nxr2, qkt_nxr_p1_out);
    Q_Kt_nxr_pass2_v5(q_scale_global, k_scale_global, out_scale_global, attn_scale_global, qkt_nxr_p1_out, qkt_nxr_p2_out);

#else // ATTN_K_NUM_R == 0
            Q_Kt_nxn_pass1_v5(q_for_qkt1, q_for_qkt2, k_proj_out1, k_proj_out2, qkt_nxn_p1_out);
    Q_Kt_nxn_pass2_v5(q_scale_global, k_scale_global, out_scale_global, attn_scale_global, qkt_nxn_p1_out, qkt_nxn_p2_out);
#endif
    // 6. Relative Position Embedding

    relative_position_embedding_pass1(q_for_rpe1[0], q_for_rpe2[0], keep_indices_onchip, y_rpe_glb, x_rpe_glb, rpe_x_bias, rpe_y_bias);
    pad_stream_sink<loop_count>(q_for_rpe1[1], q_for_rpe2[1]);

#if (ATTN_K_NUM_R_FOR_PREPROC > 0)

    relative_position_embedding_add_global<attn_score_loop_count>(qkt_nxn_p2_out[0], rpe_x_bias, rpe_y_bias, softmax_nxn_p1_in[0], S_qkt_global, S_bias_global);
        passthrough_unpacker<N_NUM, NUM_HEADS * ATTN_K_NUM_R, NUM_HEADS>(qkt_nxr_p2_out[0], softmax_nxr_p1_in[0]);

    pad_stream_sink<N_NUM / ATTN_K_NUM_N>(qkt_nxn_p2_out[1]);
    pad_stream_sink<N_NUM / ATTN_K_NUM_R>(qkt_nxr_p2_out[1]);
    pad_stream_producer<attn_score_loop_count>(softmax_nxn_p1_in[1]);
    pad_stream_producer<attn_score_loop_count>(softmax_nxr_p1_in[1]);

    softmax_pass1_nxn_v3(softmax_nxn_p1_in, softmax_nxn_p1_out, row_max_n);
    softmax_pass1_nxr_v3(softmax_nxr_p1_in, softmax_nxr_p1_out, row_max_r);

    softmax_merge_max(row_max_n, row_max_r, row_max_global1, row_max_global2);

    softmax_pass2_nxn(softmax_nxn_p1_out, row_max_global1, exp_sum_inv_n, exp_x_n);
    softmax_pass2_nxr(softmax_nxr_p1_out, row_max_global2, exp_sum_inv_r, exp_x_r);
    softmax_pass3_nxn(exp_x_n, exp_sum_inv_n, qlog_out_n);
    softmax_pass3_nxr(exp_x_r, exp_sum_inv_r, qlog_out_r);

    matmul_v(qlog_out_n, qlog_out_r, v_proj_out1, v_proj_out2, matmul_v_out1, matmul_v_out2, v_scale_global, out_scale_global);

#else // ATTN_K_NUM_R == 0
        relative_position_embedding_add_global<attn_score_loop_count>(qkt_nxn_p2_out[0], rpe_x_bias, rpe_y_bias, softmax_nxn_p1_in[0], S_qkt_global, S_bias_global);
    pad_stream_sink<N_NUM / ATTN_K_NUM_N>(qkt_nxn_p2_out[1]);
    pad_stream_producer<attn_score_loop_count>(softmax_nxn_p1_in[1]);

    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_r_pad[2];
#pragma HLS STREAM variable = qlog_out_r_pad depth = 4

    softmax_pass1_nxn_v3(softmax_nxn_p1_in, softmax_nxn_p1_out, row_max_n);
    softmax_pass2_nxn(softmax_nxn_p1_out, row_max_n, exp_sum_inv_n, exp_x_n);
    softmax_pass3_nxn(exp_x_n, exp_sum_inv_n, qlog_out_n);

    pad_stream_producer<attn_score_loop_count>(qlog_out_r_pad[0]);
    pad_stream_producer<attn_score_loop_count>(qlog_out_r_pad[1]);

    matmul_v(qlog_out_n, qlog_out_r_pad, v_proj_out1, v_proj_out2, matmul_v_out1, matmul_v_out2, v_scale_global, out_scale_global);
#endif

    shortcut_nosense<loop_count>(matmul_v_out1[0], matmul_v_out2[0], attn_result_stream1[0], attn_result_stream2[0]);
    shortcut_nosense<loop_count>(matmul_v_out1[1], matmul_v_out2[1], attn_result_stream1[1], attn_result_stream2[1]);
#endif
    // =======================================================================
    // IV. Post-Attention Projection and Shortcut 1 Addition
    // =======================================================================
    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> proj_p1_p2_stream[2];
#pragma HLS STREAM variable = proj_p1_p2_stream depth = 4
    hls::stream<parallel_t> proj_out1[2], proj_out2[2];
#pragma HLS STREAM variable = proj_out1 depth = 4
#pragma HLS STREAM variable = proj_out2 depth = 4

    hls::stream<parallel_t> add1_out1[2], add1_out2[2];
#pragma HLS STREAM variable = add1_out1 depth = 4
#pragma HLS STREAM variable = add1_out2 depth = 4

    qkv_proj_pass1_v8(proj_weight, attn_result_stream1, attn_result_stream2, proj_p1_p2_stream);
    qkv_proj_pass2_v5(proj_p1_p2_stream, proj_out1, proj_out2, qkv_proj_overall_scale);

    add_shortcut_rescale<loop_count>(proj_out1[0], proj_out2[0], shortcut1_stream1[0], shortcut1_stream2[0], add1_out1[0], add1_out2[0], post_attn_add_scale);
    add_shortcut_rescale<loop_count>(proj_out1[1], proj_out2[1], shortcut1_stream1[1], shortcut1_stream2[1], add1_out1[1], add1_out2[1], post_attn_add_scale);

    // =======================================================================
    // V. MLP Block and Shortcut 2 Addition
    // =======================================================================

        const ap_fixed<16, 4> mlp2_overall_scale = 0.8;
    const ap_fixed<32, 10> scale_gelu_output = 0.2;
    const ap_fixed<32, 10> scale_gelu_input = 0.3;
    const ap_fixed<32, 10> post_mlp_add_scale = 0.6;

    
    hls::stream<parallel_t> ln2_in1[2], ln2_in2[2];
#pragma HLS STREAM variable = ln2_in1 depth = 4
#pragma HLS STREAM variable = ln2_in2 depth = 4
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln2_p1_p2_1[2], ln2_p1_p2_2[2], ln2_p1_p2_3[2], ln2_p1_p2_4[2];
#pragma HLS STREAM variable = ln2_p1_p2_1 depth = 4
#pragma HLS STREAM variable = ln2_p1_p2_2 depth = 4
#pragma HLS STREAM variable = ln2_p1_p2_3 depth = 4
#pragma HLS STREAM variable = ln2_p1_p2_4 depth = 4
    hls::stream<ap_fixed<32, 10>> ln2_p1_p2_A[2], ln2_p1_p2_B[2];
#pragma HLS STREAM variable = ln2_p1_p2_A depth = 4
#pragma HLS STREAM variable = ln2_p1_p2_B depth = 4
    hls::stream<parallel_t> ln2_out1[2], ln2_out2[2];
#pragma HLS STREAM variable = ln2_out1 depth = 4
#pragma HLS STREAM variable = ln2_out2 depth = 4

    hls::stream<int> mlp1_out[2];
#pragma HLS STREAM variable = mlp1_out depth = 4

    hls::stream<int> gelu_in1, gelu_in2, gelu_in3, gelu_in4;
#pragma HLS STREAM variable = gelu_in1 depth = 4
#pragma HLS STREAM variable = gelu_in2 depth = 4
#pragma HLS STREAM variable = gelu_in3 depth = 4
#pragma HLS STREAM variable = gelu_in4 depth = 4

        hls::stream<parallel_t> mlp2_in1[2], mlp2_in2[2], mlp2_in3[2], mlp2_in4[2];
    hls::stream<parallel_t> mlp2_in5[2], mlp2_in6[2], mlp2_in7[2], mlp2_in8[2];
#pragma HLS STREAM variable = mlp2_in1 depth = 4
#pragma HLS STREAM variable = mlp2_in2 depth = 4
#pragma HLS STREAM variable = mlp2_in3 depth = 4
#pragma HLS STREAM variable = mlp2_in4 depth = 4
#pragma HLS STREAM variable = mlp2_in5 depth = 4
#pragma HLS STREAM variable = mlp2_in6 depth = 4
#pragma HLS STREAM variable = mlp2_in7 depth = 4
#pragma HLS STREAM variable = mlp2_in8 depth = 4

    hls::stream<int> mlp2_p1_out[2];
#pragma HLS STREAM variable = mlp2_p1_out depth = 4
    hls::stream<hls::vector<int, MLP1_TOKEN_NUM>> mlp2_p2_in[2];
#pragma HLS STREAM variable = mlp2_p2_in depth = 4
    hls::stream<parallel_t> mlp2_out1[2], mlp2_out2[2];
#pragma HLS STREAM variable = mlp2_out1 depth = 4
#pragma HLS STREAM variable = mlp2_out2 depth = 4

    
        shortcut_2out<loop_count>(add1_out1[0], add1_out2[0], ln2_in1[0], ln2_in2[0], shortcut2_stream1[0], shortcut2_stream2[0]);
    shortcut_2out<loop_count>(add1_out1[1], add1_out2[1], ln2_in1[1], ln2_in2[1], shortcut2_stream1[1], shortcut2_stream2[1]);

    // 15. LayerNorm 2
    LN_pass1(ln2_in1, ln2_in2, ln2_p1_p2_1, ln2_p1_p2_2, ln2_p1_p2_3, ln2_p1_p2_4, ln2_p1_p2_A, ln2_p1_p2_B, ln1_out_scale, ln2_in_scale_mask, ln1_in_scale_base);
    LN_pass2(ln2_p1_p2_1, ln2_p1_p2_2, ln2_p1_p2_3, ln2_p1_p2_4, ln2_out1, ln2_out2, ln2_p1_p2_A, ln2_p1_p2_B, ln2_weight, ln2_bias, ln2_a_sign);

    // 16. MLP1
    mlp1_pass1_v5_resource_model(mlp1_weight, ln2_out1, ln2_out2, mlp1_out);

        const int MLP1_INNER_LOOP_COUNT = ceildiv((TOKEN_DIM * 4 * TOKEN_DIM), MLP_DSP);
    const int mlp1_out_len = ceildiv(N_NUM, 2) * MLP1_INNER_LOOP_COUNT;
    split_stream<mlp1_out_len>(mlp1_out[0], gelu_in1, gelu_in2);
    split_stream<mlp1_out_len>(mlp1_out[1], gelu_in3, gelu_in4);

        gelu(gelu_in1, gelu_in2, gelu_in3, gelu_in4,
         mlp2_in1[0], mlp2_in2[0], mlp2_in3[0], mlp2_in4[0],
         mlp2_in5[0], mlp2_in6[0], mlp2_in7[0], mlp2_in8[0],
         scale_gelu_output, scale_gelu_input);

        pad_stream_producer<loop_count>(mlp2_in1[1]);
    pad_stream_producer<loop_count>(mlp2_in2[1]);
    pad_stream_producer<loop_count>(mlp2_in3[1]);
    pad_stream_producer<loop_count>(mlp2_in4[1]);
    pad_stream_producer<loop_count>(mlp2_in5[1]);
    pad_stream_producer<loop_count>(mlp2_in6[1]);
    pad_stream_producer<loop_count>(mlp2_in7[1]);
    pad_stream_producer<loop_count>(mlp2_in8[1]);

        mlp2_pass1_v5_resource_model(mlp2_weight,
                                 mlp2_in1, mlp2_in2, mlp2_in3, mlp2_in4,
                                 mlp2_in5, mlp2_in6, mlp2_in7, mlp2_in8,
                                 mlp2_p1_out);

    const int MLP2_INNER_LOOP_COUNT = ceildiv((4 * TOKEN_DIM * TOKEN_DIM), MLP_DSP);
    const int mlp2_p1_out_len = ceildiv(N_NUM, 2) * ceildiv(MLP2_INNER_LOOP_COUNT, 16) * 16;
    pack_stream_for_mlp2<mlp2_p1_out_len>(mlp2_p1_out, mlp2_p2_in);

    mlp2_pass2_v5(mlp2_p2_in, mlp2_out1, mlp2_out2, mlp2_overall_scale);

    // 19. Add Shortcut 2
    add_shortcut_rescale<loop_count>(mlp2_out1[0], mlp2_out2[0], shortcut2_stream1[0], shortcut2_stream2[0], block_out_stream1[0], block_out_stream2[0], post_mlp_add_scale);
    add_shortcut_rescale<loop_count>(mlp2_out1[1], mlp2_out2[1], shortcut2_stream1[1], shortcut2_stream2[1], block_out_stream1[1], block_out_stream2[1], post_mlp_add_scale);

} // end of vitdet_dataflow

void vitdet_dataflow_v9(
        const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_rpe_glb[H][H],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_rpe_glb[W][W],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> y_rpe_win[H_WINDOW][H_WINDOW],
    const hls::vector<ap_int<72>, ceildiv(HEAD_DIM, 9)> x_rpe_win[W_WINDOW][W_WINDOW],
    const int8_t last_attn_map[LAST_N_NUM],
    const ap_uint<4> ln1_in_scale_mask[TOKEN_DIM],
    const ap_fixed<32, 10> ln1_weight[TOKEN_DIM],
    const ap_fixed<32, 10> ln1_bias[TOKEN_DIM],
    const ap_uint<1> ln1_a_sign[TOKEN_DIM],
    const ap_uint<4> ln2_in_scale_mask[TOKEN_DIM],
    const ap_fixed<32, 10> ln2_weight[TOKEN_DIM],
    const ap_fixed<32, 10> ln2_bias[TOKEN_DIM],
    const ap_uint<1> ln2_a_sign[TOKEN_DIM],
    ap_int<72> q_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> k_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> v_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> proj_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)],
    ap_int<72> mlp1_weight[ceildiv((TOKEN_DIM * (4 * TOKEN_DIM)), MLP_DSP)][ceildiv(MLP_DSP, 9)],
    ap_int<72> mlp2_weight[ceildiv(((4 * TOKEN_DIM) * TOKEN_DIM), MLP_DSP)][ceildiv(MLP_DSP, 9)],

        hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],
    hls::stream<parallel_t> block_out_stream1[2],
    hls::stream<parallel_t> block_out_stream2[2])
{
#pragma HLS DATAFLOW

        const float ln1_out_scale = 0.1;
    const float ln1_in_scale_base = 0.2;
    const ap_fixed<32, 10> qkv_proj_overall_scale = 0.1231;
    const ap_fixed<32, 10> post_attn_add_scale = 0.5;
    const int loop_count = ceildiv(N_NUM, 2) * 2;
    const int attn_score_loop_count = loop_count;

        const float q_scale_win = 0.125;
    const float k_scale_win = 0.125;
    const float out_scale_win = 1.0;
    const float attn_scale_win = 1.0 / 8.0; // 1.0f / sqrt(D_HEAD)
    const float S_qkt_win = 0.5;
    const float S_bias_win = 0.5;
    const float v_scale_win = 0.125;

        const float q_scale_global = 0.125;
    const float k_scale_global = 0.125;
    const float out_scale_global = 1.0;
    const float attn_scale_global = 1.0 / 8.0; // 1.0f / sqrt(D_HEAD)
    const float S_qkt_global = 0.5;
    const float S_bias_global = 0.5;
    const float v_scale_global = 0.125;



    

    // =======================================================================
        // =======================================================================
    hls::stream<int8_t> s_input_data;
    #pragma HLS STREAM variable=s_input_data depth=2
    hls::stream<int> s_bucket;
    #pragma HLS STREAM variable=s_bucket depth=256
    hls::stream<int8_t> s_cache;
    #pragma HLS STREAM variable=s_cache depth=LAST_N_NUM
    hls::stream<int8_t> s_threshold;
    #pragma HLS STREAM variable=s_threshold depth=2
    hls::stream<int> s_output_indices;
    #pragma HLS STREAM variable=s_output_indices depth=2
    int keep_indices_onchip[N_NUM];
        load_input_to_stream(last_attn_map, s_input_data);

        pass1_histogram(s_input_data, s_bucket, s_cache);

        pass2_threshold(s_bucket, s_threshold);

        pass3_filter(s_threshold, s_cache, s_output_indices);

        store_stream_to_output(s_output_indices, keep_indices_onchip);



    // =======================================================================
        // =======================================================================
    hls::stream<parallel_t> ln1_in_stream1[2], ln1_in_stream2[2];
    hls::stream<parallel_t> shortcut2_stream1[2], shortcut2_stream2[2];
    hls::stream<parallel_t> shortcut1_stream1[2], shortcut1_stream2[2];
#pragma HLS STREAM variable = ln1_in_stream1 depth = 4
#pragma HLS STREAM variable = ln1_in_stream2 depth = 4
#pragma HLS STREAM variable = shortcut1_stream1 depth = 4
#pragma HLS STREAM variable = shortcut1_stream2 depth = 4

    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln1_p1_p2_1[2], ln1_p1_p2_2[2], ln1_p1_p2_3[2], ln1_p1_p2_4[2];
#pragma HLS STREAM variable = ln1_p1_p2_1 depth = 4
#pragma HLS STREAM variable = ln1_p1_p2_2 depth = 4
#pragma HLS STREAM variable = ln1_p1_p2_3 depth = 4
#pragma HLS STREAM variable = ln1_p1_p2_4 depth = 4
    hls::stream<ap_fixed<32, 10>> ln1_p1_p2_A[2], ln1_p1_p2_B[2];
#pragma HLS STREAM variable = ln1_p1_p2_A depth = 4
#pragma HLS STREAM variable = ln1_p1_p2_B depth = 4

    hls::stream<parallel_t> ln1_out_stream1[2], ln1_out_stream2[2];
#pragma HLS STREAM variable = ln1_out_stream1 depth = 4
#pragma HLS STREAM variable = ln1_out_stream2 depth = 4

    shortcut_2out<loop_count>(input_stream1[0], input_stream2[0], ln1_in_stream1[0], ln1_in_stream2[0], shortcut1_stream1[0], shortcut1_stream2[0]);
    shortcut_2out<loop_count>(input_stream1[1], input_stream2[1], ln1_in_stream1[1], ln1_in_stream2[1], shortcut1_stream1[1], shortcut1_stream2[1]);

    LN_pass1(ln1_in_stream1, ln1_in_stream2, ln1_p1_p2_1, ln1_p1_p2_2, ln1_p1_p2_3, ln1_p1_p2_4, ln1_p1_p2_A, ln1_p1_p2_B, ln1_out_scale, ln1_in_scale_mask, ln1_in_scale_base);
    LN_pass2(ln1_p1_p2_1, ln1_p1_p2_2, ln1_p1_p2_3, ln1_p1_p2_4, ln1_out_stream1, ln1_out_stream2, ln1_p1_p2_A, ln1_p1_p2_B, ln1_weight, ln1_bias, ln1_a_sign);

    // =======================================================================
    // II. QKV Projection
    // =======================================================================
    hls::stream<parallel_t> q_in_stream1[2], k_in_stream1[2], v_in_stream1[2];
    hls::stream<parallel_t> q_in_stream2[2], k_in_stream2[2], v_in_stream2[2];
#pragma HLS STREAM variable = q_in_stream1 depth = 4
#pragma HLS STREAM variable = k_in_stream1 depth = 4
#pragma HLS STREAM variable = v_in_stream1 depth = 4
#pragma HLS STREAM variable = q_in_stream2 depth = 4
#pragma HLS STREAM variable = k_in_stream2 depth = 4
#pragma HLS STREAM variable = v_in_stream2 depth = 4

    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> q_p1_p2_stream[2], k_p1_p2_stream[2], v_p1_p2_stream[2];
#pragma HLS STREAM variable = q_p1_p2_stream depth = 4
#pragma HLS STREAM variable = k_p1_p2_stream depth = 4
#pragma HLS STREAM variable = v_p1_p2_stream depth = 4

    hls::stream<parallel_t> q_proj_out1[2], q_proj_out2[2];
    hls::stream<parallel_t> k_proj_out1[2], k_proj_out2[2];
    hls::stream<parallel_t> v_proj_out1[2], v_proj_out2[2];
#pragma HLS STREAM variable = q_proj_out1 depth = 4
#pragma HLS STREAM variable = q_proj_out2 depth = 4
#pragma HLS STREAM variable = k_proj_out1 depth = 4
#pragma HLS STREAM variable = k_proj_out2 depth = 4
#pragma HLS STREAM variable = v_proj_out1 depth = 4
#pragma HLS STREAM variable = v_proj_out2 depth = 4

    shortcut_qkv<loop_count>(ln1_out_stream1[0], ln1_out_stream2[0], q_in_stream1[0], q_in_stream2[0], k_in_stream1[0], k_in_stream2[0], v_in_stream1[0], v_in_stream2[0]);
    shortcut_qkv<loop_count>(ln1_out_stream1[1], ln1_out_stream2[1], q_in_stream1[1], q_in_stream2[1], k_in_stream1[1], k_in_stream2[1], v_in_stream1[1], v_in_stream2[1]);

    qkv_proj_pass1_v9(q_weight, q_in_stream1, q_in_stream2, q_p1_p2_stream);
    qkv_proj_pass2_v9(q_p1_p2_stream, q_proj_out1, q_proj_out2, qkv_proj_overall_scale);
    qkv_proj_pass1_v9(k_weight, k_in_stream1, k_in_stream2, k_p1_p2_stream);
    qkv_proj_pass2_v9(k_p1_p2_stream, k_proj_out1, k_proj_out2, qkv_proj_overall_scale);
    qkv_proj_pass1_v9(v_weight, v_in_stream1, v_in_stream2, v_p1_p2_stream);
    qkv_proj_pass2_v9(v_p1_p2_stream, v_proj_out1, v_proj_out2, qkv_proj_overall_scale);

    // =======================================================================
    // III. Attention Block (Conditional Implementation)
    // =======================================================================
    hls::stream<parallel_t> attn_result_stream1[2], attn_result_stream2[2];
#pragma HLS STREAM variable = attn_result_stream1 depth = 4
#pragma HLS STREAM variable = attn_result_stream2 depth = 4

#if IS_WINDOW_BLOCK
        hls::stream<parallel_t> q_for_qkt1[2], q_for_qkt2[2];
    hls::stream<parallel_t> q_for_rpe1[2], q_for_rpe2[2];
#pragma HLS STREAM variable = q_for_qkt1 depth = 4
#pragma HLS STREAM variable = q_for_qkt2 depth = 4
#pragma HLS STREAM variable = q_for_rpe1 depth = 4
#pragma HLS STREAM variable = q_for_rpe2 depth = 4

    hls::stream<hls::vector<int32_t, NUM_HEADS>> qkt_p1_out;
    hls::stream<hls::vector<int8_t, NUM_HEADS>> qkt_p2_out;
#pragma HLS STREAM variable = qkt_p1_out depth = 4
#pragma HLS STREAM variable = qkt_p2_out depth = 4

    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_p1_out, row_max_stream;
#pragma HLS STREAM variable = softmax_p1_out depth = 4
#pragma HLS STREAM variable = row_max_stream depth = 4

    hls::stream<hls::vector<softmax_t, NUM_HEADS>> exp_sum_inv_stream, exp_x_stream;
#pragma HLS STREAM variable = exp_sum_inv_stream depth = 4
#pragma HLS STREAM variable = exp_x_stream depth = 4

    hls::stream<hls::vector<uint8_t, NUM_HEADS>> softmax_out_stream;
#pragma HLS STREAM variable = softmax_out_stream depth = 4

    hls::stream<parallel_t> matmul_v_out1[2], matmul_v_out2[2];
#pragma HLS STREAM variable = matmul_v_out1 depth = 4
#pragma HLS STREAM variable = matmul_v_out2 depth = 4

    shortcut_2out<loop_count>(q_proj_out1[0], q_proj_out2[0], q_for_qkt1[0], q_for_qkt2[0], q_for_rpe1[0], q_for_rpe2[0]);
    shortcut_2out<loop_count>(q_proj_out1[1], q_proj_out2[1], q_for_qkt1[1], q_for_qkt2[1], q_for_rpe1[1], q_for_rpe2[1]);

    Q_Kt_window_pass1(q_for_qkt1[0], q_for_qkt2[0], k_proj_out1[0], k_proj_out2[0], qkt_p1_out);
    Q_Kt_window_pass2(q_scale_win, k_scale_win, out_scale_win, attn_scale_win, qkt_p1_out, qkt_p2_out);

    pad_stream_sink<loop_count>(q_for_qkt1[1], q_for_qkt2[1]);
    pad_stream_sink<loop_count>(k_proj_out1[1], k_proj_out2[1]);
    pad_stream_sink<loop_count>(q_for_rpe1[0], q_for_rpe2[0]);
    pad_stream_sink<loop_count>(q_for_rpe1[1], q_for_rpe2[1]);
    softmax_pass1_window(qkt_p2_out, softmax_p1_out, row_max_stream);
    softmax_pass2_window(softmax_p1_out, row_max_stream, exp_sum_inv_stream, exp_x_stream);
    softmax_pass3_window(exp_x_stream, exp_sum_inv_stream, softmax_out_stream);

    matmul_v_window(softmax_out_stream, v_proj_out1[0], v_proj_out2[0], matmul_v_out1[0], matmul_v_out2[0], v_scale_win, out_scale_win);
    pad_stream_sink<loop_count>(v_proj_out1[1], v_proj_out2[1]);
    shortcut_nosense<loop_count>(matmul_v_out1[0], matmul_v_out2[0], attn_result_stream1[0], attn_result_stream2[0]);
    // shortcut_2out<loop_count>(matmul_v_out1[0], matmul_v_out2[0], attn_result_stream1[0], attn_result_stream2[0], shortcut2_stream1[0], shortcut2_stream2[0]);
    pad_stream_producer<loop_count>(attn_result_stream1[1], attn_result_stream2[1]);
    // pad_stream_producer<loop_count>(shortcut2_stream1[1], shortcut2_stream2[1]);

#else
    // =======================================================================
        // =======================================================================

        // ...

            hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_N>> qkt_nxn_p1_out[2];
    hls::stream<hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_N>> qkt_nxn_p2_out[2];
    hls::stream<hls::vector<int, NUM_HEADS>> rpe_x_bias, rpe_y_bias;
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_nxn_p1_in[2], softmax_nxn_p1_out[2], row_max_n[2];
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_n[2];
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_n[2];
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_n[2];
    // --- pragma for NxN streams ---
#pragma HLS STREAM variable = qkt_nxn_p1_out depth = 4
#pragma HLS STREAM variable = qkt_nxn_p2_out depth = 4
#pragma HLS STREAM variable = rpe_x_bias depth = 4
#pragma HLS STREAM variable = rpe_y_bias depth = 4
#pragma HLS STREAM variable = softmax_nxn_p1_in depth = 4
#pragma HLS STREAM variable = softmax_nxn_p1_out depth = 4
#pragma HLS STREAM variable = row_max_n depth = 4
#pragma HLS STREAM variable = exp_sum_inv_n depth = 4
#pragma HLS STREAM variable = exp_x_n depth = 4
#pragma HLS STREAM variable = qlog_out_n depth = 4

    #if (ATTN_K_NUM_R_FOR_PREPROC > 0)
    hls::stream<hls::vector<int, NUM_HEADS * ATTN_K_NUM_R>> qkt_nxr_p1_out[2];
    hls::stream<hls::vector<int8_t, NUM_HEADS * ATTN_K_NUM_R>> qkt_nxr_p2_out[2];
    hls::stream<hls::vector<int, NUM_HEADS>> rpe_x_bias_for_nxn, rpe_y_bias_for_nxn;
    hls::stream<hls::vector<int, NUM_HEADS>> rpe_x_bias_for_nxr, rpe_y_bias_for_nxr;
    hls::stream<hls::vector<int8_t, NUM_HEADS>> softmax_nxr_p1_in[2], softmax_nxr_p1_out[2], row_max_r[2];
    hls::stream<hls::vector<ap_ufixed<32, 0>, NUM_HEADS>> exp_sum_inv_r[2];
    hls::stream<hls::vector<ap_ufixed<32, 1>, NUM_HEADS>> exp_x_r[2];
    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_r[2];
    // --- pragma for NxR streams ---
#pragma HLS STREAM variable = qkt_nxr_p1_out depth = 4
#pragma HLS STREAM variable = qkt_nxr_p2_out depth = 4
#pragma HLS STREAM variable = rpe_x_bias_for_nxn depth = 4
#pragma HLS STREAM variable = rpe_y_bias_for_nxn depth = 4
#pragma HLS STREAM variable = rpe_x_bias_for_nxr depth = 4
#pragma HLS STREAM variable = rpe_y_bias_for_nxr depth = 4
#pragma HLS STREAM variable = softmax_nxr_p1_in depth = 4
#pragma HLS STREAM variable = softmax_nxr_p1_out depth = 4
#pragma HLS STREAM variable = row_max_r depth = 4
#pragma HLS STREAM variable = exp_sum_inv_r depth = 4
#pragma HLS STREAM variable = exp_x_r depth = 4
#pragma HLS STREAM variable = qlog_out_r depth = 4
#endif

    hls::stream<hls::vector<int8_t, NUM_HEADS>> row_max_global1[2], row_max_global2[2];
#pragma HLS STREAM variable = row_max_global1 depth = 4
#pragma HLS STREAM variable = row_max_global2 depth = 4
    hls::stream<parallel_t> matmul_v_out1[2], matmul_v_out2[2];
#pragma HLS STREAM variable = matmul_v_out1 depth = 4
#pragma HLS STREAM variable = matmul_v_out2 depth = 4

                hls::stream<parallel_t> q_for_qkt1[2], q_for_qkt2[2];
    hls::stream<parallel_t> q_for_rpe1[2], q_for_rpe2[2];
#pragma HLS STREAM variable = q_for_qkt1 depth = 4
#pragma HLS STREAM variable = q_for_qkt2 depth = 4
#pragma HLS STREAM variable = q_for_rpe1 depth = 4
#pragma HLS STREAM variable = q_for_rpe2 depth = 4

    shortcut_2out<loop_count>(q_proj_out1[0], q_proj_out2[0], q_for_qkt1[0], q_for_qkt2[0], q_for_rpe1[0], q_for_rpe2[0]);
    shortcut_2out<loop_count>(q_proj_out1[1], q_proj_out2[1], q_for_qkt1[1], q_for_qkt2[1], q_for_rpe1[1], q_for_rpe2[1]);

#if (ATTN_K_NUM_R_FOR_PREPROC > 0)
            hls::stream<parallel_t> k_for_nxn1[2], k_for_nxn2[2];
    hls::stream<parallel_t> k_for_nxr1[2], k_for_nxr2[2];
#pragma HLS STREAM variable = k_for_nxn1 depth = 4
#pragma HLS STREAM variable = k_for_nxn2 depth = 4
#pragma HLS STREAM variable = k_for_nxr1 depth = 4
#pragma HLS STREAM variable = k_for_nxr2 depth = 4
    shortcut_2out<loop_count>(k_proj_out1[0], k_proj_out2[0], k_for_nxn1[0], k_for_nxn2[0], k_for_nxr1[0], k_for_nxr2[0]);
    shortcut_2out<loop_count>(k_proj_out1[1], k_proj_out2[1], k_for_nxn1[1], k_for_nxn2[1], k_for_nxr1[1], k_for_nxr2[1]);

        hls::stream<parallel_t> q_for_nxn1[2], q_for_nxn2[2];
    hls::stream<parallel_t> q_for_nxr1[2], q_for_nxr2[2];
#pragma HLS STREAM variable = q_for_nxn1 depth = 4
#pragma HLS STREAM variable = q_for_nxn2 depth = 4
#pragma HLS STREAM variable = q_for_nxr1 depth = 4
#pragma HLS STREAM variable = q_for_nxr2 depth = 4

    shortcut_2out<loop_count>(q_for_qkt1[0], q_for_qkt2[0], q_for_nxn1[0], q_for_nxn2[0], q_for_nxr1[0], q_for_nxr2[0]);
    shortcut_2out<loop_count>(q_for_qkt1[1], q_for_qkt2[1], q_for_nxn1[1], q_for_nxn2[1], q_for_nxr1[1], q_for_nxr2[1]);

            Q_Kt_nxn_pass1_v9(q_for_nxn1, q_for_nxn2, k_for_nxn1, k_for_nxn2, qkt_nxn_p1_out);
    Q_Kt_nxn_pass2_v9(q_scale_global, k_scale_global, out_scale_global, attn_scale_global, qkt_nxn_p1_out, qkt_nxn_p2_out);

    Q_Kt_nxr_pass1_v10(q_for_nxr1, q_for_nxr2, k_for_nxr1, k_for_nxr2, qkt_nxr_p1_out);
    Q_Kt_nxr_pass2_v9(q_scale_global, k_scale_global, out_scale_global, attn_scale_global, qkt_nxr_p1_out, qkt_nxr_p2_out);

#else // ATTN_K_NUM_R == 0
            Q_Kt_nxn_pass1_v9(q_for_qkt1, q_for_qkt2, k_proj_out1, k_proj_out2, qkt_nxn_p1_out);
    Q_Kt_nxn_pass2_v9(q_scale_global, k_scale_global, out_scale_global, attn_scale_global, qkt_nxn_p1_out, qkt_nxn_p2_out);
#endif
    // 6. Relative Position Embedding

    relative_position_embedding_pass1_v9(q_for_rpe1[0], q_for_rpe2[0], keep_indices_onchip, y_rpe_glb, x_rpe_glb, rpe_x_bias, rpe_y_bias);
    pad_stream_sink<loop_count>(q_for_rpe1[1], q_for_rpe2[1]);

#if (ATTN_K_NUM_R_FOR_PREPROC > 0)

    relative_position_embedding_add_global<attn_score_loop_count>(qkt_nxn_p2_out[0], rpe_x_bias, rpe_y_bias, softmax_nxn_p1_in[0], S_qkt_global, S_bias_global);
        passthrough_unpacker<N_NUM, NUM_HEADS * ATTN_K_NUM_R, NUM_HEADS>(qkt_nxr_p2_out[0], softmax_nxr_p1_in[0]);

    pad_stream_sink<N_NUM / ATTN_K_NUM_N>(qkt_nxn_p2_out[1]);
    pad_stream_sink<N_NUM / ATTN_K_NUM_R>(qkt_nxr_p2_out[1]);
    pad_stream_producer<attn_score_loop_count>(softmax_nxn_p1_in[1]);
    pad_stream_producer<attn_score_loop_count>(softmax_nxr_p1_in[1]);

    softmax_pass1_nxn_v9(softmax_nxn_p1_in, softmax_nxn_p1_out, row_max_n);
    softmax_pass1_nxr_v9(softmax_nxr_p1_in, softmax_nxr_p1_out, row_max_r);

    softmax_merge_max(row_max_n, row_max_r, row_max_global1, row_max_global2);

    softmax_pass2_nxn_v11(softmax_nxn_p1_out, row_max_global1, exp_sum_inv_n, exp_x_n);
    softmax_pass2_nxr_v10(softmax_nxr_p1_out, row_max_global2, exp_sum_inv_r, exp_x_r);
    softmax_pass3_nxn_v9(exp_x_n, exp_sum_inv_n, qlog_out_n);
    softmax_pass3_nxr_v9(exp_x_r, exp_sum_inv_r, qlog_out_r);

    matmul_v_v10(qlog_out_n, qlog_out_r, v_proj_out1, v_proj_out2, matmul_v_out1, matmul_v_out2, v_scale_global, out_scale_global);

#else // ATTN_K_NUM_R == 0
        relative_position_embedding_add_global<attn_score_loop_count>(qkt_nxn_p2_out[0], rpe_x_bias, rpe_y_bias, softmax_nxn_p1_in[0], S_qkt_global, S_bias_global);
    pad_stream_sink<N_NUM / ATTN_K_NUM_N>(qkt_nxn_p2_out[1]);
    pad_stream_producer<attn_score_loop_count>(softmax_nxn_p1_in[1]);

    hls::stream<hls::vector<uint8_t, NUM_HEADS>> qlog_out_r_pad[2];
#pragma HLS STREAM variable = qlog_out_r_pad depth = 4

    softmax_pass1_nxn_v9(softmax_nxn_p1_in, softmax_nxn_p1_out, row_max_n);
    softmax_pass2_nxn_v9(softmax_nxn_p1_out, row_max_n, exp_sum_inv_n, exp_x_n);
    softmax_pass3_nxn_9(exp_x_n, exp_sum_inv_n, qlog_out_n);

    pad_stream_producer<attn_score_loop_count>(qlog_out_r_pad[0]);
    pad_stream_producer<attn_score_loop_count>(qlog_out_r_pad[1]);

    matmul_v_9(qlog_out_n, qlog_out_r_pad, v_proj_out1, v_proj_out2, matmul_v_out1, matmul_v_out2, v_scale_global, out_scale_global);
#endif

    shortcut_nosense<loop_count>(matmul_v_out1[0], matmul_v_out2[0], attn_result_stream1[0], attn_result_stream2[0]);
    shortcut_nosense<loop_count>(matmul_v_out1[1], matmul_v_out2[1], attn_result_stream1[1], attn_result_stream2[1]);
#endif
    // =======================================================================
    // IV. Post-Attention Projection and Shortcut 1 Addition
    // =======================================================================
    hls::stream<hls::vector<int, QKV_PROJ_TOKEN_NUM>> proj_p1_p2_stream[2];
#pragma HLS STREAM variable = proj_p1_p2_stream depth = 4
    hls::stream<parallel_t> proj_out1[2], proj_out2[2];
#pragma HLS STREAM variable = proj_out1 depth = 4
#pragma HLS STREAM variable = proj_out2 depth = 4

    hls::stream<parallel_t> add1_out1[2], add1_out2[2];
#pragma HLS STREAM variable = add1_out1 depth = 4
#pragma HLS STREAM variable = add1_out2 depth = 4

    qkv_proj_pass1_v9(proj_weight, attn_result_stream1, attn_result_stream2, proj_p1_p2_stream);
    qkv_proj_pass2_v9(proj_p1_p2_stream, proj_out1, proj_out2, qkv_proj_overall_scale);

    add_shortcut_rescale<loop_count>(proj_out1[0], proj_out2[0], shortcut1_stream1[0], shortcut1_stream2[0], add1_out1[0], add1_out2[0], post_attn_add_scale);
    add_shortcut_rescale<loop_count>(proj_out1[1], proj_out2[1], shortcut1_stream1[1], shortcut1_stream2[1], add1_out1[1], add1_out2[1], post_attn_add_scale);

    // =======================================================================
    // V. MLP Block and Shortcut 2 Addition
    // =======================================================================

        const ap_fixed<16, 4> mlp2_overall_scale = 0.8;
    const ap_fixed<32, 10> scale_gelu_output = 0.2;
    const ap_fixed<32, 10> scale_gelu_input = 0.3;
    const ap_fixed<32, 10> post_mlp_add_scale = 0.6;

    
    hls::stream<parallel_t> ln2_in1[2], ln2_in2[2];
#pragma HLS STREAM variable = ln2_in1 depth = 4
#pragma HLS STREAM variable = ln2_in2 depth = 4
    hls::stream<hls::vector<int16_t, TOKEN_DIM / 4>> ln2_p1_p2_1[2], ln2_p1_p2_2[2], ln2_p1_p2_3[2], ln2_p1_p2_4[2];
#pragma HLS STREAM variable = ln2_p1_p2_1 depth = 4
#pragma HLS STREAM variable = ln2_p1_p2_2 depth = 4
#pragma HLS STREAM variable = ln2_p1_p2_3 depth = 4
#pragma HLS STREAM variable = ln2_p1_p2_4 depth = 4
    hls::stream<ap_fixed<32, 10>> ln2_p1_p2_A[2], ln2_p1_p2_B[2];
#pragma HLS STREAM variable = ln2_p1_p2_A depth = 4
#pragma HLS STREAM variable = ln2_p1_p2_B depth = 4
    hls::stream<parallel_t> ln2_out1[2], ln2_out2[2];
#pragma HLS STREAM variable = ln2_out1 depth = 4
#pragma HLS STREAM variable = ln2_out2 depth = 4

    hls::stream<int> mlp1_out[2];
#pragma HLS STREAM variable = mlp1_out depth = 4

    hls::stream<int> gelu_in1, gelu_in2, gelu_in3, gelu_in4;
#pragma HLS STREAM variable = gelu_in1 depth = 4
#pragma HLS STREAM variable = gelu_in2 depth = 4
#pragma HLS STREAM variable = gelu_in3 depth = 4
#pragma HLS STREAM variable = gelu_in4 depth = 4

        hls::stream<parallel_t> mlp2_in1[2], mlp2_in2[2], mlp2_in3[2], mlp2_in4[2];
    hls::stream<parallel_t> mlp2_in5[2], mlp2_in6[2], mlp2_in7[2], mlp2_in8[2];
#pragma HLS STREAM variable = mlp2_in1 depth = 4
#pragma HLS STREAM variable = mlp2_in2 depth = 4
#pragma HLS STREAM variable = mlp2_in3 depth = 4
#pragma HLS STREAM variable = mlp2_in4 depth = 4
#pragma HLS STREAM variable = mlp2_in5 depth = 4
#pragma HLS STREAM variable = mlp2_in6 depth = 4
#pragma HLS STREAM variable = mlp2_in7 depth = 4
#pragma HLS STREAM variable = mlp2_in8 depth = 4

    hls::stream<int> mlp2_p1_out[2];
#pragma HLS STREAM variable = mlp2_p1_out depth = 4
    hls::stream<hls::vector<int, MLP1_TOKEN_NUM>> mlp2_p2_in[2];
#pragma HLS STREAM variable = mlp2_p2_in depth = 4
    hls::stream<parallel_t> mlp2_out1[2], mlp2_out2[2];
#pragma HLS STREAM variable = mlp2_out1 depth = 4
#pragma HLS STREAM variable = mlp2_out2 depth = 4

    
        shortcut_2out<loop_count>(add1_out1[0], add1_out2[0], ln2_in1[0], ln2_in2[0], shortcut2_stream1[0], shortcut2_stream2[0]);
    shortcut_2out<loop_count>(add1_out1[1], add1_out2[1], ln2_in1[1], ln2_in2[1], shortcut2_stream1[1], shortcut2_stream2[1]);

    // 15. LayerNorm 2
    LN_pass1(ln2_in1, ln2_in2, ln2_p1_p2_1, ln2_p1_p2_2, ln2_p1_p2_3, ln2_p1_p2_4, ln2_p1_p2_A, ln2_p1_p2_B, ln1_out_scale, ln2_in_scale_mask, ln1_in_scale_base);
    LN_pass2(ln2_p1_p2_1, ln2_p1_p2_2, ln2_p1_p2_3, ln2_p1_p2_4, ln2_out1, ln2_out2, ln2_p1_p2_A, ln2_p1_p2_B, ln2_weight, ln2_bias, ln2_a_sign);

    // 16. MLP1
    mlp1_pass1_v9_resource_model(mlp1_weight, ln2_out1, ln2_out2, mlp1_out);

        const int MLP1_INNER_LOOP_COUNT = ceildiv((TOKEN_DIM * 4 * TOKEN_DIM), MLP_DSP);
    const int mlp1_out_len = ceildiv(N_NUM, 2) * MLP1_INNER_LOOP_COUNT;
    split_stream<mlp1_out_len>(mlp1_out[0], gelu_in1, gelu_in2);
    split_stream<mlp1_out_len>(mlp1_out[1], gelu_in3, gelu_in4);

        gelu_v9(gelu_in1, gelu_in2, gelu_in3, gelu_in4,
            mlp2_in1[0], mlp2_in2[0], mlp2_in3[0], mlp2_in4[0],
            mlp2_in5[0], mlp2_in6[0], mlp2_in7[0], mlp2_in8[0],
            scale_gelu_output, scale_gelu_input);

        pad_stream_producer<loop_count>(mlp2_in1[1]);
    pad_stream_producer<loop_count>(mlp2_in2[1]);
    pad_stream_producer<loop_count>(mlp2_in3[1]);
    pad_stream_producer<loop_count>(mlp2_in4[1]);
    pad_stream_producer<loop_count>(mlp2_in5[1]);
    pad_stream_producer<loop_count>(mlp2_in6[1]);
    pad_stream_producer<loop_count>(mlp2_in7[1]);
    pad_stream_producer<loop_count>(mlp2_in8[1]);

        mlp2_pass1_v9_resource_model(mlp2_weight,
                                 mlp2_in1, mlp2_in2, mlp2_in3, mlp2_in4,
                                 mlp2_in5, mlp2_in6, mlp2_in7, mlp2_in8,
                                 mlp2_p1_out);

    const int MLP2_INNER_LOOP_COUNT = ceildiv((4 * TOKEN_DIM * TOKEN_DIM), MLP_DSP);
    const int mlp2_p1_out_len = ceildiv(N_NUM, 2) * ceildiv(MLP2_INNER_LOOP_COUNT, 16) * 16;
    pack_stream_for_mlp2<mlp2_p1_out_len>(mlp2_p1_out, mlp2_p2_in);

    mlp2_pass2_v9(mlp2_p2_in, mlp2_out1, mlp2_out2, mlp2_overall_scale);

    // 19. Add Shortcut 2
    add_shortcut_rescale<loop_count>(mlp2_out1[0], mlp2_out2[0], shortcut2_stream1[0], shortcut2_stream2[0], block_out_stream1[0], block_out_stream2[0], post_mlp_add_scale);
    add_shortcut_rescale<loop_count>(mlp2_out1[1], mlp2_out2[1], shortcut2_stream1[1], shortcut2_stream2[1], block_out_stream1[1], block_out_stream2[1], post_mlp_add_scale);

} // end of vitdet_dataflow



void vitdet_top(
        hls::stream<ap_axiu<AXIS_DATA_WIDTH, 0, 0, 0>> &weight_stream,
    hls::stream<parallel_t> input_stream1[2],
    hls::stream<parallel_t> input_stream2[2],

        hls::stream<parallel_t> block_out_stream1[2],
    hls::stream<parallel_t> block_out_stream2[2])
{
    // =======================================================================
        // =======================================================================
#pragma HLS INTERFACE axis port = weight_stream
#pragma HLS INTERFACE ap_fifo port = input_stream1
#pragma HLS INTERFACE ap_fifo port = input_stream2
#pragma HLS INTERFACE ap_fifo port = block_out_stream1
#pragma HLS INTERFACE ap_fifo port = block_out_stream2
#pragma HLS INTERFACE s_axilite port = return bundle = control
#pragma HLS TOP name = vitdet_top

    
    // =======================================================================
        // =======================================================================

        static ap_uint<4> ln1_in_scale_mask[TOKEN_DIM], ln2_in_scale_mask[TOKEN_DIM];
        static ap_fixed<32, 10> ln1_weight[TOKEN_DIM], ln2_weight[TOKEN_DIM];
    static ap_fixed<32, 10> ln1_bias[TOKEN_DIM], ln2_bias[TOKEN_DIM];
    static ap_uint<1> ln1_a_sign[TOKEN_DIM], ln2_a_sign[TOKEN_DIM];
    static int8_t last_attn_map[LAST_N_NUM];

#pragma HLS BIND_STORAGE variable = last_attn_map type = RAM_1P impl = LUTRAM
#pragma HLS ARRAY_PARTITION variable = last_attn_map complete
#pragma HLS ARRAY_PARTITION variable = ln1_in_scale_mask complete
#pragma HLS ARRAY_PARTITION variable = ln1_weight complete
#pragma HLS ARRAY_PARTITION variable = ln1_bias complete
#pragma HLS ARRAY_PARTITION variable = ln1_a_sign complete
#pragma HLS ARRAY_PARTITION variable = ln2_in_scale_mask complete
#pragma HLS ARRAY_PARTITION variable = ln2_weight complete
#pragma HLS ARRAY_PARTITION variable = ln2_bias complete
#pragma HLS ARRAY_PARTITION variable = ln2_a_sign complete

    static ap_int<72> q_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)];
#pragma HLS BIND_STORAGE variable = q_weight type = RAM_T2P impl = URAM
#pragma HLS ARRAY_PARTITION variable = q_weight complete dim = 2
    static ap_int<72> k_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)];
#pragma HLS BIND_STORAGE variable = k_weight type = RAM_T2P impl = URAM
#pragma HLS ARRAY_PARTITION variable = k_weight complete dim = 2
    static ap_int<72> v_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)];
#pragma HLS BIND_STORAGE variable = v_weight type = RAM_T2P impl = URAM
#pragma HLS ARRAY_PARTITION variable = v_weight complete dim = 2
    static ap_int<72> proj_weight[ceildiv((TOKEN_DIM * TOKEN_DIM), QKV_PROJ_DSP)][ceildiv(QKV_PROJ_DSP, 9)];
#pragma HLS BIND_STORAGE variable = proj_weight type = RAM_T2P impl = URAM
#pragma HLS ARRAY_PARTITION variable = proj_weight complete dim = 2
    static ap_int<72> mlp1_weight[ceildiv((TOKEN_DIM * (4 * TOKEN_DIM)), MLP_DSP)][ceildiv(MLP_DSP, 9)];
#pragma HLS BIND_STORAGE variable = mlp1_weight type = RAM_T2P impl = URAM
#pragma HLS ARRAY_PARTITION variable = mlp1_weight complete dim = 2
    static ap_int<72> mlp2_weight[ceildiv(((4 * TOKEN_DIM) * TOKEN_DIM), MLP_DSP)][ceildiv(MLP_DSP, 9)];
#pragma HLS BIND_STORAGE variable = mlp2_weight type = RAM_T2P impl = URAM
#pragma HLS ARRAY_PARTITION variable = mlp2_weight complete dim = 2

        const int RELATIVE_ARRAY_SIZE = ceildiv(HEAD_DIM, 9);
    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> y_rpe_glb[H][H];
    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> x_rpe_glb[W][W];
    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> y_rpe_win[H_WINDOW][H_WINDOW];
    static hls::vector<ap_int<72>, RELATIVE_ARRAY_SIZE> x_rpe_win[W_WINDOW][W_WINDOW];

#pragma HLS BIND_STORAGE variable = y_rpe_glb type = RAM_T2P impl = BRAM
#pragma HLS BIND_STORAGE variable = x_rpe_glb type = RAM_T2P impl = BRAM
#pragma HLS BIND_STORAGE variable = y_rpe_win type = RAM_T2P impl = BRAM
#pragma HLS BIND_STORAGE variable = x_rpe_win type = RAM_T2P impl = BRAM

    // =======================================================================
        // =======================================================================

        load_all_weights(
        weight_stream,
        // LN1
        ln1_in_scale_mask, ln1_weight, ln1_bias, ln1_a_sign,
        // Attention
        q_weight, k_weight, v_weight, proj_weight,
                y_rpe_glb, x_rpe_glb, y_rpe_win, x_rpe_win,
        // MLP
        mlp1_weight, mlp2_weight,
        // LN2
        ln2_in_scale_mask, ln2_weight, ln2_bias, ln2_a_sign,
        // Indices
        last_attn_map);

        vitdet_dataflow_v9(
                y_rpe_glb, x_rpe_glb,
        y_rpe_win, x_rpe_win,
                last_attn_map,
        ln1_in_scale_mask, ln1_weight, ln1_bias, ln1_a_sign,
        ln2_in_scale_mask, ln2_weight, ln2_bias, ln2_a_sign,
        q_weight, k_weight, v_weight, proj_weight,
        mlp1_weight, mlp2_weight,
                input_stream1, input_stream2,
        block_out_stream1, block_out_stream2);
}

// =========================================================
// =========================================================
#define DSP_TARGET_COUNT 10000


#define L1_SIZE 25
const int NUM_BLOCKS = DSP_TARGET_COUNT / BLOCK_SIZE;
template <typename T>
T buffer_reg(T in)
{
#pragma HLS INLINE off
#pragma HLS PIPELINE II = 1
#pragma HLS LATENCY min = 1 max = 1     return in;
}
void compute_chunk(
    int block_id,
    ap_int<8> seed,
    int &block_checksum)
{
#pragma HLS INLINE OFF

    ap_int<8> l_a[BLOCK_SIZE];
    ap_int<8> l_b[BLOCK_SIZE];
    ap_int<8> l_w[BLOCK_SIZE];
    int l_res[BLOCK_SIZE];

#pragma HLS ARRAY_PARTITION variable = l_a complete
#pragma HLS ARRAY_PARTITION variable = l_b complete
#pragma HLS ARRAY_PARTITION variable = l_w complete
#pragma HLS ARRAY_PARTITION variable = l_res complete

INIT_CHUNK:
    for (int i = 0; i < BLOCK_SIZE; i++)
    {
#pragma HLS UNROLL

                        
                l_a[i] = seed + block_id + i;

                        l_b[i] = (seed ^ i) + (block_id >> 8);

                l_w[i] = (seed + i) ^ block_id;
    }

CALC_CHUNK:
    for (int i = 0; i < BLOCK_SIZE; i++)
    {
#pragma HLS UNROLL
        ap_int<16> r0, r1;
                int8_packing(l_a[i], l_b[i], l_w[i], r0, r1);
        l_res[i] = r0 + r1;
    }

        int temp_sum = 0;
SUM_CHUNK:
    for (int i = 0; i < BLOCK_SIZE; i++)
    {
#pragma HLS UNROLL
        temp_sum += l_res[i];
    }

    block_checksum = temp_sum;
}

// ==========================================================
void dsp_stress_test(ap_int<8> seed, int &checksum)
{
// ------------------------------------------------------
// ------------------------------------------------------
#pragma HLS INTERFACE ap_ctrl_hs port = return

#pragma HLS INTERFACE ap_none port = seed register

#pragma HLS INTERFACE ap_none port = checksum

    // ------------------------------------------------------
        // ------------------------------------------------------
        volatile ap_int<8> seed_L1[L1_SIZE];
#pragma HLS ARRAY_PARTITION variable = seed_L1 complete

    volatile ap_int<8> seed_L2[NUM_BLOCKS];
#pragma HLS ARRAY_PARTITION variable = seed_L2 complete

        int block_results[NUM_BLOCKS];
#pragma HLS ARRAY_PARTITION variable = block_results complete

// ------------------------------------------------------
// ------------------------------------------------------

// Fanout: 1 -> 25
LOOP_DIST_L1:
    for (int i = 0; i < L1_SIZE; i++)
    {
#pragma HLS PIPELINE II = 1
                seed_L1[i] = buffer_reg(seed);
    }

LOOP_DIST_L2:
    for (int i = 0; i < NUM_BLOCKS; i++)
    {
#pragma HLS PIPELINE II = 1
                ap_int<8> temp = seed_L1[i % L1_SIZE];
        seed_L2[i] = buffer_reg(temp);
    }

// ------------------------------------------------------
// ------------------------------------------------------
INSTANTIATION_LOOP:
    for (int b = 0; b < NUM_BLOCKS; b++)
    {
#pragma HLS UNROLL

                compute_chunk(b, (ap_int<8>)seed_L2[b], block_results[b]);
    }

    // ------------------------------------------------------
        // ------------------------------------------------------
        int total = 0;
FINAL_SUM:
    for (int b = 0; b < NUM_BLOCKS; b++)
    {
#pragma HLS PIPELINE II = 1
        total += block_results[b];
    }

    checksum = total;
}
