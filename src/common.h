#ifndef __COMMON_H__
#define __COMMON_H__

/////////////////////// Layer config ///////////////////
#include <ap_fixed.h>
#include <ap_int.h>
// #include <bits/stdint-intn.h>
#include <hls_vector.h>
#include <hls_stream.h>
#include "hls_math.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <ap_axi_sdata.h>
// #include "hls_exp_apfixed.h"

template <typename T>
static constexpr T ceildiv(T dividend, T divisor)
{
    return (dividend + divisor - 1) / divisor;
}

// Struct used to store results
struct StorageConfig
{
    int bitwidth;   // element bitwidth (element bitwidth)
    int array_size; // array size (array size)

    // constexpr constructor for compile-time instantiation
    constexpr StorageConfig(int width, int size) : bitwidth(width), array_size(size) {}
};
/**
 * @brief Compute an optimal array configuration for very wide data at compile time.
 *
 * @param target_bitwidth target total bitwidth (a).
 * @return StorageConfig contains the optimal element bitwidth(b1)array size(b2).
 */
constexpr StorageConfig find_optimal_storage(const int target_bitwidth)
{
    if (target_bitwidth == 0)
    {
        return {0, 0};
    }

    constexpr int B1_UPPER_LIMIT = 1080;
    constexpr int B1_MULTIPLE = 72; // Require b1 to be a multiple (easy to adjust)
    int min_waste = std::numeric_limits<int>::max();
    StorageConfig best_config = {0, 0};

    // *** Main change: iterate over multiples of 72 only ***
    for (int current_b1 = B1_MULTIPLE; current_b1 < B1_UPPER_LIMIT; current_b1 += B1_MULTIPLE)
    {

        // internal logic unchanged
        int current_b2 = (target_bitwidth + current_b1 - 1) / current_b1;
        int total_capacity = current_b1 * current_b2;
        int current_waste = total_capacity - target_bitwidth;

        if (current_waste < min_waste)
        {
            min_waste = current_waste;
            best_config = {current_b1, current_b2};
        }
        else if (current_waste == min_waste)
        {
            // fixed a typo:best_config.bitwidth -> best_config.b1
            if (current_b1 > best_config.bitwidth)
            {
                best_config = {current_b1, current_b2};
            }
        }
    }

    return best_config;
}

constexpr int calculate_n_num(int layer, int num_tokens, int imp_block_num, const float unimp_ratio[12], const float imp_ratio[12])
{
    if (layer == 0)
    {
        return num_tokens;
    }

    int current_unimp_num = static_cast<int>(
        (num_tokens - imp_block_num) * unimp_ratio[0]);
    int current_imp_num = static_cast<int>(
        imp_block_num * imp_ratio[0]);

    for (int i = 1; i <= layer; ++i)
    {
        int next_unimp_num = static_cast<int>(current_unimp_num * unimp_ratio[i]);
        int next_imp_num = static_cast<int>(current_imp_num * imp_ratio[i]);
        current_unimp_num = next_unimp_num;
        current_imp_num = next_imp_num;
    }

    return current_unimp_num + current_imp_num;
}
#define CEILDIV(a, b) (((a) + (b)-1) / (b))


// #define DEBUG 1
#define LOOP_COUNT 12

// #define TOKEN_DIM 192
// #define NUM_TOKENS 192
#define BLOCK_SIZE 20
#define TOKEN_DIM 768
#define NUM_TOKENS 1764
const int PARALLEL_TOKEN_NUM = 2;
const int ATTN_PARALLEL_TOKEN_NUM = 2;

const int PARALLEL_DIM = TOKEN_DIM / 2;
const int PARALLEL_NUM = TOKEN_DIM / PARALLEL_DIM;
#define IMPORTANT_BLOCK_NUM 75
#define CURRENT_BLOCK 5
#define IS_WINDOW_BLOCK ((CURRENT_BLOCK != 2) && (CURRENT_BLOCK != 5) && (CURRENT_BLOCK != 8) && (CURRENT_BLOCK != 11))
#define AXIS_DATA_WIDTH 1024
const int H = 42;
const int W = 42;
const int H_WINDOW = 14;
const int W_WINDOW = 14;
const int NUM_WINDOWS_Y = H / H_WINDOW;                // 42 / 14 = 3
const int NUM_WINDOWS_X = W / W_WINDOW;                // 42 / 14 = 3
const int TOKENS_PER_WINDOW = H_WINDOW * W_WINDOW;     // 14 * 14 = 196
const int NUM_WINDOWS = NUM_WINDOWS_Y * NUM_WINDOWS_X; // 3 * 3 = 9

constexpr static int HEAD_DIM = 64;
constexpr static int NUM_HEADS = TOKEN_DIM / HEAD_DIM;
#define FEATURE_DIM HEAD_DIM
constexpr int NUM_FEATURES = TOKEN_DIM / FEATURE_DIM;

static_assert(TOKEN_DIM % PARALLEL_DIM == 0, "TOKEN_DIM must be divisible by PARALLEL_DIM");
static_assert(TOKEN_DIM % NUM_HEADS == 0, "TOKEN_DIM must be divisible by NUM_HEADS");

constexpr static float UNIMPORTANT_RATIO[12] = {
    1, 1, 1,
    1, 1, 0.6,
    1, 1, 0.5,
    1, 1, 0.5};

constexpr static float IMPORTANT_RATIO[12] = {
    1, 1, 1,
    1, 1, 0.9,
    1, 1, 0.7,
    1, 1, 1};

#define TOTAL_AVAILABLE_DSPS 11568
#define DSP_EFFICIENCY 2.0

#define BINARY_SEARCH_ITERATIONS 100
// Core compute function integrating all logic

constexpr static int STORAGE_BITWIDTH = find_optimal_storage(PARALLEL_DIM * 8).bitwidth;
constexpr static int STORAGE_ARRAY_SIZE = find_optimal_storage(PARALLEL_DIM * 8).array_size;
// Input stream element type: each element is half a token
constexpr static int N_NUM = calculate_n_num(CURRENT_BLOCK, NUM_TOKENS, IMPORTANT_BLOCK_NUM, UNIMPORTANT_RATIO, IMPORTANT_RATIO);
constexpr static int LAST_N_NUM = calculate_n_num(CURRENT_BLOCK-3, NUM_TOKENS, IMPORTANT_BLOCK_NUM, UNIMPORTANT_RATIO, IMPORTANT_RATIO);
constexpr static int PRUNED_N_NUM = N_NUM - LAST_N_NUM;

constexpr static int R_NUM = NUM_TOKENS - N_NUM;
constexpr static float PRUNING_RATE = 1 - (float)N_NUM / (float)NUM_TOKENS;
const int ELEMENT_PER_AXI = (AXIS_DATA_WIDTH / 8);

enum class Module { Q, K, V, PROJ, MLP1, MLP2, Q_KT_N, Q_KT_R, RPE, COUNT };

struct AllocationResult {
    long long optimal_latency;
    int total_used_dsps;
    std::array<int, static_cast<size_t>(Module::COUNT)> allocations;
};

// static constexpr AllocationResult dsp_allocation = {985274LL, 8096, {576, 576, 576, 576, 2112, 2112, 1536, 0, 32}};
// static constexpr AllocationResult dsp_allocation = {691488LL, 10992, {768, 768, 768, 768, 768, 3072, 384, 0, 48}};
static constexpr AllocationResult dsp_allocation = {1206458, 11376, {864, 864, 864, 864, 3168, 3168, 1152, 384, 48}}; //block5
#define ATTN_K_NUM_R_FOR_PREPROC CEILDIV(384, TOKEN_DIM)

constexpr static int QKV_PROJ_DSP = dsp_allocation.allocations[static_cast<size_t>(Module::Q)];
constexpr static int QKV_PROJ_TOKEN_NUM=QKV_PROJ_DSP*8/TOKEN_DIM;
constexpr static int QKV_PROJ_INNER_LOOP_COUNT = ceildiv((int)(TOKEN_DIM * TOKEN_DIM), (int)(QKV_PROJ_DSP));

constexpr static int MLP_DSP = dsp_allocation.allocations[static_cast<size_t>(Module::MLP1)];
constexpr static int MLP1_TOKEN_NUM=MLP_DSP*8/(TOKEN_DIM*4);
constexpr static int MLP2_TOKEN_NUM=MLP_DSP*8/(TOKEN_DIM*4);
constexpr static int MLP_INNER_LOOP_COUNT = ceildiv((int)(4*TOKEN_DIM * TOKEN_DIM), (int)(MLP_DSP));

constexpr static int RPE_DSP = dsp_allocation.allocations[static_cast<size_t>(Module::RPE)];
constexpr static int RPE_LOOP_COUNT=TOKEN_DIM/RPE_DSP;


constexpr static int Q_KT_N_DSP= dsp_allocation.allocations[static_cast<size_t>(Module::Q_KT_N)];
constexpr static int Q_KT_R_DSP= dsp_allocation.allocations[static_cast<size_t>(Module::Q_KT_R)];
constexpr static int ATTN_II_N=ceildiv(TOKEN_DIM,dsp_allocation.allocations[static_cast<size_t>(Module::Q_KT_N)]);
constexpr static int ATTN_K_NUM_N=ceildiv(Q_KT_N_DSP,TOKEN_DIM);
constexpr static int ATTN_II_R=(Q_KT_R_DSP==0)?1:ceildiv(TOKEN_DIM,Q_KT_R_DSP);
constexpr static int ATTN_K_NUM_R=ceildiv(Q_KT_R_DSP,TOKEN_DIM);
constexpr static int Q_KT_N_INNER_LOOP_COUNT=ceildiv((int)(N_NUM * TOKEN_DIM), (int)(Q_KT_N_DSP));
constexpr static int Q_KT_R_INNER_LOOP_COUNT=ceildiv((int)(R_NUM * TOKEN_DIM), (int)(Q_KT_R_DSP*2));


typedef ap_int<4> uint4_t;
typedef hls::vector<int8_t, PARALLEL_DIM> parallel_t;
typedef hls::vector<ap_int<STORAGE_BITWIDTH>, STORAGE_ARRAY_SIZE> storage_uram_t;
typedef hls::vector<int8_t, ELEMENT_PER_AXI> axi_bus_t;
// Used for regular computation (higher precision)
typedef ap_fixed<32, 10> softmax_t;
// Used for accumulation (balanced to prevent overflow and save resources)
typedef ap_fixed<34, 12> softmax_acc_t;

// 16 Bits Width Fixed-Point Number and 8 Bits for Fractional Bits
typedef ap_fixed<16, 8, AP_RND, AP_SAT> fix16_8I_t;
// 24 Bits Width Fixed-Point Number and 16 Bits for Fractional Bits
typedef ap_fixed<24, 8, AP_RND, AP_SAT> fix24_8I_t;
// 24 Bits Width Fixed-Point Number and 24 Bits for Fractional Bits
typedef ap_ufixed<23, 0, AP_RND, AP_SAT> fix24_0I_t;

typedef ap_int<23> qkv_bias_t;

// ------------- log color -------------
#define ANSI_FG_BLACK "\33[1;30m"
#define ANSI_FG_RED "\33[1;31m"
#define ANSI_FG_GREEN "\33[1;32m"
#define ANSI_FG_YELLOW "\33[1;33m"
#define ANSI_FG_BLUE "\33[1;34m"
#define ANSI_FG_MAGENTA "\33[1;35m"
#define ANSI_FG_CYAN "\33[1;36m"
#define ANSI_FG_WHITE "\33[1;37m"
#define ANSI_BG_BLACK "\33[1;40m"
#define ANSI_BG_RED "\33[1;41m"
#define ANSI_BG_GREEN "\33[1;42m"
#define ANSI_BG_YELLOW "\33[1;43m"
#define ANSI_BG_BLUE "\33[1;44m"
#define ANSI_BG_MAGENTA "\33[1;35m"
#define ANSI_BG_CYAN "\33[1;46m"
#define ANSI_BG_WHITE "\33[1;47m"
#define ANSI_NONE "\33[0m"

#define _Log(...)            \
    do                       \
    {                        \
        printf(__VA_ARGS__); \
    } while (0)

#define ANSI_FMT(str, fmt) fmt str ANSI_NONE

#define Log(format, ...)                                               \
    _Log(ANSI_FMT("[%s:%d %s] " format, ANSI_FG_GREEN) "\n", __FILE__, \
         __LINE__, __func__, ##__VA_ARGS__)

static const ap_ufixed<22, 0> GELU_DELTA_TABLE[] = {
    0.0, 0.015235424041748047, 0.029692649841308594, 0.043373823165893555,
    0.056282758712768555, 0.06842470169067383, 0.07980632781982422,
    0.09043622016906738, 0.10032343864440918, 0.10947918891906738,
    0.11791563034057617, 0.12564659118652344, 0.13268637657165527,
    0.13905096054077148, 0.14475750923156738, 0.14982390403747559,
    0.15426874160766602, 0.1581120491027832, 0.16137433052062988,
    0.164076566696167, 0.16624093055725098, 0.16788959503173828,
    0.16904520988464355, 0.16973090171813965, 0.16997051239013672,
    0.16978740692138672, 0.1692051887512207, 0.16824769973754883,
    0.16693854331970215, 0.16530156135559082, 0.1633601188659668,
    0.16113710403442383, 0.15865516662597656, 0.15593719482421875,
    0.15300464630126953, 0.14987921714782715, 0.14658141136169434,
    0.14313149452209473, 0.13954925537109375, 0.13585352897644043,
    0.13206219673156738, 0.12819290161132812, 0.12426185607910156,
    0.1202852725982666, 0.11627793312072754, 0.11225390434265137,
    0.10822653770446777, 0.10420823097229004, 0.10021090507507324,
    0.09624481201171875, 0.09232044219970703, 0.08844685554504395,
    0.08463215827941895, 0.08088397979736328, 0.0772092342376709,
    0.07361388206481934, 0.07010340690612793, 0.06668257713317871,
    0.0633549690246582, 0.06012439727783203, 0.05699324607849121,
    0.05396389961242676, 0.05103778839111328, 0.04821658134460449,
    0.04550027847290039, 0.04288959503173828, 0.04038381576538086,
    0.037982940673828125, 0.03568577766418457, 0.03349113464355469,
    0.031397342681884766, 0.029402494430541992, 0.027505159378051758,
    0.025702476501464844, 0.023992300033569336, 0.02237224578857422,
    0.020839452743530273, 0.01939105987548828, 0.018024444580078125,
    0.016736268997192383, 0.015524148941040039, 0.014384746551513672,
    0.013314962387084961, 0.012311935424804688, 0.011372566223144531,
    0.010494232177734375, 0.009673595428466797, 0.008907794952392578,
    0.008194446563720703, 0.00753021240234375, 0.006912946701049805,
    0.006339550018310547, 0.0058078765869140625, 0.005315303802490234,
    0.0048596858978271484, 0.0044384002685546875, 0.004049777984619141,
    0.0036911964416503906, 0.0033609867095947266, 0.003057241439819336,
    0.002778291702270508, 0.002521991729736328, 0.002287149429321289,
    0.0020720958709716797, 0.0018754005432128906, 0.0016956329345703125,
    0.001531362533569336, 0.0013818740844726562, 0.001245737075805664,
    0.0011217594146728516, 0.0010089874267578125, 0.0009069442749023438,
    0.0008141994476318359, 0.0007302761077880859, 0.0006542205810546875,
    0.0005857944488525391, 0.0005238056182861328, 0.0004677772521972656,
    0.00041747093200683594, 0.00037217140197753906, 0.00033164024353027344,
    0.0002949237823486328, 0.00026226043701171875, 0.00023293495178222656,
    0.00020647048950195312, 0.00018310546875, 0.0001621246337890625,
    0.00014328956604003906, 0.0001266002655029297, 0.00011181831359863281,
    9.870529174804688e-05, 8.678436279296875e-05, 7.653236389160156e-05,
    6.723403930664062e-05, 5.91278076171875e-05, 5.173683166503906e-05,
    4.553794860839844e-05, 3.981590270996094e-05, 3.4809112548828125e-05,
    3.0517578125e-05, 2.6464462280273438e-05, 2.3126602172851562e-05,
    2.0265579223632812e-05, 1.7642974853515625e-05, 1.52587890625e-05,
    1.33514404296875e-05, 1.1444091796875e-05, 1.0013580322265625e-05,
    8.58306884765625e-06, 7.3909759521484375e-06, 6.4373016357421875e-06,
    5.4836273193359375e-06, 4.76837158203125e-06, 4.0531158447265625e-06,
    3.5762786865234375e-06, 3.0994415283203125e-06, 2.6226043701171875e-06,
    2.384185791015625e-06, 1.9073486328125e-06, 1.6689300537109375e-06,
    1.430511474609375e-06, 1.1920928955078125e-06, 9.5367431640625e-07,
    9.5367431640625e-07, 7.152557373046875e-07, 7.152557373046875e-07,
    4.76837158203125e-07, 4.76837158203125e-07, 4.76837158203125e-07,
    2.384185791015625e-07, 2.384185791015625e-07, 2.384185791015625e-07,
    2.384185791015625e-07, 2.384185791015625e-07, 2.384185791015625e-07,
    2.384185791015625e-07, 0.0};
static constexpr unsigned int GELU_DELTA_TABLE_SIZE = sizeof(GELU_DELTA_TABLE) / sizeof(GELU_DELTA_TABLE[0]);

// Constants
static const ap_fixed<32, 10> GELU_DELTA_TABLE_STEP = 0.03125;
static const ap_fixed<32, 10> GELU_DELTA_TABLE_MAX = GELU_DELTA_TABLE_STEP * (GELU_DELTA_TABLE_SIZE - 1);

template <typename T>
static constexpr T roundup(T dividend, T divisor)
{
    return ceildiv(dividend, divisor) * divisor;
}

template <typename T>
static constexpr T max(T a, T b)
{
    return (a > b) ? a : b;
}

template <typename T>
static constexpr T roundup_p2(T num)
{
    return (num == 0 || num == 1) ? 1 : 2 * roundup_p2((num + 1) / 2);
}

template <typename T>
static constexpr T bitcount(T num)
{
    return (num == 0 || num == 1) ? num : static_cast<T>(1 + bitcount(num >> 1));
}

template <typename T>
static constexpr int ap_fixed_log2(T x)
{
    ap_uint<T::width> val = x.range(T::width - 1, 0);
    int leading_zeros = val.countLeadingZeros();
    return (-leading_zeros - 1 + T::iwidth);
}

template <typename T>
static constexpr T ap_fixed_relu(T x)
{
    return hls::signbit(x) ? T(0) : x;
}

template <typename T>
static constexpr T ap_fixed_epsilon()
{
    return T(1.0 / (1 << (T::width - T::iwidth)));
}

template <typename T>
static constexpr T ap_fixed_min()
{
    return T(-(1 << (T::iwidth - 1)));
}
inline int8_t clip_to_int8(int32_t val)
{
#pragma HLS inline
    return (val > 127) ? 127 : ((val < -128) ? -128 : (int8_t)val);
}
inline ap_int<4> clip_to_int4(int32_t val)
{
#pragma HLS inline
    return (val > 15) ? 15 : ((val < -16) ? -16 : val);
}
inline uint8_t clip_to_uint8(int32_t val)
{
#pragma HLS inline
    if (val < 0)
        return 0;
    if (val > 255)
        return 255;
    return (uint8_t)val;
}

/*
 * @brief ap_inthls::vector<int8_t>.
 *
 * @tparam STORAGE_BITWIDTH .
 * @tparam STORAGE_ARRAY_SIZE .
 * @tparam ELEMENT_NUM hls::vector().
 *
 * @param storage ap_int().
 * @param arr hls::vector().
 */
template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM>
void storage2vector(
    const ap_int<STORAGE_BITWIDTH> storage[STORAGE_ARRAY_SIZE],
    hls::vector<int8_t, ELEMENT_NUM> &arr)
{
#pragma HLS ARRAY_PARTITION variable = storage complete
// Iterate over each element of the hls::vector (each byte)
VECTOR_FILL_LOOP:
    for (int i = 0; i < ELEMENT_NUM; ++i)
    {
// HLS UNROLL: Unroll this loop.HLSi(0, 1, ..., ELEMENT_NUM-1)
// NOTE: translated from Chinese (details omitted).
// NOTE: translated from Chinese (details omitted).
#pragma HLS UNROLL
        // ---- Core conversion logic ----

        // 1. (i)storage.
        // i * 8 .
        const int storage_index = (i * 8) / STORAGE_BITWIDTH;

        // 2. storage[storage_index].
        const int start_bit_in_element = (i * 8) % STORAGE_BITWIDTH;

        // 3. .range() 8.
        //    .range(msb, lsb)
        //    msb = start_bit_in_element + 8 - 1
        //    lsb = start_bit_in_element
        ap_int<8> byte_chunk = storage[storage_index].range(start_bit_in_element + 7, start_bit_in_element);

        // 4. 8hls::vector.
        arr[i] = byte_chunk;
    }
}

template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM>
void storage2vector(
    const ap_int<STORAGE_BITWIDTH> storage[STORAGE_ARRAY_SIZE],
    int8_t arr[ELEMENT_NUM])
{
#pragma HLS ARRAY_PARTITION variable = storage complete
#pragma HLS ARRAY_PARTITION variable = arr complete
// Iterate over each element of the hls::vector (each byte)
VECTOR_FILL_LOOP:
    for (int i = 0; i < ELEMENT_NUM; ++i)
    {
// HLS UNROLL: Unroll this loop.HLSi(0, 1, ..., ELEMENT_NUM-1)
// NOTE: translated from Chinese (details omitted).
// NOTE: translated from Chinese (details omitted).
#pragma HLS UNROLL
        // ---- Core conversion logic ----

        // 1. (i)storage.
        // i * 8 .
        const int storage_index = (i * 8) / STORAGE_BITWIDTH;

        // 2. storage[storage_index].
        const int start_bit_in_element = (i * 8) % STORAGE_BITWIDTH;

        // 3. .range() 8.
        //    .range(msb, lsb)
        //    msb = start_bit_in_element + 8 - 1
        //    lsb = start_bit_in_element
        ap_int<8> byte_chunk = storage[storage_index].range(start_bit_in_element + 7, start_bit_in_element);

        // 4. 8hls::vector.
        arr[i] = byte_chunk;
    }
}

template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM>
void storage2vector(
    const ap_int<STORAGE_BITWIDTH> storage[STORAGE_ARRAY_SIZE],
    ap_int<8> arr[ELEMENT_NUM])
{
#pragma HLS ARRAY_PARTITION variable = storage complete
#pragma HLS ARRAY_PARTITION variable = arr complete
// Iterate over each element of the hls::vector (each byte)
VECTOR_FILL_LOOP:
    for (int i = 0; i < ELEMENT_NUM; ++i)
    {
// HLS UNROLL: Unroll this loop.HLSi(0, 1, ..., ELEMENT_NUM-1)
// NOTE: translated from Chinese (details omitted).
// NOTE: translated from Chinese (details omitted).
#pragma HLS UNROLL
        // ---- Core conversion logic ----

        // 1. (i)storage.
        // i * 8 .
        const int storage_index = (i * 8) / STORAGE_BITWIDTH;

        // 2. storage[storage_index].
        const int start_bit_in_element = (i * 8) % STORAGE_BITWIDTH;

        // 3. .range() 8.
        //    .range(msb, lsb)
        //    msb = start_bit_in_element + 8 - 1
        //    lsb = start_bit_in_element
        ap_int<8> byte_chunk = storage[storage_index].range(start_bit_in_element + 7, start_bit_in_element);

        // 4. 8hls::vector.
        arr[i] = byte_chunk;
    }
}

template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM>
void vector2storage(
    int8_t  arr[ELEMENT_NUM],
    ap_int<STORAGE_BITWIDTH> storage[STORAGE_ARRAY_SIZE])
{

    // Compile-time check that the target capacity is sufficient.
    static_assert(STORAGE_BITWIDTH * STORAGE_ARRAY_SIZE >= ELEMENT_NUM * 8,
                  "Total bits in the storage array must be >= total bits in the hls::vector");

// To allow parallel writes per element, fully partition the storage array.
// This implements the storage array as independent registers rather than RAM.
#pragma HLS ARRAY_PARTITION variable = storage complete
#pragma HLS ARRAY_PARTITION variable = arr complete

// storage
STORAGE_FILL_LOOP:
    for (int j = 0; j < STORAGE_ARRAY_SIZE; ++j)
    {
// Parallelizestorage
#pragma HLS UNROLL

        // Create a temporary wide variable to build the result
        ap_int<STORAGE_BITWIDTH> temp_word = 0;

    // storage""
    BYTE_PACK_LOOP:
        for (int k = 0; k < (STORAGE_BITWIDTH / 8); ++k)
        {
// Parallelize
#pragma HLS UNROLL

            // ---- Core conversion logic ----

            // 1. (k).
            // j * (STORAGE_BITWIDTH / 8) storage[j].
            const int vector_index = j * (STORAGE_BITWIDTH / 8) + k;

            // 2. Boundary check:vector,.
            if (vector_index < ELEMENT_NUM)
            {
                // 3. vector.
                ap_int<8> byte_chunk = arr[vector_index];

                // 4. (bit-slice).
                //    .range(msb, lsb)
                temp_word.range((k + 1) * 8 - 1, k * 8) = byte_chunk;
            }
            // vector_index >= ELEMENT_NUM,.
            // temp_word 0,0.
        }

        // Write the constructed wide word into the final storage array
        storage[j] = temp_word;
    }
}


/**
 * @brief hls::vector<int8_t>ap_int.
 *
 * @tparam STORAGE_BITWIDTH .
 * @tparam STORAGE_ARRAY_SIZE .
 * @tparam ELEMENT_NUM hls::vector().
 *
 * @param arr hls::vector().
 * @param storage ap_int().
 */
template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM>
void vector2storage(
    const hls::vector<int8_t, ELEMENT_NUM> &arr,
    ap_int<STORAGE_BITWIDTH> storage[STORAGE_ARRAY_SIZE])
{
    // Compile-time check that the target capacity is sufficient.
    static_assert(STORAGE_BITWIDTH * STORAGE_ARRAY_SIZE >= ELEMENT_NUM * 8,
                  "Total bits in the storage array must be >= total bits in the hls::vector");

// To allow parallel writes per element, fully partition the storage array.
// This implements the storage array as independent registers rather than RAM.
#pragma HLS ARRAY_PARTITION variable = storage complete

// storage
STORAGE_FILL_LOOP:
    for (int j = 0; j < STORAGE_ARRAY_SIZE; ++j)
    {
// Parallelizestorage
#pragma HLS UNROLL

        // Create a temporary wide variable to build the result
        ap_int<STORAGE_BITWIDTH> temp_word = 0;

    // storage""
    BYTE_PACK_LOOP:
        for (int k = 0; k < (STORAGE_BITWIDTH / 8); ++k)
        {
// Parallelize
#pragma HLS UNROLL

            // ---- Core conversion logic ----

            // 1. (k).
            // j * (STORAGE_BITWIDTH / 8) storage[j].
            const int vector_index = j * (STORAGE_BITWIDTH / 8) + k;

            // 2. Boundary check:vector,.
            if (vector_index < ELEMENT_NUM)
            {
                // 3. vector.
                ap_int<8> byte_chunk = arr[vector_index];

                // 4. (bit-slice).
                //    .range(msb, lsb)
                temp_word.range((k + 1) * 8 - 1, k * 8) = byte_chunk;
            }
            // vector_index >= ELEMENT_NUM,.
            // temp_word 0,0.
        }

        // Write the constructed wide word into the final storage array
        storage[j] = temp_word;
    }
}

template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM>
void storage2vector(
    const hls::vector<ap_int<STORAGE_BITWIDTH>, STORAGE_ARRAY_SIZE> &storage_vec,
    hls::vector<int8_t, ELEMENT_NUM> &byte_vec)
{
    // NOTE: translated from Chinese (details omitted).
    static_assert(STORAGE_BITWIDTH * STORAGE_ARRAY_SIZE >= ELEMENT_NUM * 8,
                  "Total bits in the source vector must larger than total bits in the destination vector");

// Likewise, partitioning is required if each source vector element is accessed in parallel.
#pragma HLS ARRAY_PARTITION variable = storage_vec complete

// Iterate over each element of the hls::vector (each byte)
VECTOR_FILL_LOOP:
    for (int i = 0; i < ELEMENT_NUM; ++i)
    {
#pragma HLS UNROLL

        // NOTE: translated from Chinese (details omitted).

        // 1. (i)storage_vec.
        const int storage_index = (i * 8) / STORAGE_BITWIDTH;

        // 2. storage_vec[storage_index].
        const int start_bit_in_element = (i * 8) % STORAGE_BITWIDTH;

        // 3. .range() 8.
        ap_int<8> byte_chunk = storage_vec[storage_index].range(start_bit_in_element + 7, start_bit_in_element);

        // 4. 8hls::vector.
        byte_vec[i] = byte_chunk;
    }
}




template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM>
void vector2storage(
    const hls::vector<int8_t, ELEMENT_NUM> &byte_vec,
    hls::vector<ap_int<STORAGE_BITWIDTH>, STORAGE_ARRAY_SIZE> &storage_vec)
{
    // Compile-time check that the target capacity is sufficient.
    static_assert(STORAGE_BITWIDTH * STORAGE_ARRAY_SIZE >= ELEMENT_NUM * 8,
                  "Total bits in the destination vector must be >= total bits in the source vector");

#pragma HLS ARRAY_PARTITION variable = storage_vec complete

// storage_vec
STORAGE_FILL_LOOP:
    for (int j = 0; j < STORAGE_ARRAY_SIZE; ++j)
    {
#pragma HLS UNROLL

        ap_int<STORAGE_BITWIDTH> temp_word = 0;

    // storage""
    BYTE_PACK_LOOP:
        for (int k = 0; k < (STORAGE_BITWIDTH / 8); ++k)
        {
#pragma HLS UNROLL

            // NOTE: translated from Chinese (details omitted).

            const int vector_index = j * (STORAGE_BITWIDTH / 8) + k;

            if (vector_index < ELEMENT_NUM)
            {
                ap_int<8> byte_chunk = byte_vec[vector_index];
                temp_word.range((k + 1) * 8 - 1, k * 8) = byte_chunk;
            }
        }
        storage_vec[j] = temp_word;
    }
}

template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM, int ARRAY_BITWIDTH>
void storage2vector(
    const hls::vector<ap_int<STORAGE_BITWIDTH>, STORAGE_ARRAY_SIZE> &storage_vec,
    hls::vector<ap_int<ARRAY_BITWIDTH>, ELEMENT_NUM> &dest_vec)
{
    // NOTE: translated from Chinese (details omitted).
    static_assert(STORAGE_BITWIDTH * STORAGE_ARRAY_SIZE >= ELEMENT_NUM * ARRAY_BITWIDTH,
                  "Total bits in the source vector must be >= total bits in the destination vector");

#pragma HLS ARRAY_PARTITION variable = storage_vec complete

// NOTE: translated from Chinese (details omitted).
VECTOR_FILL_LOOP:
    for (int i = 0; i < ELEMENT_NUM; ++i)
    {
#pragma HLS UNROLL

        // NOTE: translated from Chinese (details omitted).

        // 1. (i).
        const int start_bit_global = i * ARRAY_BITWIDTH;

        // 2. storage_vec.
        const int storage_index = start_bit_global / STORAGE_BITWIDTH;

        // 3. storage_vec[storage_index].
        const int start_bit_in_word = start_bit_global % STORAGE_BITWIDTH;

        // 4. .range() ARRAY_BITWIDTH .
        // range [end_bit, start_bit], start_bit + width - 1.
        ap_int<ARRAY_BITWIDTH> chunk = storage_vec[storage_index].range(start_bit_in_word + ARRAY_BITWIDTH - 1, start_bit_in_word);

        // 5. .
        dest_vec[i] = chunk;
    }
}


template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM, int ARRAY_BITWIDTH>
void storage2vector(
    const ap_int<STORAGE_BITWIDTH> storage_vec[STORAGE_ARRAY_SIZE],
    ap_int<ARRAY_BITWIDTH> dest_vec[ELEMENT_NUM])
{
    // NOTE: translated from Chinese (details omitted).
    static_assert(STORAGE_BITWIDTH * STORAGE_ARRAY_SIZE >= ELEMENT_NUM * ARRAY_BITWIDTH,
                  "Total bits in the source vector must be >= total bits in the destination vector");

#pragma HLS ARRAY_PARTITION variable = storage_vec complete
#pragma HLS ARRAY_PARTITION variable = dest_vec complete
// NOTE: translated from Chinese (details omitted).
VECTOR_FILL_LOOP:
    for (int i = 0; i < ELEMENT_NUM; ++i)
    {
#pragma HLS UNROLL

        // NOTE: translated from Chinese (details omitted).

        // 1. (i).
        const int start_bit_global = i * ARRAY_BITWIDTH;

        // 2. storage_vec.
        const int storage_index = start_bit_global / STORAGE_BITWIDTH;

        // 3. storage_vec[storage_index].
        const int start_bit_in_word = start_bit_global % STORAGE_BITWIDTH;

        // 4. .range() ARRAY_BITWIDTH .
        // range [end_bit, start_bit], start_bit + width - 1.
        ap_int<ARRAY_BITWIDTH> chunk = storage_vec[storage_index].range(start_bit_in_word + ARRAY_BITWIDTH - 1, start_bit_in_word);

        // 5. .
        dest_vec[i] = chunk;
    }
}



template <int STORAGE_BITWIDTH, int STORAGE_ARRAY_SIZE, int ELEMENT_NUM, int ARRAY_BITWIDTH>
void vector2storage(
    const hls::vector<ap_int<ARRAY_BITWIDTH>, ELEMENT_NUM> &src_vec,
    hls::vector<ap_int<STORAGE_BITWIDTH>, STORAGE_ARRAY_SIZE> &storage_vec)
{
    // Compile-time check that the target capacity is sufficient.
    static_assert(STORAGE_BITWIDTH * STORAGE_ARRAY_SIZE >= ELEMENT_NUM * ARRAY_BITWIDTH,
                  "Total bits in the destination vector must be >= total bits in the source vector");

    // NOTE: translated from Chinese (details omitted).
    static_assert(STORAGE_BITWIDTH % ARRAY_BITWIDTH == 0,
                  "STORAGE_BITWIDTH must be a multiple of ARRAY_BITWIDTH for this packing logic");

#pragma HLS ARRAY_PARTITION variable = storage_vec complete

    // NOTE: translated from Chinese (details omitted).
    const int PACK_FACTOR = STORAGE_BITWIDTH / ARRAY_BITWIDTH;

// storage_vec
STORAGE_FILL_LOOP:
    for (int j = 0; j < STORAGE_ARRAY_SIZE; ++j)
    {
#pragma HLS UNROLL

        ap_int<STORAGE_BITWIDTH> temp_word = 0;

    // storage""
    CHUNK_PACK_LOOP:
        for (int k = 0; k < PACK_FACTOR; ++k)
        {
#pragma HLS UNROLL

            // NOTE: translated from Chinese (details omitted).

            // NOTE: translated from Chinese (details omitted).
            const int vector_index = j * PACK_FACTOR + k;

            // Boundary check:.
            if (vector_index < ELEMENT_NUM)
            {
                // (chunk).
                ap_int<ARRAY_BITWIDTH> chunk = src_vec[vector_index];
                // NOTE: translated from Chinese (details omitted).
                // k [k*ARRAY_BITWIDTH, (k+1)*ARRAY_BITWIDTH - 1] .
                temp_word.range((k + 1) * ARRAY_BITWIDTH - 1, k * ARRAY_BITWIDTH) = chunk;
            }
        }
        storage_vec[j] = temp_word;
    }
}

static ap_ufixed<32, 0> pow2_fixed(int exponent)
{
    // e 2^e .
    // ap_ufixed<32, 0> , bit 31 2^-1, bit 30 2^-2, .
    // 2^e , '1' (32 - 1 + e) = 31 + e.

    ap_uint<32> temp = 0; // NOTE: translated from Chinese (details omitted).

    // NOTE: translated from Chinese (details omitted).
    if (exponent < 0 && exponent >= -32)
    {
        // '1'
        int bit_index = 32 + exponent;
        // [] .set() 1, HLS
        temp.set(bit_index, 1);
    }
    ap_ufixed<32, 0> result;

    Log("temp: %u\n", temp.to_uint());
    result.range(31, 0) = temp.range(31, 0);
    Log("result: %f\n", result.to_float());
    return result;
}

int log_round(ap_ufixed<32, 0> x)
{
#pragma HLS INLINE
    int big = ap_fixed_log2(x);

    // 2:
    // :x >= 1.5 * 2^big
    // :x >= 2^big + (2^big >> 1)
    ap_ufixed<32, 0> two_pow_big = pow2_fixed(big);

    ap_ufixed<32, 0> threshold = two_pow_big + (two_pow_big >> 1);
    // , (mask)
    bool extra_mask = (x >= threshold);
    // 3: (x ),,
    int result_int = big;
    if (extra_mask)
    {
        result_int = big + 1;
    }
    // x1,log2(x),
    return -result_int;
}
ap_fixed<32, 1> int_exp(ap_int<8> x_int_in)
{

    float result_float = hls::exp(x_int_in.to_float());
    ap_fixed<32, 1> result = result_float;
    return result;
}

// /*
//  * @brief Implements four 4x4 multiplications on a single DSP using the
//  *        "Approximate Correction" method from the "DSP-Packing" paper.
//  *
//  * This function performs the following logical operations in one clock cycle:
//  *   - r00 = a0 * w0
//  *   - r10 = a1 * w0
//  *   - r01 = a0 * w1
//  *   - r11 = a1 * w1
//  *
//  * @param a0      Input operand, 4-bit unsigned
//  * @param a1      Input operand, 4-bit unsigned
//  * @param w0      Input operand, 4-bit signed
//  * @param w1      Input operand, 4-bit signed
//  * @param r00     Output result (a0*w0), 8-bit signed
//  * @param r10     Output result (a1*w0), 8-bit signed
//  * @param r01     Output result (a0*w1), 8-bit signed
//  * @param r11     Output result (a1*w1), 8-bit signed
//  */
// void int4_packing(
//     ap_uint<4> a0,
//     ap_uint<4> a1,
//     ap_int<4>  w0,
//     ap_int<4>  w1,
//     ap_int<8>& r00,
//     ap_int<8>& r10,
//     ap_int<8>& r01,
//     ap_int<8>& r11
// ) {
//     // Define constants based on the INT4-packing scheme described in the paper
//     // Padding delta = 3, so total spacing between results is 4+4+3=11 bits.
//     constexpr int OFFSET_A1 = 11;
//     constexpr int OFFSET_W1 = 22;

//     // Offsets for extracting results from the final product
//     constexpr int OFFSET_R10 = 11; // Result a1*w0
//     constexpr int OFFSET_R01 = 22; // Result a0*w1
//     constexpr int OFFSET_R11 = 33; // Result a1*w1
//     // --- Step 1: Pack the inputs into larger operands for the DSP ---
//     // Pack a0 and a1 into an 18-bit operand for the DSP's B port
//     // B = a1 << 11 | a0
//     ap_uint<18> packed_a = (ap_uint<18>(a1) << OFFSET_A1) | a0;

//     // Pack w0 and w1 for the DSP's pre-adder (A and D ports, 27-bit)
//     // pre_adder_out = w1 << 22 + w0
//     ap_int<27> preadd_result;
//     preadd_result.range(21, 0) = w0;
//     preadd_result.range(26, 22) = w1;

//     // --- Step 2: Calculate the Approximate Correction Term ---
//     // According to the paper, the correction term is added to anticipate and
//     // fix the rounding error. It adds the sign bit of the lower-order term.
//     // This term will be fed into the DSP's C port (48-bit).
//     ap_uint<48> correction_term = 0;

//     // The sign of the term at offset 0 (a0*w0) affects the term at offset 11 (a1*w0).
//     // The sign of the term at offset 11 (a1*w0) affects the term at offset 22 (a0*w1).
//     // The sign of the term at offset 22 (a0*w1) affects the term at offset 33 (a1*w1).
//     // As a and a1 are unsigned, the signs depend only on w0 and w1.
//     bool sign_w0 = w0[3]; // MSB is the sign bit for a 4-bit signed number
//     bool sign_w1 = w1[3];

//     // Correction for r10 at offset 11 (depends on sign of w0)
//     correction_term.set_bit(OFFSET_R10, sign_w0);

//     // Correction for r01 at offset 22 (depends on sign of w0)
//     correction_term.set_bit(OFFSET_R01, sign_w0);

//     // Correction for r11 at offset 33 (depends on sign of w1)
//     correction_term.set_bit(OFFSET_R11, sign_w1);

//     // --- Step 3: Perform the core DSP operation (P = B * (A+D) + C) ---
//     // We create an intermediate variable for the multiplication part
//     // so we can explicitly bind it to a DSP using the pragma.
//     ap_int<45> product = packed_a * preadd_result; // 18-bit * 27-bit = 45-bit

//     // *** This is the key pragma ***
//     // It tells the HLS tool to implement the 'product' calculation
//     // using a hardware DSP block (like DSP48E2).
//     #pragma HLS BIND_OP variable=product op=mul impl=dsp

//     // The final addition will be automatically mapped to the same DSP's accumulator.
//     ap_int<48> p_result = product + correction_term;

//     // --- Step 4: Unpack the individual results from the 48-bit final product ---
//     // Extract the 8-bit results from their respective bit positions.
//     r00 = p_result.range(7, 0);          // a0 * w0
//     r10 = p_result.range(OFFSET_R10 + 7, OFFSET_R10); // a1 * w0
//     r01 = p_result.range(OFFSET_R01 + 7, OFFSET_R01); // a0 * w1
//     r11 = p_result.range(OFFSET_R11 + 7, OFFSET_R11); // a1 * w1
// }

/**
 * @brief () DSP int4 * int4 ,.
 *
 * a0*w0, a1*w0, a0*w1, a1*w1, 4.
 */
void int4_packing(
    ap_int<4> a0, // <--- ap_int<4>
    ap_int<4> a1, // <--- ap_int<4>
    ap_int<4> w0,
    ap_int<4> w1,
    ap_int<8> &r00, // a0 * w0
    ap_int<8> &r10, // a1 * w0
    ap_int<8> &r01, // a0 * w1
    ap_int<8> &r11  // a1 * w1
)
{
#pragma HLS INLINE

    constexpr int OFFSET_A1 = 11;
    constexpr int OFFSET_W1 = 22;
    constexpr int OFFSET_R10 = 11;
    constexpr int OFFSET_R01 = 22;
    constexpr int OFFSET_R11 = 33;

    // NOTE: translated from Chinese (details omitted).
    // a0 a1.
    // HLSDSP,fabric.
    ap_int<18> packed_a = (ap_int<18>(a1) << OFFSET_A1) + a0;
#pragma HLS BIND_OP variable = packed_a op = add impl = fabric
    // w0 w1 ,,.
    ap_int<27> packed_w = (ap_int<27>(w1) << OFFSET_W1) + w0;
#pragma HLS BIND_OP variable = packed_w op = add impl = fabric

    // NOTE: translated from Chinese (details omitted).
    // w , a .
    // a * w , a w (/,).
    ap_uint<48> correction_term = 0;

    bool sign_a0 = a0[3];
    bool sign_a1 = a1[3];
    bool sign_w0 = w0[3];
    bool sign_w1 = w1[3];

    // r10 a1*w0
    if (sign_a1 != sign_w0)
        correction_term.set_bit(OFFSET_R10, 1);

    // r01 a0*w1 (:)
    if (sign_a0 != sign_w1)
        correction_term.set_bit(OFFSET_R01, 1);

    // r11 a1*w1
    if (sign_a1 != sign_w1)
        correction_term.set_bit(OFFSET_R11, 1);

    // --- DSP () ---
    ap_int<45> product = packed_a * packed_w;
#pragma HLS BIND_OP variable = product op = mul impl = dsp

    ap_int<48> p_result = product + correction_term;

    r00 = p_result.range(7, 0);
    r10 = p_result.range(OFFSET_R10 + 7, OFFSET_R10);
    r01 = p_result.range(OFFSET_R01 + 7, OFFSET_R01);
    r11 = p_result.range(OFFSET_R11 + 7, OFFSET_R11);
}

/**
 * @brief Implements two 8x8 multiplications on a single DSP block (INT8-packing).
 *
 * This function performs the following logical operations in one clock cycle:
 *   - r0 = a0 * w0
 *   - r1 = a0 * w1
 * The input 'a0' is shared between the two multiplications.
 *
 * @param a0      Shared input operand, 8-bit signed
 * @param w0      Input operand, 8-bit signed
 * @param w1      Input operand, 8-bit signed
 * @param r0      Output result (a0*w0), 16-bit signed
 * @param r1      Output result (a0*w1), 16-bit signed
 */
void int8_packing(
    ap_int<8> a0,
    ap_int<8> w0,
    ap_int<8> w1,
    ap_int<16> &r0,
    ap_int<16> &r1)
{
    const int OFFSET_W1 = 16;
    const int OFFSET_R1 = 16;
    // --- Step 1: Pack the inputs for the DSP ---
    // The shared operand 'a0' can be directly fed to the DSP's 18-bit B port.
    ap_int<18> dsp_b_port = a0;

    // Pack 'w0' and 'w1' for the DSP's pre-adder (A+D) path.
    // The structure is (w1 << 16) + w0.
    // 'w0' is fed to the A port, and 'w1' (shifted) is fed to the D port.
    ap_int<27> preadd_result;
    preadd_result.range(15, 0) = w0;
    preadd_result.range(26, 16) = w1;

    // --- Step 2: Perform the core DSP operation (P = B * (A+D)) ---
    // The multiplication of the packed operands will produce a packed result.
    // P = a0 * (w1 << 16 + w0) = (a0*w1 << 16) + (a0*w0)
    ap_int<45> packed_product = dsp_b_port * preadd_result; // 18-bit * 27-bit -> 45-bit

// *** Bind the multiplication to a DSP hard block ***
#pragma HLS BIND_OP variable = packed_product op = mul impl = dsp

    r0 = packed_product.range(15, 0);
    r1 = packed_product.range(OFFSET_R1 + 15, OFFSET_R1);
}

template <int ARRAY_SIZE>
void dual_dot_product_int8(
    const ap_int<8> a[ARRAY_SIZE],
    const ap_int<8> b[ARRAY_SIZE],
    const ap_int<8> w[ARRAY_SIZE],
    int &a_result,
    int &b_result)
{
// Apply pragmas to partition input arrays for full parallel access.
#pragma HLS ARRAY_PARTITION variable = a complete
#pragma HLS ARRAY_PARTITION variable = b complete
#pragma HLS ARRAY_PARTITION variable = w complete

    // Initialize accumulators for the two dot products.
    // Using a wider type to prevent overflow during summation.
    ap_int<32> acc_a = 0;
    ap_int<32> acc_b = 0;

// Process the vectors in a loop.
DOT_PRODUCT_LOOP:
    for (int i = 0; i < ARRAY_SIZE; ++i)
    {
// *** This pragma fully unrolls the loop. ***
// It creates ARRAY_SIZE parallel hardware instances of the loop body.
#pragma HLS UNROLL

        ap_int<16> mul_res_a;
        ap_int<16> mul_res_b;

        // In each unrolled instance, call the helper function.
        // HLS will instantiate ARRAY_SIZE DSPs (or reuse them if pipelined).
        int8_packing(a[i], b[i], w[i], mul_res_a, mul_res_b);

        // Accumulate the partial products in the fabric.
        acc_a += mul_res_a;
        acc_b += mul_res_b;
    }

    // Assign the final accumulated values to the output ports.
    a_result = acc_a;
    b_result = acc_b;
}

void dot_product_block(
    const ap_int<8> local_a[BLOCK_SIZE],
    const ap_int<8> local_b[BLOCK_SIZE],
    const ap_int<8> local_w[BLOCK_SIZE],
    int local_res_a[BLOCK_SIZE],
    int local_res_b[BLOCK_SIZE])
{
    // NOTE: translated from Chinese (details omitted).
    // NOTE: translated from Chinese (details omitted).
    #pragma HLS INLINE OFF
    #pragma HLS ARRAY_PARTITION variable=local_a complete
    #pragma HLS ARRAY_PARTITION variable=local_b complete
    #pragma HLS ARRAY_PARTITION variable=local_w complete
    #pragma HLS ARRAY_PARTITION variable=local_res_a complete
    #pragma HLS ARRAY_PARTITION variable=local_res_b complete
    // , Block
    // NOTE: translated from Chinese (details omitted).
    
    BLOCK_LOOP:
    for (int k = 0; k < BLOCK_SIZE; ++k) {
        #pragma HLS UNROLL
        
        ap_int<16> r0, r1;
        // DSP
        int8_packing(local_a[k], local_b[k], local_w[k], r0, r1);
        
        // NOTE: translated from Chinese (details omitted).
        local_res_a[k] = r0;
        local_res_b[k] = r1;
    }
}

// =========================================================
// NOTE: translated from Chinese (details omitted).
// =========================================================
template <int ARRAY_SIZE>
void dual_dot_product_int8_array_v2(
    const ap_int<8> a[ARRAY_SIZE],
    const ap_int<8> b[ARRAY_SIZE],
    const ap_int<8> w[ARRAY_SIZE],
    int a_result[ARRAY_SIZE],
    int b_result[ARRAY_SIZE])
{
    // NOTE: translated from Chinese (details omitted).
    #pragma HLS ARRAY_PARTITION variable = a complete
    #pragma HLS ARRAY_PARTITION variable = b complete
    #pragma HLS ARRAY_PARTITION variable = w complete
    #pragma HLS ARRAY_PARTITION variable = a_result complete
    #pragma HLS ARRAY_PARTITION variable = b_result complete

    // Block ()
    const int NUM_BLOCKS = ARRAY_SIZE / BLOCK_SIZE;

    // ------------------------------------------------------
    // NOTE: translated from Chinese (details omitted).
    // ------------------------------------------------------
    INSTANTIATION_LOOP:
    for (int i = 0; i < NUM_BLOCKS; ++i)
    {
        // Unroll this loop, NUM_BLOCKS compute_block
        #pragma HLS UNROLL

        // -----------------------------------------------
        // NOTE: translated from Chinese (details omitted).
        // -----------------------------------------------
        // NOTE: translated from Chinese (details omitted).
        ap_int<8> blk_a[BLOCK_SIZE];
        ap_int<8> blk_b[BLOCK_SIZE];
        ap_int<8> blk_w[BLOCK_SIZE];
        int blk_res_a[BLOCK_SIZE];
        int blk_res_b[BLOCK_SIZE];
        
        // ,HLS
        #pragma HLS ARRAY_PARTITION variable=blk_a complete
        #pragma HLS ARRAY_PARTITION variable=blk_b complete
        #pragma HLS ARRAY_PARTITION variable=blk_w complete
        #pragma HLS ARRAY_PARTITION variable=blk_res_a complete
        #pragma HLS ARRAY_PARTITION variable=blk_res_b complete

        // 1. : ->
        // NOTE: translated from Chinese (details omitted).
        WIRE_IN_LOOP:
        for(int k=0; k<BLOCK_SIZE; k++) {
            #pragma HLS UNROLL
            int global_idx = i * BLOCK_SIZE + k;
            blk_a[k] = a[global_idx];
            blk_b[k] = b[global_idx];
            blk_w[k] = w[global_idx];
        }

        // 2. ()
        // INLINE OFF,
        dot_product_block(blk_a, blk_b, blk_w, blk_res_a, blk_res_b);

        // 3. : ->
        WIRE_OUT_LOOP:
        for(int k=0; k<BLOCK_SIZE; k++) {
            #pragma HLS UNROLL
            int global_idx = i * BLOCK_SIZE + k;
            a_result[global_idx] = blk_res_a[k];
            b_result[global_idx] = blk_res_b[k];
        }
    }
}


template <int ARRAY_SIZE>
void dual_dot_product_int8_array(
    const ap_int<8> a[ARRAY_SIZE],
    const ap_int<8> b[ARRAY_SIZE],
    const ap_int<8> w[ARRAY_SIZE],
    int a_result[ARRAY_SIZE],
    int b_result[ARRAY_SIZE])
{
// Apply pragmas to partition input arrays for full parallel access.
#pragma HLS ARRAY_PARTITION variable = a complete
#pragma HLS ARRAY_PARTITION variable = b complete
#pragma HLS ARRAY_PARTITION variable = w complete

    // Initialize accumulators for the two dot products.
    // Using a wider type to prevent overflow during summation.
    ap_int<32> acc_a = 0;
    ap_int<32> acc_b = 0;

// Process the vectors in a loop.
DOT_PRODUCT_LOOP:
    for (int i = 0; i < ARRAY_SIZE; ++i)
    {
// *** This pragma fully unrolls the loop. ***
// It creates ARRAY_SIZE parallel hardware instances of the loop body.
#pragma HLS UNROLL

        ap_int<16> mul_res_a;
        ap_int<16> mul_res_b;

        // In each unrolled instance, call the helper function.
        // HLS will instantiate ARRAY_SIZE DSPs (or reuse them if pipelined).
        int8_packing(a[i], b[i], w[i], mul_res_a, mul_res_b);

        // Accumulate the partial products in the fabric.
        a_result[i] = mul_res_a;
        b_result[i] = mul_res_b;
    }
}




// Template function: keep ARRAY_SIZE and II as compile-time constants
template<int ARRAY_SIZE, int II>
void dual_dot_product_int8_array_II(
    const ap_int<8> a[ARRAY_SIZE],
    const ap_int<8> b[ARRAY_SIZE],
    const ap_int<8> w[ARRAY_SIZE],
    int a_result[ARRAY_SIZE],
    int b_result[ARRAY_SIZE])
{
    constexpr int UNROLL = ceildiv(ARRAY_SIZE, II);

    // Fully partition to support parallel access (keep original style)
#pragma HLS ARRAY_PARTITION variable = a complete
#pragma HLS ARRAY_PARTITION variable = b complete
#pragma HLS ARRAY_PARTITION variable = w complete
#pragma HLS ARRAY_PARTITION variable = a_result complete
#pragma HLS ARRAY_PARTITION variable = b_result complete

stride_loop:
    for (int stride = 0; stride < II; ++stride) {
#pragma HLS PIPELINE II = 1
    unroll_loop:
        for (int j = 0; j < UNROLL; ++j) {
#pragma HLS UNROLL
            const int idx = j * II + stride;
            if (idx < ARRAY_SIZE) {
                // int8_packing, a[idx]*w[idx] b[idx]*w[idx]
                ap_int<16> r0, r1;
                int8_packing(a[idx], b[idx], w[idx], r0, r1);
                a_result[idx] = (int) r0;
                b_result[idx] = (int) r1;
            }
        }
    }
}


template <int ARRAY_SIZE>
void quad_dot_product_int4(
    const ap_int<4> a[ARRAY_SIZE],
    const ap_int<4> b[ARRAY_SIZE],
    const ap_int<4> w1[ARRAY_SIZE],
    const ap_int<4> w2[ARRAY_SIZE],
    int &aw1_result,
    int &aw2_result,
    int &bw1_result,
    int &bw2_result)
{
// Apply array partition pragmas for fully parallel access
#pragma HLS ARRAY_PARTITION variable = a complete
#pragma HLS ARRAY_PARTITION variable = b complete
#pragma HLS ARRAY_PARTITION variable = w1 complete
#pragma HLS ARRAY_PARTITION variable = w2 complete

    // NOTE: translated from Chinese (details omitted).
    ap_int<32> acc_aw1 = 0;
    ap_int<32> acc_aw2 = 0;
    ap_int<32> acc_bw1 = 0;
    ap_int<32> acc_bw2 = 0;

// NOTE: translated from Chinese (details omitted).
QUAD_DOT_PRODUCT_LOOP:
    for (int i = 0; i < ARRAY_SIZE; ++i)
    {
// Fully unroll the loop to instantiate parallel hardware per i
#pragma HLS UNROLL

        // Used to store a single int4_packing
        ap_int<8> partial_aw1, partial_bw1, partial_aw2, partial_bw2;

        // Call the provided,  int4_packing .
        // Mapping is as follows:
        // a[i]  -> a0, b[i]  -> a1
        // w1[i] -> w0, w2[i] -> w1
        //
        // Corresponding outputs are:
        // r00 = a0*w0 = a[i]*w1[i] -> partial_aw1
        // r10 = a1*w0 = b[i]*w1[i] -> partial_bw1
        // r01 = a0*w1 = a[i]*w2[i] -> partial_aw2
        // r11 = a1*w1 = b[i]*w2[i] -> partial_bw2
        int4_packing(a[i], b[i], w1[i], w2[i], partial_aw1, partial_bw1, partial_aw2, partial_bw2);

        // Accumulate using an adder tree in FPGA fabric
        acc_aw1 += partial_aw1;
        acc_aw2 += partial_aw2;
        acc_bw1 += partial_bw1;
        acc_bw2 += partial_bw2;
    }

    // Assign the final accumulated results to the output ports
    aw1_result = acc_aw1;
    aw2_result = acc_aw2;
    bw1_result = acc_bw1;
    bw2_result = acc_bw2;
}


template <int ARRAY_SIZE>
void quad_dot_product_int4_array(
    const ap_int<4> a[ARRAY_SIZE],
    const ap_int<4> b[ARRAY_SIZE],
    const ap_int<4> w1[ARRAY_SIZE],
    const ap_int<4> w2[ARRAY_SIZE],
    int aw1_result[ARRAY_SIZE],
    int aw2_result[ARRAY_SIZE],
    int bw1_result[ARRAY_SIZE],
    int bw2_result[ARRAY_SIZE])
{
// Apply array partition pragmas for fully parallel access
#pragma HLS ARRAY_PARTITION variable = a complete
#pragma HLS ARRAY_PARTITION variable = b complete
#pragma HLS ARRAY_PARTITION variable = w1 complete
#pragma HLS ARRAY_PARTITION variable = w2 complete
#pragma HLS ARRAY_PARTITION variable = aw1_result complete
#pragma HLS ARRAY_PARTITION variable = aw2_result complete
#pragma HLS ARRAY_PARTITION variable = bw1_result complete
#pragma HLS ARRAY_PARTITION variable = bw2_result complete
// NOTE: translated from Chinese (details omitted).
QUAD_DOT_PRODUCT_LOOP:
    for (int i = 0; i < ARRAY_SIZE; ++i)
    {
// Fully unroll the loop to instantiate parallel hardware per i
#pragma HLS UNROLL

        // Used to store a single int4_packing
        ap_int<8> partial_aw1, partial_bw1, partial_aw2, partial_bw2;

        // Call the provided,  int4_packing .
        // Mapping is as follows:
        // a[i]  -> a0, b[i]  -> a1
        // w1[i] -> w0, w2[i] -> w1
        //
        // Corresponding outputs are:
        // r00 = a0*w0 = a[i]*w1[i] -> partial_aw1
        // r10 = a1*w0 = b[i]*w1[i] -> partial_bw1
        // r01 = a0*w1 = a[i]*w2[i] -> partial_aw2
        // r11 = a1*w1 = b[i]*w2[i] -> partial_bw2
        int4_packing(a[i], b[i], w1[i], w2[i], partial_aw1, partial_bw1, partial_aw2, partial_bw2);

        // Accumulate using an adder tree in FPGA fabric
        aw1_result[i]= partial_aw1;
        aw2_result[i]= partial_aw2;
        bw1_result[i]= partial_bw1;
        bw2_result[i]= partial_bw2;
    }
}


template<int D>
int reduce_sum(int array[D]) {
    int sum = 0;
    for (int i = 0; i < D; i++) {
#pragma HLS UNROLL
        sum += array[i];
    }
    return sum;
}

/**
 * @brief "",.
 *
 * ,
 * ,DATAFLOW.
 */
template <int N>
void pad_stream_producer(
    hls::stream<parallel_t> &stream1,
    hls::stream<parallel_t> &stream2)
{
producer_loop:
    for (int i = 0; i < N; ++i)
    {
#pragma HLS PIPELINE II = 1
        parallel_t temp_vec = i;
        stream1.write(temp_vec);
        stream2.write(temp_vec);
    }
}
template <int N>
void pad_stream_sink(
    hls::stream<parallel_t> &stream1,
    hls::stream<parallel_t> &stream2)
{
sink_loop:
    for (int i = 0; i < N; ++i)
    {
#pragma HLS LOOP_TRIPCOUNT min = N max = N
#pragma HLS PIPELINE II = 1
        // NOTE: translated from Chinese (details omitted).
        stream1.read();
        stream2.read();
    }
}

// NOTE: translated from Chinese (details omitted).
template<int N, typename T, int AXIS_WIDTH>
void load_1d_array_from_stream(hls::stream<ap_axiu<AXIS_WIDTH, 0, 0, 0>> &stream, T *arr) {
    // NOTE: translated from Chinese (details omitted).
    // NOTE: translated from Chinese (details omitted).
    for (int i = 0; i < N; ++i) {
#pragma HLS PIPELINE
        arr[i] = i; // NOTE: translated from Chinese (details omitted).
    }
}

template <int T_AXIS_DATA_WIDTH, int T_WEIGHT_ROWS, int T_WEIGHT_COLS, int T_WEIGHT_BITWIDTH>
void load_weights_from_stream1(
    hls::stream<ap_axiu<T_AXIS_DATA_WIDTH, 0, 0, 0>> &weight_stream,
    ap_int<T_WEIGHT_BITWIDTH> weight[T_WEIGHT_ROWS][T_WEIGHT_COLS])
{
    // AXI
    const int ELEMS_PER_PACKET = T_AXIS_DATA_WIDTH / T_WEIGHT_BITWIDTH;
    
    // NOTE: translated from Chinese (details omitted).
    const int TOTAL_ELEMENTS = T_WEIGHT_ROWS * T_WEIGHT_COLS;
    
    // Stream ()
    const int NUM_PACKETS = (TOTAL_ELEMENTS + ELEMS_PER_PACKET - 1) / ELEMS_PER_PACKET;

    // NOTE: translated from Chinese (details omitted).
    int global_idx = 0;

LOAD_LOOP:
    for (int i = 0; i < NUM_PACKETS; i++)
    {
#pragma HLS PIPELINE II = 1

        // 1. ( 512-bit)
        ap_axiu<T_AXIS_DATA_WIDTH, 0, 0, 0> packet = weight_stream.read();

        // 2. (Unroll)
        // NOTE: translated from Chinese (details omitted).
    UNPACK_LOOP:
        for (int k = 0; k < ELEMS_PER_PACKET; k++)
        {
#pragma HLS UNROLL

            // Boundary check:
            if (global_idx >= TOTAL_ELEMENTS) break;

            // NOTE: translated from Chinese (details omitted).
            int lo = k * T_WEIGHT_BITWIDTH;
            int hi = lo + T_WEIGHT_BITWIDTH - 1;
            ap_int<T_WEIGHT_BITWIDTH> w_val = packet.data.range(hi, lo);

            // NOTE: translated from Chinese (details omitted).
            // T_WEIGHT_COLS ,HLS /
            int r = global_idx / T_WEIGHT_COLS;
            int c = global_idx % T_WEIGHT_COLS;

            // BRAM
            // : II=1,weight Partition
            weight[r][c] = w_val;

            global_idx++;
        }
    }
}




template <int T_AXIS_DATA_WIDTH, int T_WEIGHT_ROWS, int T_WEIGHT_COLS, int T_WEIGHT_BITWIDTH>
void load_weights_from_stream(
    hls::stream<ap_axiu<T_AXIS_DATA_WIDTH, 0, 0, 0>> &weight_stream,
    ap_int<T_WEIGHT_BITWIDTH> weight[T_WEIGHT_ROWS][T_WEIGHT_COLS])
{
    const int ELEMS_PER_PACKET = T_AXIS_DATA_WIDTH / T_WEIGHT_BITWIDTH;

LOAD_LOOP:
    for (int i = 0; i < T_WEIGHT_ROWS; i++) {
#pragma HLS PIPELINE II=1

        ap_axiu<T_AXIS_DATA_WIDTH, 0, 0, 0> pkt = weight_stream.read();

    WRITE_COL:
        for (int k = 0; k < T_WEIGHT_COLS; k++) {
#pragma HLS UNROLL
            int lo = k * T_WEIGHT_BITWIDTH;
            int hi = lo + T_WEIGHT_BITWIDTH - 1;
            weight[i][k] = pkt.data.range(hi, lo);
        }
    }
}






template <
    int AXI_W,
    int ROWS,
    int COLS,
    int BW
>
void load_weights_axis_simple(
    hls::stream<ap_uint<AXI_W>> &in_stream,
    ap_int<BW> weight[ROWS][COLS]
)
{
    const int ELEMS_PER_BEAT = AXI_W / BW;

ROW_LOOP:
    for (int r = 0; r < ROWS; r++) {
#pragma HLS PIPELINE II=1

        ap_uint<AXI_W> data = in_stream.read();

    COL_LOOP:
        for (int c = 0; c < COLS; c++) {
#pragma HLS UNROLL
            int lo = c * BW;
            int hi = lo + BW - 1;
            weight[r][c] = data.range(hi, lo);
        }
    }
}
#define AXI_WIDTH   128
#define W_ROWS     32
#define W_COLS     16
#define W_BITWIDTH 8

void weight_load_top_simple(
    hls::stream<ap_uint<AXI_WIDTH>> &axis_in,
    hls::stream<int> &axis_out
)
{
#pragma HLS INTERFACE axis port=axis_in
#pragma HLS INTERFACE axis port=axis_out
#pragma HLS INTERFACE s_axilite port=return bundle=control

    static ap_int<W_BITWIDTH> weight_buf[W_ROWS][W_COLS];
#pragma HLS BIND_STORAGE variable=weight_buf type=RAM_T2P impl=BRAM
#pragma HLS ARRAY_PARTITION variable=weight_buf complete dim=2

    load_weights_axis_simple<
        AXI_WIDTH,
        W_ROWS,
        W_COLS,
        W_BITWIDTH
    >(axis_in, weight_buf);

    // dummy consume
ROW_LOOP:
    for (int r = 0; r < W_ROWS; r++) {
#pragma HLS PIPELINE II=1
        int acc = 0;
        for (int c = 0; c < W_COLS; c++) {
#pragma HLS UNROLL
            acc += weight_buf[r][c];
        }
        axis_out.write(acc);
    }
}


#endif //__COMMON_H
