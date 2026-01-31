#include "common.h"
#include "vit.h"

#include "LN.h"
#include "Intsoftmax.h"
#include "Gamma.h"
#include "Mat_Mul.h"
#include "GELU.h"

extern "C" {
void vit_block(hls::stream<hls::vector<int16_t, 192>> &in,
               hls::stream<hls::vector<int8_t, 192>> &out,
               const float in_scaling_factor, float *out_scaling_factor) {
#pragma HLS interface ap_fifo port = in depth = 197
#pragma HLS interface ap_fifo port = out depth = 197
#pragma HLS dataflow

    hls::stream<hls::vector<int8_t, 192>> ln_stm;
    hls::stream<hls::vector<int16_t, 192>> short_cut;
    I_LN(in, ln_stm, short_cut, norm_scaling1, norm_bias1, 0.0935317724943161);

    hls::stream<hls::vector<int8_t, 192>> outq;
    hls::stream<hls::vector<int8_t, 192>> outk;
    hls::stream<hls::vector<int8_t, 192>> outv;
    float qkv_scaling_factor;
    Matmul_Token_QKV_int(ln_stm, weight, bias, outq, outk, outv,
                         0.0935317724943161, 0.005253962706774473,
                         0.06704280525445938, &qkv_scaling_factor);

    hls::stream<hls::vector<int8_t, 197>> qkT_head0;
    hls::stream<hls::vector<int8_t, 197>> qkT_head1;
    hls::stream<hls::vector<int8_t, 197>> qkT_head2;
    hls::stream<hls::vector<int8_t, 197>> qkT_head3;
    hls::stream<hls::vector<int8_t, 197>> qkT_head4;
    hls::stream<hls::vector<int8_t, 197>> qkT_head5;
    float q_mul_kT_scaling_factor;
    Matmul_Q_KT(outq, outk, qkT_head0, qkT_head1, qkT_head2, qkT_head3,
                qkT_head4, qkT_head5, qkv_scaling_factor, qkv_scaling_factor,
                0.11653260886669159, &q_mul_kT_scaling_factor);

    hls::stream<hls::vector<int8_t, 197>> bias_head0;
    hls::stream<hls::vector<int8_t, 197>> bias_head1;
    hls::stream<hls::vector<int8_t, 197>> bias_head2;
    hls::stream<hls::vector<int8_t, 197>> bias_head3;
    hls::stream<hls::vector<int8_t, 197>> bias_head4;
    hls::stream<hls::vector<int8_t, 197>> bias_head5;
    float bias_add_scaling_factor;
    Mar_Add(qkT_head0, qkT_head1, qkT_head2, qkT_head3, qkT_head4, qkT_head5,
            rel_bias_0, rel_bias_1, rel_bias_2, rel_bias_3, rel_bias_4,
            rel_bias_5, bias_head0, bias_head1, bias_head2, bias_head3,
            bias_head4, bias_head5, &bias_add_scaling_factor);

    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head0;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head1;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head2;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head3;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head4;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head5;
    float shiftmax_scaling_factor;
    Shiftmax(bias_head0, bias_head1, bias_head2, bias_head3, bias_head4,
             bias_head5, shiftmax_head0, shiftmax_head1, shiftmax_head2,
             shiftmax_head3, shiftmax_head4, shiftmax_head5,
             bias_add_scaling_factor, &shiftmax_scaling_factor);

    hls::stream<hls::vector<int16_t, 192>> matmul_value;
    float matmul_value_scaling_factor;
    Matmul_V(shiftmax_head0, shiftmax_head1, shiftmax_head2, shiftmax_head3,
             shiftmax_head4, shiftmax_head5, matmul_value, outv,
             shiftmax_scaling_factor, qkv_scaling_factor, 0.0001589,
             &matmul_value_scaling_factor);

    hls::stream<hls::vector<int16_t, 192>> att_output;
    float att_output_scaling_factor;
    Matmul_Projection_int(matmul_value, project_weight, project_bias,
                          att_output, matmul_value_scaling_factor,
                          0.008480501361191273, 0.000092196,
                          &att_output_scaling_factor);

    hls::stream<hls::vector<int16_t, 192>> rc1_output;
    float rc1_output_scaling_factor;
    Residual_Connections(att_output, short_cut, rc1_output, gamma1,
                         9.219680941896513e-05, 0.08063104003667831,
                         0.0004783992771990597, 0.00037002883618697524,
                         out_scaling_factor);

    hls::stream<hls::vector<int8_t, 192>> ln2_stm;
    hls::stream<hls::vector<int16_t, 192>> short2_cut;
    float ln2_scaling_factor;
    I_LN64(rc1_output, ln2_stm, short2_cut, norm_scaling2, norm_bias2,
           0.22959689795970917, &ln2_scaling_factor);

    hls::stream<hls::vector<int8_t, 192>> mlp1_out0;
    hls::stream<hls::vector<int8_t, 192>> mlp1_out1;
    hls::stream<hls::vector<int8_t, 192>> mlp1_out2;
    hls::stream<hls::vector<int8_t, 192>> mlp1_out3;
    float mlp1_scaling_factor;
    MLP1(ln2_stm, ln2_scaling_factor, mlp_weight1_0, mlp_weight1_1,
         mlp_weight1_2, mlp_weight1_3, 0.004530517850071192, mlp_bias1_0,
         mlp_bias1_1, mlp_bias1_2, mlp_bias1_3, 0.1340145468711853, mlp1_out0,
         mlp1_out1, mlp1_out2, mlp1_out3, &mlp1_scaling_factor);

    hls::stream<hls::vector<int8_t, 192>> gelu_out0;
    hls::stream<hls::vector<int8_t, 192>> gelu_out1;
    hls::stream<hls::vector<int8_t, 192>> gelu_out2;
    hls::stream<hls::vector<int8_t, 192>> gelu_out3;
    float gelu_scaling_factor;
    GELU(mlp1_out0, mlp1_out1, mlp1_out2, mlp1_out3, gelu_out0, gelu_out1,
         gelu_out2, gelu_out3, mlp1_scaling_factor, 0.12965792417526245,
         &gelu_scaling_factor);
}

void vit_block_(hls::stream<hls::vector<int16_t, 192>> &in,
                hls::stream<hls::vector<int16_t, 192>> &out,
                const float in_scaling_factor, float *out_scaling_factor) {
#pragma HLS interface ap_fifo port = in depth = 197
#pragma HLS interface ap_fifo port = out depth = 197
#pragma HLS dataflow

    hls::stream<hls::vector<int8_t, 192>> ln_stm;
    hls::stream<hls::vector<int16_t, 192>> short_cut;
    I_LN(in, ln_stm, short_cut, norm_scaling1, norm_bias1, 0.0935317724943161);

    hls::stream<hls::vector<int8_t, 192>> outq;
    hls::stream<hls::vector<int8_t, 192>> outk;
    hls::stream<hls::vector<int8_t, 192>> outv;
    float qkv_scaling_factor;
    Matmul_Token_QKV_int(ln_stm, weight, bias, outq, outk, outv,
                         0.0935317724943161, 0.005253962706774473,
                         0.06704280525445938, &qkv_scaling_factor);

    hls::stream<hls::vector<int8_t, 197>> qkT_head0;
    hls::stream<hls::vector<int8_t, 197>> qkT_head1;
    hls::stream<hls::vector<int8_t, 197>> qkT_head2;
    hls::stream<hls::vector<int8_t, 197>> qkT_head3;
    hls::stream<hls::vector<int8_t, 197>> qkT_head4;
    hls::stream<hls::vector<int8_t, 197>> qkT_head5;
    float q_mul_kT_scaling_factor;
    Matmul_Q_KT(outq, outk, qkT_head0, qkT_head1, qkT_head2, qkT_head3,
                qkT_head4, qkT_head5, qkv_scaling_factor, qkv_scaling_factor,
                0.11653260886669159, &q_mul_kT_scaling_factor);

    hls::stream<hls::vector<int8_t, 197>> bias_head0;
    hls::stream<hls::vector<int8_t, 197>> bias_head1;
    hls::stream<hls::vector<int8_t, 197>> bias_head2;
    hls::stream<hls::vector<int8_t, 197>> bias_head3;
    hls::stream<hls::vector<int8_t, 197>> bias_head4;
    hls::stream<hls::vector<int8_t, 197>> bias_head5;
    float bias_add_scaling_factor;
    Mar_Add(qkT_head0, qkT_head1, qkT_head2, qkT_head3, qkT_head4, qkT_head5,
            rel_bias_0, rel_bias_1, rel_bias_2, rel_bias_3, rel_bias_4,
            rel_bias_5, bias_head0, bias_head1, bias_head2, bias_head3,
            bias_head4, bias_head5, &bias_add_scaling_factor);

    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head0;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head1;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head2;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head3;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head4;
    hls::stream<hls::vector<uint16_t, 197>> shiftmax_head5;
    float shiftmax_scaling_factor;
    Shiftmax(bias_head0, bias_head1, bias_head2, bias_head3, bias_head4,
             bias_head5, shiftmax_head0, shiftmax_head1, shiftmax_head2,
             shiftmax_head3, shiftmax_head4, shiftmax_head5,
             bias_add_scaling_factor, &shiftmax_scaling_factor);

    Matmul_V(shiftmax_head0, shiftmax_head1, shiftmax_head2, shiftmax_head3,
             shiftmax_head4, shiftmax_head5, out, outv, shiftmax_scaling_factor,
             qkv_scaling_factor, 0.0001589, out_scaling_factor);
}
}
/*
void block(const int16_t x1[197][192], const scale_t x1_scale,
           int16_t out[197][192], scale_t* out_scale) {
#pragma HLS ARRAY_PARTITION variable = x1 type = block dim = 2 factor = 192
#pragma HLS ARRAY_PARTITION variable = out type = block dim = 2 factor = 192

    int8_t ln_out[197][192];
    float ln_scale;
    // I_LayerNormal(x1, ln_out, norm_scaling1, 0.0935317724943161,
norm_bias1,
    //              &ln_scale);

    int16_t att_output[197][192];
    scale_t att_scale;
    Multi_Attention(ln_out, (scale_t)ln_scale, q_weight, q_bias, k_weight,
                    k_bias, v_weight, v_bias, 0.005253962706774473,
                    project_weight, project_bias, att_output, &att_scale);

    int16_t rc1_output[197][192];
    scale_t rc1_scale;
    Residual_Connections(att_output, gamma1, 9.219680941896513e-05,
                         0.08063104003667831, x1, 0.0004783992771990597,
                         0.00037002883618697524, rc1_output, &rc1_scale);

    int8_t ln_out2[197][192];
    float ln_scale2;
    I_LayerNormal64(rc1_output, ln_out2, norm_scaling2, 0.22959689795970917,
                    norm_bias2, &ln_scale2);

    int8_t mlp1[197][768];
    scale_t mlp1_scale;
    MLP1(ln_out2, ln_scale2, mlp_weight1, 0.004530517850071192, mlp_bias1,
         0.1340145468711853, mlp1, &mlp1_scale);

    int8_t gelu_out[197][768];
    float gelu_scale;
    GELU(mlp1, mlp1_scale, 0.12965792417526245, &gelu_scale, gelu_out);

    int16_t mlp2[197][192];
    scale_t mlp2_scale;
    MLP2(gelu_out, gelu_scale, mlp_weight2, 0.0039048613980412483,
mlp_bias2, 0.0003720960521604866, mlp2, &mlp2_scale);

    Residual_Connections(
        mlp2, gamma2, 0.0003550373367033899, 0.09810463339090347,
rc1_output, 0.00037002883618697524, 0.0003550373367033899, out, out_scale);
}
*/
