/* Batch-of-4 NEON sparse RNN — processes 4 samples simultaneously */
/* Model: MicroRNN_MC, hidden_dim=32, input=40, output=3, ReLU activation */
/* Non-zero weights: W_ih=73, W_hh=140, W_out=33, total=246 */
/*
 * Key optimization: Since each sample's timesteps are sequential (data dependency),
 * we can't parallelize across timesteps. But we CAN parallelize across samples:
 * process 4 samples at once using NEON float32x4 vectors, where each lane is
 * a different sample. Same weights, different inputs -> perfect SIMD.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#define HIDDEN_DIM 32
#define INPUT_DIM 40
#define OUTPUT_DIM 3
#define SEQ_LEN 100
#define STRIDE (SEQ_LEN * INPUT_DIM)

/* Single-sample predict (for remainder / logits) */
static inline __attribute__((always_inline))
int sparse_rnn_predict_single(const float *__restrict__ input) {
    register float h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,h6=0,h7=0;
    register float h8=0,h9=0,h10=0,h11=0,h12=0,h13=0,h14=0,h15=0;
    register float h16=0,h17=0,h18=0,h19=0,h20=0,h21=0,h22=0,h23=0;
    register float h24=0,h25=0,h26=0,h27=0,h28=0,h29=0,h30=0,h31=0;

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *x = input + t * INPUT_DIM;
        float a0 = 1.18899224e-02f * x[2] + (-2.83738673e-01f) * x[3] + (-7.78024793e-01f) * h0 + (-9.10427690e-01f) * h3 + 7.78722391e-02f * h5 + (-5.10627450e-03f) * h6 + (-1.09060240e+00f) * h8 + 3.92868936e-01f * h12 + (-1.88545331e-01f) * h20 + 5.71756303e-01f * h29;
        float a1 = 1.33904234e-01f * x[5] + 7.44579375e-01f * x[27] + 5.78704894e-01f * h16 + 3.18350643e-01f * h17 + 1.04898356e-01f * h24 + 2.23037377e-01f * h29 + (-5.18617988e-01f) * h30;
        float a2 = 4.78711754e-01f * h8 + 7.82712042e-01f * h27;
        float a3 = (-1.64158249e+00f) * x[1] + (-8.85393083e-01f) * h4 + 3.85817528e-01f * h18 + 1.64767325e-01f * h20 + (-8.89403164e-01f) * h21 + (-3.54239680e-02f) * h24 + (-1.70702374e+00f) * h27 + (-9.67424870e-01f) * h31;
        float a4 = 4.27692503e-01f * x[1] + 6.63178802e-01f * h3 + (-1.02693832e+00f) * h21;
        float a5 = 5.45100011e-02f * x[26] + 3.39646675e-02f * x[30] + 6.71836808e-02f * x[32] + 1.37133105e-02f * x[34] + 4.23144491e-04f * x[38] + (-8.03085208e-01f) * h0 + (-9.21070218e-01f) * h5 + 1.57801863e-02f * h6 + 1.48879981e+00f * h10 + (-1.00753880e+00f) * h14 + 4.11352426e-01f * h19 + (-1.48519680e-01f) * h24;
        float a6 = 2.43347138e-02f * x[0] + 4.18436453e-02f * x[2] + 1.32408449e-02f * x[4] + 2.38724872e-02f * x[6] + (-1.63215902e-02f) * x[16] + (-1.19984150e-02f) * x[18] + (-3.74475360e-01f) * x[19] + 4.43400651e-01f * x[27] + 7.43562520e-01f * h11 + (-4.75013435e-01f) * h14 + 1.75144002e-01f * h17 + (-6.60061121e-01f) * h20;
        float a7 = (-3.52048606e-01f) * x[36] + (-4.43803549e-01f) * h2 + 6.08212650e-01f * h7 + 5.58826149e-01f * h9 + 1.03761125e+00f * h18;
        float a8 = 5.68678498e-01f * h0 + (-4.99568462e-01f) * h6 + 5.44647098e-01f * h10 + 5.89006662e-01f * h15 + (-2.60333210e-01f) * h29;
        float a9 = 4.15338725e-02f * x[4] + 3.79290096e-02f * x[8] + (-1.20589539e-01f) * x[38] + 1.23698175e+00f * h5 + 8.36455107e-01f * h9 + 7.78836429e-01f * h10 + 1.06700313e+00f * h13 + (-2.01080237e-02f) * h17 + (-4.16483842e-02f) * h21 + 9.74688232e-02f * h24;
        float a10 = 4.61620837e-02f * x[7] + 4.05369788e-01f * x[23] + (-2.27672052e+00f) * h3 + (-9.80079174e-01f) * h10 + (-9.87734050e-02f) * h20 + 4.20669883e-01f * h21 + (-3.77962500e-01f) * h22 + 6.24335967e-02f * h24 + 5.72855696e-02f * h29;
        float a11 = 1.33497214e+00f * h8 + 6.52078032e-01f * h11;
        float a12 = (-6.40895188e-01f) * x[1] + 6.03784680e-01f * x[3] + 2.21651316e-01f * h12 + 3.66880387e-01f * h21;
        float a13 = (-4.46761131e-01f) * x[1] + 2.45197058e-01f * x[3] + (-7.46751189e-01f) * h3 + (-2.26603240e-01f) * h6 + (-6.09473109e-01f) * h12 + (-1.24000287e+00f) * h13;
        float a14 = (-9.64821726e-02f) * x[21] + 5.31298161e-01f * x[23] + 4.67753317e-03f * x[36] + (-4.68158156e-01f) * h16 + 3.40783536e-01f * h17 + (-4.90505427e-01f) * h30;
        float a15 = (-4.68028009e-01f) * x[21] + (-9.55124915e-01f) * h15 + (-1.08135879e+00f) * h21 + (-5.08945346e-01f) * h25;
        float a16 = (-4.08045232e-01f) * x[3] + (-1.08302124e-01f) * x[34] + (-1.50113866e-01f) * x[38] + (-5.07274747e-01f) * h15 + 7.58591592e-01f * h16 + (-5.92340708e-01f) * h31;
        float a17 = 5.58365770e-02f * x[6] + (-2.06043929e-01f) * x[27] + (-7.08382204e-02f) * x[32] + (-1.49792171e+00f) * h1 + 4.87653553e-01f * h13 + 9.36114967e-01f * h17 + 3.12582997e-04f * h24;
        float a18 = 8.14588189e-01f * h1 + (-6.47002220e-01f) * h3 + (-9.59539950e-01f) * h20;
        float a19 = (-2.14674413e-01f) * x[38] + 6.30985677e-01f * h1;
        float a20 = 1.70114785e-01f * x[23] + (-1.04017630e-01f) * x[31] + (-1.28847687e-02f) * x[36] + (-1.55319450e-02f) * x[38] + 1.17998086e-01f * h1 + (-9.67861593e-01f) * h3 + (-4.63283472e-02f) * h6 + 6.63386166e-01f * h10 + (-6.33639157e-01f) * h18 + 8.57922792e-01f * h20 + 2.12569952e-01f * h21 + 3.52380425e-02f * h24;
        float a21 = 8.41544047e-02f * x[1] + (-1.40428925e+00f) * x[3] + (-1.73420161e-02f) * x[5] + (-3.33882540e-01f) * x[7] + 1.32762641e-01f * x[34] + 5.70175469e-01f * h3 + 1.74051479e-01f * h6 + (-4.48045969e-01f) * h19 + 4.47259732e-02f * h21 + (-4.10369277e-01f) * h24 + (-4.06219274e-01f) * h27 + 2.62597531e-01f * h29 + (-4.10188705e-01f) * h31;
        float a22 = 2.51448363e-01f * x[23] + 6.45148218e-01f * h5 + 1.33476901e+00f * h10 + 7.43756413e-01f * h22;
        float a23 = 3.71168345e-01f * h3 + (-1.21411252e+00f) * h5 + (-2.28351951e+00f) * h8 + (-1.26615608e+00f) * h10 + (-1.87035680e+00f) * h13 + 6.38220072e-01f * h23;
        float a24 = 8.31366926e-02f * x[0] + 8.81313980e-02f * x[2] + (-4.52198625e-01f) * x[3] + 5.99546693e-02f * x[6] + (-1.24454781e-01f) * x[7] + 5.57452701e-02f * x[8] + (-2.42912360e-02f) * x[11] + (-7.22296536e-02f) * x[19] + (-7.07514957e-02f) * x[34] + (-7.96402320e-02f) * x[38] + (-5.87195456e-01f) * h3 + 2.19940826e-01f * h5 + (-9.92673337e-02f) * h10 + 5.77728078e-02f * h20 + (-1.38182700e-01f) * h21 + 7.00841248e-01f * h24;
        float a25 = 4.73646432e-01f * x[1] + (-4.48226929e-01f) * x[28];
        float a26 = (-1.15563059e+00f) * h15 + (-5.69419205e-01f) * h18 + 6.28639579e-01f * h26;
        float a27 = (-2.95909196e-01f) * x[6] + 3.84465337e-01f * h3 + 6.13593638e-01f * h8 + 1.11627698e+00f * h11 + (-4.10872608e-01f) * h21 + 4.86187160e-01f * h27;
        float a28 = (-6.63846731e-02f) * x[6] + (-7.35264540e-01f) * h3 + (-1.23156011e+00f) * h5 + (-1.85430336e+00f) * h8 + (-2.47844720e+00f) * h10 + (-2.45063615e+00f) * h13 + 4.03160840e-01f * h23 + 1.33563355e-01f * h24 + 9.15716588e-01f * h28 + 9.29595307e-02f * h29;
        float a29 = (-4.79086600e-02f) * x[0] + (-2.54776150e-01f) * x[1] + (-4.66215014e-02f) * x[2] + (-3.34199928e-02f) * x[27] + 1.06206551e-01f * x[36] + 1.17719546e-01f * x[38] + (-3.84899437e-01f) * x[39] + 1.92401066e-01f * h21 + (-2.65168220e-01f) * h24 + 7.31035948e-01f * h29;
        float a30 = 6.45863593e-01f * h1 + (-8.12845111e-01f) * h17 + (-7.13484108e-01f) * h21 + 9.47594821e-01f * h30;
        float a31 = (-4.32162642e-01f) * x[16] + (-4.29737568e-01f) * x[20] + 6.49210751e-01f * h9 + 5.50600410e-01f * h31;

        h0=fmaxf(0.0f,a0); h1=fmaxf(0.0f,a1); h2=fmaxf(0.0f,a2); h3=fmaxf(0.0f,a3);
        h4=fmaxf(0.0f,a4); h5=fmaxf(0.0f,a5); h6=fmaxf(0.0f,a6); h7=fmaxf(0.0f,a7);
        h8=fmaxf(0.0f,a8); h9=fmaxf(0.0f,a9); h10=fmaxf(0.0f,a10); h11=fmaxf(0.0f,a11);
        h12=fmaxf(0.0f,a12); h13=fmaxf(0.0f,a13); h14=fmaxf(0.0f,a14); h15=fmaxf(0.0f,a15);
        h16=fmaxf(0.0f,a16); h17=fmaxf(0.0f,a17); h18=fmaxf(0.0f,a18); h19=fmaxf(0.0f,a19);
        h20=fmaxf(0.0f,a20); h21=fmaxf(0.0f,a21); h22=fmaxf(0.0f,a22); h23=fmaxf(0.0f,a23);
        h24=fmaxf(0.0f,a24); h25=fmaxf(0.0f,a25); h26=fmaxf(0.0f,a26); h27=fmaxf(0.0f,a27);
        h28=fmaxf(0.0f,a28); h29=fmaxf(0.0f,a29); h30=fmaxf(0.0f,a30); h31=fmaxf(0.0f,a31);
    }

    float l0 = 3.73128831e-01f * h1 + 6.55174613e-01f * h2 + 1.01336694e+00f * h8 + 5.52830398e-02f * h9 + 4.67642426e-01f * h10 + 7.42086172e-01f * h11 + 9.02387023e-01f * h15 + (-5.75478017e-01f) * h17 + (-7.51540840e-01f) * h18 + 3.88797373e-01f * h21 + 5.98745942e-01f * h27 + (-6.66613102e-01f) * h28;
    float l1 = (-7.21548378e-01f) * h0 + (-5.55865765e-01f) * h3 + (-8.71831775e-01f) * h5 + (-1.26227462e+00f) * h8 + (-1.29746568e+00f) * h9 + (-2.46435261e+00f) * h10 + (-1.94771397e+00f) * h13 + (-5.66006303e-01f) * h16 + 1.22595167e+00f * h28;
    float l2 = 7.42678225e-01f * h5 + 7.67469406e-01f * h6 + 9.17623341e-01f * h7 + 6.22287452e-01f * h9 + 8.21205378e-01f * h10 + 7.62686312e-01f * h13 + (-6.95737183e-01f) * h14 + 7.10425496e-01f * h16 + 1.90873668e-01f * h17 + (-7.78675973e-01f) * h28 + (-2.50046134e-01f) * h29 + (-5.26200712e-01f) * h30;

    if (l1 > l0) return (l2 > l1) ? 2 : 1;
    return (l2 > l0) ? 2 : 0;
}

int sparse_rnn_predict(const float *input) {
    return sparse_rnn_predict_single(input);
}

/* ========================================================================
 * Batch-of-4 NEON version: process 4 samples simultaneously.
 * Each float32x4_t holds the same hidden unit for 4 different samples.
 * The weights are broadcast (same for all samples), inputs differ.
 * ======================================================================== */
#ifdef __ARM_NEON

/* Load x[idx] from 4 different samples into a float32x4 vector */
static inline float32x4_t load4_x(const float *x0, const float *x1, const float *x2, const float *x3, int idx) {
    float tmp[4] = {x0[idx], x1[idx], x2[idx], x3[idx]};
    return vld1q_f32(tmp);
}

static void predict_batch4(const float *s0, const float *s1, const float *s2, const float *s3,
                           int *out0, int *out1, int *out2, int *out3) {
    float32x4_t zero = vdupq_n_f32(0.0f);

    /* Hidden state: 32 NEON vectors, each holding 4 samples */
    float32x4_t h0=zero,h1=zero,h2=zero,h3=zero,h4=zero,h5=zero,h6=zero,h7=zero;
    float32x4_t h8=zero,h9=zero,h10=zero,h11=zero,h12=zero,h13=zero,h14=zero,h15=zero;
    float32x4_t h16=zero,h17=zero,h18=zero,h19=zero,h20=zero,h21=zero,h22=zero,h23=zero;
    float32x4_t h24=zero,h25=zero,h26=zero,h27=zero,h28=zero,h29=zero,h30=zero,h31=zero;

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *x0 = s0 + t * INPUT_DIM;
        const float *x1 = s1 + t * INPUT_DIM;
        const float *x2 = s2 + t * INPUT_DIM;
        const float *x3 = s3 + t * INPUT_DIM;

        /* Load input features needed (gathered from 4 samples) */
        float32x4_t xi0  = load4_x(x0,x1,x2,x3, 0);
        float32x4_t xi1  = load4_x(x0,x1,x2,x3, 1);
        float32x4_t xi2  = load4_x(x0,x1,x2,x3, 2);
        float32x4_t xi3  = load4_x(x0,x1,x2,x3, 3);
        float32x4_t xi4  = load4_x(x0,x1,x2,x3, 4);
        float32x4_t xi5  = load4_x(x0,x1,x2,x3, 5);
        float32x4_t xi6  = load4_x(x0,x1,x2,x3, 6);
        float32x4_t xi7  = load4_x(x0,x1,x2,x3, 7);
        float32x4_t xi8  = load4_x(x0,x1,x2,x3, 8);
        float32x4_t xi11 = load4_x(x0,x1,x2,x3, 11);
        float32x4_t xi16 = load4_x(x0,x1,x2,x3, 16);
        float32x4_t xi18 = load4_x(x0,x1,x2,x3, 18);
        float32x4_t xi19 = load4_x(x0,x1,x2,x3, 19);
        float32x4_t xi20 = load4_x(x0,x1,x2,x3, 20);
        float32x4_t xi21 = load4_x(x0,x1,x2,x3, 21);
        float32x4_t xi23 = load4_x(x0,x1,x2,x3, 23);
        float32x4_t xi26 = load4_x(x0,x1,x2,x3, 26);
        float32x4_t xi27 = load4_x(x0,x1,x2,x3, 27);
        float32x4_t xi28 = load4_x(x0,x1,x2,x3, 28);
        float32x4_t xi30 = load4_x(x0,x1,x2,x3, 30);
        float32x4_t xi31 = load4_x(x0,x1,x2,x3, 31);
        float32x4_t xi32 = load4_x(x0,x1,x2,x3, 32);
        float32x4_t xi34 = load4_x(x0,x1,x2,x3, 34);
        float32x4_t xi36 = load4_x(x0,x1,x2,x3, 36);
        float32x4_t xi38 = load4_x(x0,x1,x2,x3, 38);
        float32x4_t xi39 = load4_x(x0,x1,x2,x3, 39);

        /* Compute all 32 units using vfmaq (fused multiply-add) with broadcast weights */
        #define W(v) vdupq_n_f32(v)
        #define FMA(acc, w, val) vfmaq_f32(acc, W(w), val)

        float32x4_t a0 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            1.18899224e-02f, xi2), -2.83738673e-01f, xi3), -7.78024793e-01f, h0), -9.10427690e-01f, h3),
            7.78722391e-02f, h5), -5.10627450e-03f, h6), -1.09060240e+00f, h8), 3.92868936e-01f, h12),
            -1.88545331e-01f, h20), 5.71756303e-01f, h29);

        float32x4_t a1 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            1.33904234e-01f, xi5), 7.44579375e-01f, xi27), 5.78704894e-01f, h16), 3.18350643e-01f, h17),
            1.04898356e-01f, h24), 2.23037377e-01f, h29), -5.18617988e-01f, h30);

        float32x4_t a2 = FMA(FMA(zero, 4.78711754e-01f, h8), 7.82712042e-01f, h27);

        float32x4_t a3 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            -1.64158249e+00f, xi1), -8.85393083e-01f, h4), 3.85817528e-01f, h18), 1.64767325e-01f, h20),
            -8.89403164e-01f, h21), -3.54239680e-02f, h24), -1.70702374e+00f, h27), -9.67424870e-01f, h31);

        float32x4_t a4 = FMA(FMA(FMA(zero, 4.27692503e-01f, xi1), 6.63178802e-01f, h3), -1.02693832e+00f, h21);

        float32x4_t a5 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            5.45100011e-02f, xi26), 3.39646675e-02f, xi30), 6.71836808e-02f, xi32), 1.37133105e-02f, xi34),
            4.23144491e-04f, xi38), -8.03085208e-01f, h0), -9.21070218e-01f, h5), 1.57801863e-02f, h6),
            1.48879981e+00f, h10), -1.00753880e+00f, h14), 4.11352426e-01f, h19), -1.48519680e-01f, h24);

        float32x4_t a6 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            2.43347138e-02f, xi0), 4.18436453e-02f, xi2), 1.32408449e-02f, xi4), 2.38724872e-02f, xi6),
            -1.63215902e-02f, xi16), -1.19984150e-02f, xi18), -3.74475360e-01f, xi19), 4.43400651e-01f, xi27),
            7.43562520e-01f, h11), -4.75013435e-01f, h14), 1.75144002e-01f, h17), -6.60061121e-01f, h20);

        float32x4_t a7 = FMA(FMA(FMA(FMA(FMA(zero,
            -3.52048606e-01f, xi36), -4.43803549e-01f, h2), 6.08212650e-01f, h7), 5.58826149e-01f, h9), 1.03761125e+00f, h18);

        float32x4_t a8 = FMA(FMA(FMA(FMA(FMA(zero,
            5.68678498e-01f, h0), -4.99568462e-01f, h6), 5.44647098e-01f, h10), 5.89006662e-01f, h15), -2.60333210e-01f, h29);

        float32x4_t a9 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            4.15338725e-02f, xi4), 3.79290096e-02f, xi8), -1.20589539e-01f, xi38), 1.23698175e+00f, h5),
            8.36455107e-01f, h9), 7.78836429e-01f, h10), 1.06700313e+00f, h13), -2.01080237e-02f, h17),
            -4.16483842e-02f, h21), 9.74688232e-02f, h24);

        float32x4_t a10 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            4.61620837e-02f, xi7), 4.05369788e-01f, xi23), -2.27672052e+00f, h3), -9.80079174e-01f, h10),
            -9.87734050e-02f, h20), 4.20669883e-01f, h21), -3.77962500e-01f, h22), 6.24335967e-02f, h24), 5.72855696e-02f, h29);

        float32x4_t a11 = FMA(FMA(zero, 1.33497214e+00f, h8), 6.52078032e-01f, h11);

        float32x4_t a12 = FMA(FMA(FMA(FMA(zero,
            -6.40895188e-01f, xi1), 6.03784680e-01f, xi3), 2.21651316e-01f, h12), 3.66880387e-01f, h21);

        float32x4_t a13 = FMA(FMA(FMA(FMA(FMA(FMA(zero,
            -4.46761131e-01f, xi1), 2.45197058e-01f, xi3), -7.46751189e-01f, h3), -2.26603240e-01f, h6),
            -6.09473109e-01f, h12), -1.24000287e+00f, h13);

        float32x4_t a14 = FMA(FMA(FMA(FMA(FMA(FMA(zero,
            -9.64821726e-02f, xi21), 5.31298161e-01f, xi23), 4.67753317e-03f, xi36), -4.68158156e-01f, h16),
            3.40783536e-01f, h17), -4.90505427e-01f, h30);

        float32x4_t a15 = FMA(FMA(FMA(FMA(zero,
            -4.68028009e-01f, xi21), -9.55124915e-01f, h15), -1.08135879e+00f, h21), -5.08945346e-01f, h25);

        float32x4_t a16 = FMA(FMA(FMA(FMA(FMA(FMA(zero,
            -4.08045232e-01f, xi3), -1.08302124e-01f, xi34), -1.50113866e-01f, xi38), -5.07274747e-01f, h15),
            7.58591592e-01f, h16), -5.92340708e-01f, h31);

        float32x4_t a17 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            5.58365770e-02f, xi6), -2.06043929e-01f, xi27), -7.08382204e-02f, xi32), -1.49792171e+00f, h1),
            4.87653553e-01f, h13), 9.36114967e-01f, h17), 3.12582997e-04f, h24);

        float32x4_t a18 = FMA(FMA(FMA(zero, 8.14588189e-01f, h1), -6.47002220e-01f, h3), -9.59539950e-01f, h20);

        float32x4_t a19 = FMA(FMA(zero, -2.14674413e-01f, xi38), 6.30985677e-01f, h1);

        float32x4_t a20 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            1.70114785e-01f, xi23), -1.04017630e-01f, xi31), -1.28847687e-02f, xi36), -1.55319450e-02f, xi38),
            1.17998086e-01f, h1), -9.67861593e-01f, h3), -4.63283472e-02f, h6), 6.63386166e-01f, h10),
            -6.33639157e-01f, h18), 8.57922792e-01f, h20), 2.12569952e-01f, h21), 3.52380425e-02f, h24);

        float32x4_t a21 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            8.41544047e-02f, xi1), -1.40428925e+00f, xi3), -1.73420161e-02f, xi5), -3.33882540e-01f, xi7),
            1.32762641e-01f, xi34), 5.70175469e-01f, h3), 1.74051479e-01f, h6), -4.48045969e-01f, h19),
            4.47259732e-02f, h21), -4.10369277e-01f, h24), -4.06219274e-01f, h27), 2.62597531e-01f, h29), -4.10188705e-01f, h31);

        float32x4_t a22 = FMA(FMA(FMA(FMA(zero,
            2.51448363e-01f, xi23), 6.45148218e-01f, h5), 1.33476901e+00f, h10), 7.43756413e-01f, h22);

        float32x4_t a23 = FMA(FMA(FMA(FMA(FMA(FMA(zero,
            3.71168345e-01f, h3), -1.21411252e+00f, h5), -2.28351951e+00f, h8), -1.26615608e+00f, h10),
            -1.87035680e+00f, h13), 6.38220072e-01f, h23);

        float32x4_t a24 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            8.31366926e-02f, xi0), 8.81313980e-02f, xi2), -4.52198625e-01f, xi3), 5.99546693e-02f, xi6),
            -1.24454781e-01f, xi7), 5.57452701e-02f, xi8), -2.42912360e-02f, xi11), -7.22296536e-02f, xi19),
            -7.07514957e-02f, xi34), -7.96402320e-02f, xi38), -5.87195456e-01f, h3), 2.19940826e-01f, h5),
            -9.92673337e-02f, h10), 5.77728078e-02f, h20), -1.38182700e-01f, h21), 7.00841248e-01f, h24);

        float32x4_t a25 = FMA(FMA(zero, 4.73646432e-01f, xi1), -4.48226929e-01f, xi28);

        float32x4_t a26 = FMA(FMA(FMA(zero, -1.15563059e+00f, h15), -5.69419205e-01f, h18), 6.28639579e-01f, h26);

        float32x4_t a27 = FMA(FMA(FMA(FMA(FMA(FMA(zero,
            -2.95909196e-01f, xi6), 3.84465337e-01f, h3), 6.13593638e-01f, h8), 1.11627698e+00f, h11),
            -4.10872608e-01f, h21), 4.86187160e-01f, h27);

        float32x4_t a28 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            -6.63846731e-02f, xi6), -7.35264540e-01f, h3), -1.23156011e+00f, h5), -1.85430336e+00f, h8),
            -2.47844720e+00f, h10), -2.45063615e+00f, h13), 4.03160840e-01f, h23), 1.33563355e-01f, h24),
            9.15716588e-01f, h28), 9.29595307e-02f, h29);

        float32x4_t a29 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
            -4.79086600e-02f, xi0), -2.54776150e-01f, xi1), -4.66215014e-02f, xi2), -3.34199928e-02f, xi27),
            1.06206551e-01f, xi36), 1.17719546e-01f, xi38), -3.84899437e-01f, xi39), 1.92401066e-01f, h21),
            -2.65168220e-01f, h24), 7.31035948e-01f, h29);

        float32x4_t a30 = FMA(FMA(FMA(FMA(zero,
            6.45863593e-01f, h1), -8.12845111e-01f, h17), -7.13484108e-01f, h21), 9.47594821e-01f, h30);

        float32x4_t a31 = FMA(FMA(FMA(FMA(zero,
            -4.32162642e-01f, xi16), -4.29737568e-01f, xi20), 6.49210751e-01f, h9), 5.50600410e-01f, h31);

        #undef W
        #undef FMA

        /* ReLU: vmaxq_f32(0, x) */
        h0  = vmaxq_f32(zero, a0);  h1  = vmaxq_f32(zero, a1);
        h2  = vmaxq_f32(zero, a2);  h3  = vmaxq_f32(zero, a3);
        h4  = vmaxq_f32(zero, a4);  h5  = vmaxq_f32(zero, a5);
        h6  = vmaxq_f32(zero, a6);  h7  = vmaxq_f32(zero, a7);
        h8  = vmaxq_f32(zero, a8);  h9  = vmaxq_f32(zero, a9);
        h10 = vmaxq_f32(zero, a10); h11 = vmaxq_f32(zero, a11);
        h12 = vmaxq_f32(zero, a12); h13 = vmaxq_f32(zero, a13);
        h14 = vmaxq_f32(zero, a14); h15 = vmaxq_f32(zero, a15);
        h16 = vmaxq_f32(zero, a16); h17 = vmaxq_f32(zero, a17);
        h18 = vmaxq_f32(zero, a18); h19 = vmaxq_f32(zero, a19);
        h20 = vmaxq_f32(zero, a20); h21 = vmaxq_f32(zero, a21);
        h22 = vmaxq_f32(zero, a22); h23 = vmaxq_f32(zero, a23);
        h24 = vmaxq_f32(zero, a24); h25 = vmaxq_f32(zero, a25);
        h26 = vmaxq_f32(zero, a26); h27 = vmaxq_f32(zero, a27);
        h28 = vmaxq_f32(zero, a28); h29 = vmaxq_f32(zero, a29);
        h30 = vmaxq_f32(zero, a30); h31 = vmaxq_f32(zero, a31);
    }

    /* Output layer for all 4 samples simultaneously */
    #define W(v) vdupq_n_f32(v)
    #define FMA(acc, w, val) vfmaq_f32(acc, W(w), val)

    float32x4_t l0 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
        3.73128831e-01f, h1), 6.55174613e-01f, h2), 1.01336694e+00f, h8), 5.52830398e-02f, h9),
        4.67642426e-01f, h10), 7.42086172e-01f, h11), 9.02387023e-01f, h15), -5.75478017e-01f, h17),
        -7.51540840e-01f, h18), 3.88797373e-01f, h21), 5.98745942e-01f, h27), -6.66613102e-01f, h28);

    float32x4_t l1 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
        -7.21548378e-01f, h0), -5.55865765e-01f, h3), -8.71831775e-01f, h5), -1.26227462e+00f, h8),
        -1.29746568e+00f, h9), -2.46435261e+00f, h10), -1.94771397e+00f, h13), -5.66006303e-01f, h16), 1.22595167e+00f, h28);

    float32x4_t l2 = FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(FMA(zero,
        7.42678225e-01f, h5), 7.67469406e-01f, h6), 9.17623341e-01f, h7), 6.22287452e-01f, h9),
        8.21205378e-01f, h10), 7.62686312e-01f, h13), -6.95737183e-01f, h14), 7.10425496e-01f, h16),
        1.90873668e-01f, h17), -7.78675973e-01f, h28), -2.50046134e-01f, h29), -5.26200712e-01f, h30);

    #undef W
    #undef FMA

    /* Extract lanes and compute argmax for each sample */
    float logits[4][3];
    vst1q_f32(logits[0], vzip1q_f32(l0, l1)); /* Not quite right — need lane extract */

    /* Extract per-sample logits */
    logits[0][0] = vgetq_lane_f32(l0, 0); logits[0][1] = vgetq_lane_f32(l1, 0); logits[0][2] = vgetq_lane_f32(l2, 0);
    logits[1][0] = vgetq_lane_f32(l0, 1); logits[1][1] = vgetq_lane_f32(l1, 1); logits[1][2] = vgetq_lane_f32(l2, 1);
    logits[2][0] = vgetq_lane_f32(l0, 2); logits[2][1] = vgetq_lane_f32(l1, 2); logits[2][2] = vgetq_lane_f32(l2, 2);
    logits[3][0] = vgetq_lane_f32(l0, 3); logits[3][1] = vgetq_lane_f32(l1, 3); logits[3][2] = vgetq_lane_f32(l2, 3);

    for (int i = 0; i < 4; i++) {
        int best = 0;
        if (logits[i][1] > logits[i][0]) best = 1;
        if (logits[i][2] > logits[i][best]) best = 2;
        int *outp = (i == 0) ? out0 : (i == 1) ? out1 : (i == 2) ? out2 : out3;
        *outp = best;
    }
}
#endif /* __ARM_NEON */

/* Batch inference */
void sparse_rnn_predict_batch(const float *input, int *out, int n_samples) {
    int s = 0;
#ifdef __ARM_NEON
    /* Process 4 at a time using NEON batch */
    for (; s + 3 < n_samples; s += 4) {
        predict_batch4(
            input + (s+0) * STRIDE,
            input + (s+1) * STRIDE,
            input + (s+2) * STRIDE,
            input + (s+3) * STRIDE,
            &out[s+0], &out[s+1], &out[s+2], &out[s+3]
        );
    }
#endif
    /* Remainder */
    for (; s < n_samples; s++) {
        out[s] = sparse_rnn_predict_single(input + s * STRIDE);
    }
}

/* Get raw logits for one sample */
void sparse_rnn_logits(const float *input, float *logits_out) {
    register float h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,h6=0,h7=0;
    register float h8=0,h9=0,h10=0,h11=0,h12=0,h13=0,h14=0,h15=0;
    register float h16=0,h17=0,h18=0,h19=0,h20=0,h21=0,h22=0,h23=0;
    register float h24=0,h25=0,h26=0,h27=0,h28=0,h29=0,h30=0,h31=0;

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *x = input + t * INPUT_DIM;
        float a0 = 1.18899224e-02f * x[2] + (-2.83738673e-01f) * x[3] + (-7.78024793e-01f) * h0 + (-9.10427690e-01f) * h3 + 7.78722391e-02f * h5 + (-5.10627450e-03f) * h6 + (-1.09060240e+00f) * h8 + 3.92868936e-01f * h12 + (-1.88545331e-01f) * h20 + 5.71756303e-01f * h29;
        float a1 = 1.33904234e-01f * x[5] + 7.44579375e-01f * x[27] + 5.78704894e-01f * h16 + 3.18350643e-01f * h17 + 1.04898356e-01f * h24 + 2.23037377e-01f * h29 + (-5.18617988e-01f) * h30;
        float a2 = 4.78711754e-01f * h8 + 7.82712042e-01f * h27;
        float a3 = (-1.64158249e+00f) * x[1] + (-8.85393083e-01f) * h4 + 3.85817528e-01f * h18 + 1.64767325e-01f * h20 + (-8.89403164e-01f) * h21 + (-3.54239680e-02f) * h24 + (-1.70702374e+00f) * h27 + (-9.67424870e-01f) * h31;
        float a4 = 4.27692503e-01f * x[1] + 6.63178802e-01f * h3 + (-1.02693832e+00f) * h21;
        float a5 = 5.45100011e-02f * x[26] + 3.39646675e-02f * x[30] + 6.71836808e-02f * x[32] + 1.37133105e-02f * x[34] + 4.23144491e-04f * x[38] + (-8.03085208e-01f) * h0 + (-9.21070218e-01f) * h5 + 1.57801863e-02f * h6 + 1.48879981e+00f * h10 + (-1.00753880e+00f) * h14 + 4.11352426e-01f * h19 + (-1.48519680e-01f) * h24;
        float a6 = 2.43347138e-02f * x[0] + 4.18436453e-02f * x[2] + 1.32408449e-02f * x[4] + 2.38724872e-02f * x[6] + (-1.63215902e-02f) * x[16] + (-1.19984150e-02f) * x[18] + (-3.74475360e-01f) * x[19] + 4.43400651e-01f * x[27] + 7.43562520e-01f * h11 + (-4.75013435e-01f) * h14 + 1.75144002e-01f * h17 + (-6.60061121e-01f) * h20;
        float a7 = (-3.52048606e-01f) * x[36] + (-4.43803549e-01f) * h2 + 6.08212650e-01f * h7 + 5.58826149e-01f * h9 + 1.03761125e+00f * h18;
        float a8 = 5.68678498e-01f * h0 + (-4.99568462e-01f) * h6 + 5.44647098e-01f * h10 + 5.89006662e-01f * h15 + (-2.60333210e-01f) * h29;
        float a9 = 4.15338725e-02f * x[4] + 3.79290096e-02f * x[8] + (-1.20589539e-01f) * x[38] + 1.23698175e+00f * h5 + 8.36455107e-01f * h9 + 7.78836429e-01f * h10 + 1.06700313e+00f * h13 + (-2.01080237e-02f) * h17 + (-4.16483842e-02f) * h21 + 9.74688232e-02f * h24;
        float a10 = 4.61620837e-02f * x[7] + 4.05369788e-01f * x[23] + (-2.27672052e+00f) * h3 + (-9.80079174e-01f) * h10 + (-9.87734050e-02f) * h20 + 4.20669883e-01f * h21 + (-3.77962500e-01f) * h22 + 6.24335967e-02f * h24 + 5.72855696e-02f * h29;
        float a11 = 1.33497214e+00f * h8 + 6.52078032e-01f * h11;
        float a12 = (-6.40895188e-01f) * x[1] + 6.03784680e-01f * x[3] + 2.21651316e-01f * h12 + 3.66880387e-01f * h21;
        float a13 = (-4.46761131e-01f) * x[1] + 2.45197058e-01f * x[3] + (-7.46751189e-01f) * h3 + (-2.26603240e-01f) * h6 + (-6.09473109e-01f) * h12 + (-1.24000287e+00f) * h13;
        float a14 = (-9.64821726e-02f) * x[21] + 5.31298161e-01f * x[23] + 4.67753317e-03f * x[36] + (-4.68158156e-01f) * h16 + 3.40783536e-01f * h17 + (-4.90505427e-01f) * h30;
        float a15 = (-4.68028009e-01f) * x[21] + (-9.55124915e-01f) * h15 + (-1.08135879e+00f) * h21 + (-5.08945346e-01f) * h25;
        float a16 = (-4.08045232e-01f) * x[3] + (-1.08302124e-01f) * x[34] + (-1.50113866e-01f) * x[38] + (-5.07274747e-01f) * h15 + 7.58591592e-01f * h16 + (-5.92340708e-01f) * h31;
        float a17 = 5.58365770e-02f * x[6] + (-2.06043929e-01f) * x[27] + (-7.08382204e-02f) * x[32] + (-1.49792171e+00f) * h1 + 4.87653553e-01f * h13 + 9.36114967e-01f * h17 + 3.12582997e-04f * h24;
        float a18 = 8.14588189e-01f * h1 + (-6.47002220e-01f) * h3 + (-9.59539950e-01f) * h20;
        float a19 = (-2.14674413e-01f) * x[38] + 6.30985677e-01f * h1;
        float a20 = 1.70114785e-01f * x[23] + (-1.04017630e-01f) * x[31] + (-1.28847687e-02f) * x[36] + (-1.55319450e-02f) * x[38] + 1.17998086e-01f * h1 + (-9.67861593e-01f) * h3 + (-4.63283472e-02f) * h6 + 6.63386166e-01f * h10 + (-6.33639157e-01f) * h18 + 8.57922792e-01f * h20 + 2.12569952e-01f * h21 + 3.52380425e-02f * h24;
        float a21 = 8.41544047e-02f * x[1] + (-1.40428925e+00f) * x[3] + (-1.73420161e-02f) * x[5] + (-3.33882540e-01f) * x[7] + 1.32762641e-01f * x[34] + 5.70175469e-01f * h3 + 1.74051479e-01f * h6 + (-4.48045969e-01f) * h19 + 4.47259732e-02f * h21 + (-4.10369277e-01f) * h24 + (-4.06219274e-01f) * h27 + 2.62597531e-01f * h29 + (-4.10188705e-01f) * h31;
        float a22 = 2.51448363e-01f * x[23] + 6.45148218e-01f * h5 + 1.33476901e+00f * h10 + 7.43756413e-01f * h22;
        float a23 = 3.71168345e-01f * h3 + (-1.21411252e+00f) * h5 + (-2.28351951e+00f) * h8 + (-1.26615608e+00f) * h10 + (-1.87035680e+00f) * h13 + 6.38220072e-01f * h23;
        float a24 = 8.31366926e-02f * x[0] + 8.81313980e-02f * x[2] + (-4.52198625e-01f) * x[3] + 5.99546693e-02f * x[6] + (-1.24454781e-01f) * x[7] + 5.57452701e-02f * x[8] + (-2.42912360e-02f) * x[11] + (-7.22296536e-02f) * x[19] + (-7.07514957e-02f) * x[34] + (-7.96402320e-02f) * x[38] + (-5.87195456e-01f) * h3 + 2.19940826e-01f * h5 + (-9.92673337e-02f) * h10 + 5.77728078e-02f * h20 + (-1.38182700e-01f) * h21 + 7.00841248e-01f * h24;
        float a25 = 4.73646432e-01f * x[1] + (-4.48226929e-01f) * x[28];
        float a26 = (-1.15563059e+00f) * h15 + (-5.69419205e-01f) * h18 + 6.28639579e-01f * h26;
        float a27 = (-2.95909196e-01f) * x[6] + 3.84465337e-01f * h3 + 6.13593638e-01f * h8 + 1.11627698e+00f * h11 + (-4.10872608e-01f) * h21 + 4.86187160e-01f * h27;
        float a28 = (-6.63846731e-02f) * x[6] + (-7.35264540e-01f) * h3 + (-1.23156011e+00f) * h5 + (-1.85430336e+00f) * h8 + (-2.47844720e+00f) * h10 + (-2.45063615e+00f) * h13 + 4.03160840e-01f * h23 + 1.33563355e-01f * h24 + 9.15716588e-01f * h28 + 9.29595307e-02f * h29;
        float a29 = (-4.79086600e-02f) * x[0] + (-2.54776150e-01f) * x[1] + (-4.66215014e-02f) * x[2] + (-3.34199928e-02f) * x[27] + 1.06206551e-01f * x[36] + 1.17719546e-01f * x[38] + (-3.84899437e-01f) * x[39] + 1.92401066e-01f * h21 + (-2.65168220e-01f) * h24 + 7.31035948e-01f * h29;
        float a30 = 6.45863593e-01f * h1 + (-8.12845111e-01f) * h17 + (-7.13484108e-01f) * h21 + 9.47594821e-01f * h30;
        float a31 = (-4.32162642e-01f) * x[16] + (-4.29737568e-01f) * x[20] + 6.49210751e-01f * h9 + 5.50600410e-01f * h31;

        h0=fmaxf(0.0f,a0); h1=fmaxf(0.0f,a1); h2=fmaxf(0.0f,a2); h3=fmaxf(0.0f,a3);
        h4=fmaxf(0.0f,a4); h5=fmaxf(0.0f,a5); h6=fmaxf(0.0f,a6); h7=fmaxf(0.0f,a7);
        h8=fmaxf(0.0f,a8); h9=fmaxf(0.0f,a9); h10=fmaxf(0.0f,a10); h11=fmaxf(0.0f,a11);
        h12=fmaxf(0.0f,a12); h13=fmaxf(0.0f,a13); h14=fmaxf(0.0f,a14); h15=fmaxf(0.0f,a15);
        h16=fmaxf(0.0f,a16); h17=fmaxf(0.0f,a17); h18=fmaxf(0.0f,a18); h19=fmaxf(0.0f,a19);
        h20=fmaxf(0.0f,a20); h21=fmaxf(0.0f,a21); h22=fmaxf(0.0f,a22); h23=fmaxf(0.0f,a23);
        h24=fmaxf(0.0f,a24); h25=fmaxf(0.0f,a25); h26=fmaxf(0.0f,a26); h27=fmaxf(0.0f,a27);
        h28=fmaxf(0.0f,a28); h29=fmaxf(0.0f,a29); h30=fmaxf(0.0f,a30); h31=fmaxf(0.0f,a31);
    }

    logits_out[0] = 3.73128831e-01f * h1 + 6.55174613e-01f * h2 + 1.01336694e+00f * h8 + 5.52830398e-02f * h9 + 4.67642426e-01f * h10 + 7.42086172e-01f * h11 + 9.02387023e-01f * h15 + (-5.75478017e-01f) * h17 + (-7.51540840e-01f) * h18 + 3.88797373e-01f * h21 + 5.98745942e-01f * h27 + (-6.66613102e-01f) * h28;
    logits_out[1] = (-7.21548378e-01f) * h0 + (-5.55865765e-01f) * h3 + (-8.71831775e-01f) * h5 + (-1.26227462e+00f) * h8 + (-1.29746568e+00f) * h9 + (-2.46435261e+00f) * h10 + (-1.94771397e+00f) * h13 + (-5.66006303e-01f) * h16 + 1.22595167e+00f * h28;
    logits_out[2] = 7.42678225e-01f * h5 + 7.67469406e-01f * h6 + 9.17623341e-01f * h7 + 6.22287452e-01f * h9 + 8.21205378e-01f * h10 + 7.62686312e-01f * h13 + (-6.95737183e-01f) * h14 + 7.10425496e-01f * h16 + 1.90873668e-01f * h17 + (-7.78675973e-01f) * h28 + (-2.50046134e-01f) * h29 + (-5.26200712e-01f) * h30;
}

/* Standalone main */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin> [output.bin]\n", argv[0]);
        return 1;
    }
    FILE *fin = fopen(argv[1], "rb");
    if (!fin) { perror("fopen input"); return 1; }
    fseek(fin, 0, SEEK_END);
    long fsize = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    int sample_bytes = SEQ_LEN * INPUT_DIM * (int)sizeof(float);
    int n_samples = (int)(fsize / sample_bytes);
    fprintf(stderr, "Processing %d samples...\n", n_samples);
    float *data = (float *)malloc(fsize);
    fread(data, 1, fsize, fin);
    fclose(fin);
    int *preds = (int *)malloc(n_samples * sizeof(int));
    sparse_rnn_predict_batch(data, preds, n_samples);
    if (argc >= 3) {
        FILE *fout = fopen(argv[2], "wb");
        fwrite(preds, sizeof(int), n_samples, fout);
        fclose(fout);
    } else {
        for (int i = 0; i < n_samples && i < 20; i++)
            printf("Sample %d: class %d\n", i, preds[i]);
    }
    free(data);
    free(preds);
    return 0;
}
