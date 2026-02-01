/* Auto-generated sparse RNN implementation */
/* Architecture: rnn */
/* Non-zero weights: 143 / 408 (35.0% dense) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEQ_LEN 100
#define INPUT_DIM 40
#define HIDDEN_DIM 8
#define OUTPUT_DIM 3

/* RNN step: h_new = relu(W_ih @ x + W_hh @ h_prev [+ bias]) */
/* W_ih: 99 non-zero / 320, W_hh: 32 non-zero / 64 */
static const int rnn_wih_row_ptr[9] = {0, 7, 31, 31, 34, 34, 66, 91, 99};
static const int rnn_wih_col_idx[99] = {5, 9, 15, 17, 19, 27, 29, 0, 3, 4, 5, 7, 9, 10, 13, 14, 17, 18, 19, 21, 22, 23, 27, 28, 29, 30, 31, 32, 33, 36, 39, 11, 13, 19, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 34, 35, 36, 37, 38, 39, 0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 19, 20, 24, 26, 29, 31, 33, 34, 35, 37, 39, 1, 5, 7, 13, 17, 21, 27, 39};
static const float rnn_wih_vals[99] = {3.44737202e-01f, 1.37711450e-01f, 1.44337878e-01f, -1.56972453e-01f, 7.04162717e-02f, 1.55852526e-01f, -9.62292179e-02f, 9.51838493e-02f, -3.76337230e-01f, -2.03558981e-01f, 1.97638676e-01f, 4.24843282e-01f, 1.69324890e-01f, -2.38387078e-01f, 3.11995238e-01f, -2.18102783e-01f, 7.02221766e-02f, -2.62672484e-01f, -2.50994474e-01f, 4.61323932e-02f, -2.23012581e-01f, -6.01520203e-02f, 2.53214568e-01f, 1.01864398e-01f, -4.00552303e-01f, -2.56470621e-01f, -3.01343977e-01f, -2.10999608e-01f, -2.11885527e-01f, -1.70455217e-01f, 2.66305894e-01f, 2.61433840e-01f, 1.43127069e-01f, -4.82272357e-01f, -4.49273020e-01f, -8.14112499e-02f, -8.30185413e-01f, 1.77558318e-01f, 1.19318224e-01f, 8.12954009e-02f, -1.99255675e-01f, -6.29633963e-01f, -1.36989594e-01f, 7.04665408e-02f, 8.18435773e-02f, -3.53165329e-01f, 1.31156728e-01f, 1.21956095e-01f, -9.44509953e-02f, -1.02139406e-01f, 3.37993801e-02f, -8.70179757e-02f, -4.09958184e-01f, 1.80339545e-01f, 8.09798911e-02f, -1.09752081e-01f, -6.45489454e-01f, -1.60143614e-01f, -2.46376187e-01f, -1.97469324e-01f, 7.67070800e-02f, 2.31818631e-01f, 5.81589937e-02f, -4.18306470e-01f, -1.12770654e-01f, 1.92404419e-01f, -2.13009834e-01f, -3.47055972e-01f, -1.58704564e-01f, 2.54804254e-01f, -1.19909003e-01f, -1.36011392e-01f, 3.49462539e-01f, -9.88607630e-02f, -1.42184049e-01f, 2.43310541e-01f, -2.24675551e-01f, -8.61281529e-02f, 8.48759264e-02f, 1.74559265e-01f, 5.36029674e-02f, -2.49551728e-01f, -1.33184090e-01f, -2.51838416e-01f, -2.31611475e-01f, 5.97355701e-02f, -2.31491327e-01f, -2.01914445e-01f, 1.64464563e-01f, -2.13011637e-01f, 1.97689384e-01f, -1.51580989e+00f, -3.69847417e-01f, 2.86903113e-01f, -2.74688393e-01f, -1.10056147e-01f, -3.43088478e-01f, -1.92680851e-01f, -1.89320788e-01f};
static const int rnn_whh_row_ptr[9] = {0, 5, 11, 11, 14, 20, 26, 30, 32};
static const int rnn_whh_col_idx[32] = {0, 1, 5, 6, 7, 0, 1, 4, 5, 6, 7, 3, 5, 7, 0, 1, 4, 5, 6, 7, 0, 1, 4, 5, 6, 7, 4, 5, 6, 7, 1, 7};
static const float rnn_whh_vals[32] = {6.80404127e-01f, -5.90290904e-01f, -4.53461617e-01f, 2.91330457e-01f, 4.76602465e-01f, 5.73193878e-02f, 2.37025678e-01f, 2.88621157e-01f, 2.58223057e-01f, -3.57131392e-01f, 3.47630858e-01f, 8.28492284e-01f, 6.32395685e-01f, -2.89319843e-01f, 2.40326181e-01f, 6.71556965e-02f, 5.90310514e-01f, 2.06942990e-01f, -1.15629159e-01f, -7.63734952e-02f, -3.43388945e-01f, 3.83975565e-01f, 2.14147389e-01f, 2.07856610e-01f, 1.18305042e-01f, -2.28426725e-01f, -1.25204071e-01f, 2.13690717e-02f, 8.27250838e-01f, 2.45164037e-01f, 4.57705468e-01f, 3.79874438e-01f};

static inline void rnn_step(const float *restrict x, const float *restrict h_prev, float *restrict h_new) {
    /* Scalar register accumulators (hidden_size=8) */
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;

    /* W_ih @ x */
    a0 += 3.44737202e-01f * x[5];
    a0 += 1.37711450e-01f * x[9];
    a0 += 1.44337878e-01f * x[15];
    a0 += -1.56972453e-01f * x[17];
    a0 += 7.04162717e-02f * x[19];
    a0 += 1.55852526e-01f * x[27];
    a0 += -9.62292179e-02f * x[29];
    a1 += 9.51838493e-02f * x[0];
    a1 += -3.76337230e-01f * x[3];
    a1 += -2.03558981e-01f * x[4];
    a1 += 1.97638676e-01f * x[5];
    a1 += 4.24843282e-01f * x[7];
    a1 += 1.69324890e-01f * x[9];
    a1 += -2.38387078e-01f * x[10];
    a1 += 3.11995238e-01f * x[13];
    a1 += -2.18102783e-01f * x[14];
    a1 += 7.02221766e-02f * x[17];
    a1 += -2.62672484e-01f * x[18];
    a1 += -2.50994474e-01f * x[19];
    a1 += 4.61323932e-02f * x[21];
    a1 += -2.23012581e-01f * x[22];
    a1 += -6.01520203e-02f * x[23];
    a1 += 2.53214568e-01f * x[27];
    a1 += 1.01864398e-01f * x[28];
    a1 += -4.00552303e-01f * x[29];
    a1 += -2.56470621e-01f * x[30];
    a1 += -3.01343977e-01f * x[31];
    a1 += -2.10999608e-01f * x[32];
    a1 += -2.11885527e-01f * x[33];
    a1 += -1.70455217e-01f * x[36];
    a1 += 2.66305894e-01f * x[39];
    a3 += 2.61433840e-01f * x[11];
    a3 += 1.43127069e-01f * x[13];
    a3 += -4.82272357e-01f * x[19];
    a5 += -4.49273020e-01f * x[1];
    a5 += -8.14112499e-02f * x[2];
    a5 += -8.30185413e-01f * x[3];
    a5 += 1.77558318e-01f * x[4];
    a5 += 1.19318224e-01f * x[5];
    a5 += 8.12954009e-02f * x[6];
    a5 += -1.99255675e-01f * x[7];
    a5 += -6.29633963e-01f * x[9];
    a5 += -1.36989594e-01f * x[10];
    a5 += 7.04665408e-02f * x[11];
    a5 += 8.18435773e-02f * x[12];
    a5 += -3.53165329e-01f * x[13];
    a5 += 1.31156728e-01f * x[14];
    a5 += 1.21956095e-01f * x[15];
    a5 += -9.44509953e-02f * x[16];
    a5 += -1.02139406e-01f * x[18];
    a5 += 3.37993801e-02f * x[19];
    a5 += -8.70179757e-02f * x[22];
    a5 += -4.09958184e-01f * x[23];
    a5 += 1.80339545e-01f * x[24];
    a5 += 8.09798911e-02f * x[25];
    a5 += -1.09752081e-01f * x[26];
    a5 += -6.45489454e-01f * x[27];
    a5 += -1.60143614e-01f * x[28];
    a5 += -2.46376187e-01f * x[29];
    a5 += -1.97469324e-01f * x[30];
    a5 += 7.67070800e-02f * x[34];
    a5 += 2.31818631e-01f * x[35];
    a5 += 5.81589937e-02f * x[36];
    a5 += -4.18306470e-01f * x[37];
    a5 += -1.12770654e-01f * x[38];
    a5 += 1.92404419e-01f * x[39];
    a6 += -2.13009834e-01f * x[0];
    a6 += -3.47055972e-01f * x[1];
    a6 += -1.58704564e-01f * x[2];
    a6 += 2.54804254e-01f * x[3];
    a6 += -1.19909003e-01f * x[5];
    a6 += -1.36011392e-01f * x[6];
    a6 += 3.49462539e-01f * x[7];
    a6 += -9.88607630e-02f * x[8];
    a6 += -1.42184049e-01f * x[9];
    a6 += 2.43310541e-01f * x[11];
    a6 += -2.24675551e-01f * x[12];
    a6 += -8.61281529e-02f * x[13];
    a6 += 8.48759264e-02f * x[14];
    a6 += 1.74559265e-01f * x[15];
    a6 += 5.36029674e-02f * x[19];
    a6 += -2.49551728e-01f * x[20];
    a6 += -1.33184090e-01f * x[24];
    a6 += -2.51838416e-01f * x[26];
    a6 += -2.31611475e-01f * x[29];
    a6 += 5.97355701e-02f * x[31];
    a6 += -2.31491327e-01f * x[33];
    a6 += -2.01914445e-01f * x[34];
    a6 += 1.64464563e-01f * x[35];
    a6 += -2.13011637e-01f * x[37];
    a6 += 1.97689384e-01f * x[39];
    a7 += -1.51580989e+00f * x[1];
    a7 += -3.69847417e-01f * x[5];
    a7 += 2.86903113e-01f * x[7];
    a7 += -2.74688393e-01f * x[13];
    a7 += -1.10056147e-01f * x[17];
    a7 += -3.43088478e-01f * x[21];
    a7 += -1.92680851e-01f * x[27];
    a7 += -1.89320788e-01f * x[39];

    /* W_hh @ h_prev */
    a0 += 6.80404127e-01f * h_prev[0];
    a0 += -5.90290904e-01f * h_prev[1];
    a0 += -4.53461617e-01f * h_prev[5];
    a0 += 2.91330457e-01f * h_prev[6];
    a0 += 4.76602465e-01f * h_prev[7];
    a1 += 5.73193878e-02f * h_prev[0];
    a1 += 2.37025678e-01f * h_prev[1];
    a1 += 2.88621157e-01f * h_prev[4];
    a1 += 2.58223057e-01f * h_prev[5];
    a1 += -3.57131392e-01f * h_prev[6];
    a1 += 3.47630858e-01f * h_prev[7];
    a3 += 8.28492284e-01f * h_prev[3];
    a3 += 6.32395685e-01f * h_prev[5];
    a3 += -2.89319843e-01f * h_prev[7];
    a4 += 2.40326181e-01f * h_prev[0];
    a4 += 6.71556965e-02f * h_prev[1];
    a4 += 5.90310514e-01f * h_prev[4];
    a4 += 2.06942990e-01f * h_prev[5];
    a4 += -1.15629159e-01f * h_prev[6];
    a4 += -7.63734952e-02f * h_prev[7];
    a5 += -3.43388945e-01f * h_prev[0];
    a5 += 3.83975565e-01f * h_prev[1];
    a5 += 2.14147389e-01f * h_prev[4];
    a5 += 2.07856610e-01f * h_prev[5];
    a5 += 1.18305042e-01f * h_prev[6];
    a5 += -2.28426725e-01f * h_prev[7];
    a6 += -1.25204071e-01f * h_prev[4];
    a6 += 2.13690717e-02f * h_prev[5];
    a6 += 8.27250838e-01f * h_prev[6];
    a6 += 2.45164037e-01f * h_prev[7];
    a7 += 4.57705468e-01f * h_prev[1];
    a7 += 3.79874438e-01f * h_prev[7];

    /* Apply relu and store */
    h_new[0] = a0 > 0.0f ? a0 : 0.0f;
    h_new[1] = a1 > 0.0f ? a1 : 0.0f;
    h_new[2] = a2 > 0.0f ? a2 : 0.0f;
    h_new[3] = a3 > 0.0f ? a3 : 0.0f;
    h_new[4] = a4 > 0.0f ? a4 : 0.0f;
    h_new[5] = a5 > 0.0f ? a5 : 0.0f;
    h_new[6] = a6 > 0.0f ? a6 : 0.0f;
    h_new[7] = a7 > 0.0f ? a7 : 0.0f;
}

/* Sparse linear: output (8 -> 3), 12 non-zero / 24 */
static const int output_row_ptr[4] = {0, 4, 7, 12};
static const int output_col_idx[12] = {3, 4, 5, 7, 1, 5, 7, 0, 4, 5, 6, 7};
static const float output_vals[12] = {-1.78435281e-01f, 2.87067443e-01f, 6.13865107e-02f, -2.67395601e-02f, -2.89237857e-01f, -1.12164259e-01f, -1.11600980e-01f, -8.00236017e-02f, -2.37771660e-01f, 1.32762238e-01f, 1.94236785e-01f, 4.03712019e-02f};

static void output_linear(const float *in, float *out) {
    for (int r = 0; r < 3; r++) {
        float acc = 0.0f;
        for (int j = output_row_ptr[r]; j < output_row_ptr[r+1]; j++) {
            acc += output_vals[j] * in[output_col_idx[j]];
        }
        out[r] = acc;
    }
}

/* Full RNN inference: input[SEQ_LEN][INPUT_DIM] -> predicted class */
int predict(const float *input) {
    float h[HIDDEN_DIM];
    float h_new[HIDDEN_DIM];
    memset(h, 0, sizeof(h));

    for (int t = 0; t < SEQ_LEN; t++) {
        rnn_step(input + t * INPUT_DIM, h, h_new);
        float *tmp = h; /* swap pointers conceptually */
        memcpy(h, h_new, sizeof(h));
    }

    float logits[OUTPUT_DIM];
    output_linear(h, logits);

    /* argmax */
    int best = 0;
    for (int i = 1; i < OUTPUT_DIM; i++) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

/* Get raw logits for one sample */
void predict_logits(const float *input, float *logits_out) {
    float h[HIDDEN_DIM];
    float h_new[HIDDEN_DIM];
    memset(h, 0, sizeof(h));

    for (int t = 0; t < SEQ_LEN; t++) {
        rnn_step(input + t * INPUT_DIM, h, h_new);
        memcpy(h, h_new, sizeof(h));
    }

    output_linear(h, logits_out);
}

/* Batch inference */
void predict_batch(const float *input, int *out, int n_samples) {
    for (int s = 0; s < n_samples; s++) {
        out[s] = predict(input + s * SEQ_LEN * INPUT_DIM);
    }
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
    int sample_floats = SEQ_LEN * INPUT_DIM;
    int sample_bytes = sample_floats * (int)sizeof(float);
    int n_samples = (int)(fsize / sample_bytes);
    fprintf(stderr, "Processing %d samples...\n", n_samples);

    float *data = (float *)malloc(fsize);
    fread(data, 1, fsize, fin);
    fclose(fin);

    int *preds = (int *)malloc(n_samples * sizeof(int));
    predict_batch(data, preds, n_samples);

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
