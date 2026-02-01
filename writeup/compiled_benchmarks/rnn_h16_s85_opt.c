/* Auto-generated sparse RNN implementation */
/* Architecture: rnn */
/* Non-zero weights: 142 / 944 (15.0% dense) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEQ_LEN 100
#define INPUT_DIM 40
#define HIDDEN_DIM 16
#define OUTPUT_DIM 3

/* RNN step: h_new = relu(W_ih @ x + W_hh @ h_prev [+ bias]) */
/* W_ih: 90 non-zero / 640, W_hh: 45 non-zero / 256 */
static const int rnn_wih_row_ptr[17] = {0, 5, 5, 9, 9, 9, 30, 34, 34, 48, 50, 78, 78, 90, 90, 90, 90};
static const int rnn_wih_col_idx[90] = {1, 7, 9, 13, 23, 1, 3, 7, 9, 1, 3, 5, 7, 8, 11, 12, 17, 18, 21, 22, 23, 27, 28, 29, 30, 31, 33, 34, 38, 39, 1, 5, 9, 23, 1, 3, 4, 5, 7, 8, 15, 16, 19, 21, 23, 25, 29, 31, 13, 21, 0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 15, 17, 18, 19, 21, 23, 24, 27, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 1, 3, 5, 9, 11, 13, 19, 21, 26, 29, 33, 37};
static const float rnn_wih_vals[90] = {1.68531597e-01f, -4.13162947e-01f, -2.54636973e-01f, 1.78914517e-01f, -4.27030861e-01f, -4.20514345e+00f, 6.52536809e-01f, 4.33197081e-01f, -3.74331832e-01f, -2.92855650e-01f, 2.71043032e-01f, 1.02167375e-01f, 7.03014612e-01f, -5.44223748e-02f, -7.17168823e-02f, 6.01439513e-02f, 2.62825608e-01f, -4.28818464e-02f, 1.94470584e-02f, -5.32953143e-02f, -7.34930858e-02f, -1.49532571e-01f, -5.76528832e-02f, -8.79427269e-02f, -1.20487541e-01f, -1.19747043e-01f, -1.46210581e-01f, -1.00478008e-01f, -8.64426419e-02f, 2.36752123e-01f, -2.61347383e-01f, -1.49362117e-01f, -2.03382313e-01f, -4.95317504e-02f, -1.11973323e-01f, 2.84514636e-01f, -8.01908150e-02f, 9.31179971e-02f, 2.35845610e-01f, -9.12855268e-02f, 1.13604821e-01f, -7.43228719e-02f, 1.07917883e-01f, -4.19427380e-02f, 3.10547911e-02f, -6.41662776e-02f, -5.85629642e-02f, -6.46158531e-02f, -3.59674335e-01f, 3.53014827e-01f, -7.44672343e-02f, 4.23113614e-01f, -9.47814286e-02f, -5.38576126e-01f, -1.00267529e-01f, 1.08042583e-01f, -6.75306022e-01f, 1.05563760e-01f, -1.05189361e-01f, 4.49119918e-02f, 5.51175363e-02f, -3.34671438e-01f, 6.56088144e-02f, 1.36805996e-01f, -1.20203435e-01f, 9.28049311e-02f, 7.38209635e-02f, 1.33406252e-01f, 1.23119086e-01f, 7.59681016e-02f, 8.52617323e-02f, 2.64580846e-01f, 5.62069528e-02f, 2.20978260e-03f, 6.78830668e-02f, 5.12598567e-02f, 1.11819722e-01f, -2.55562127e-01f, -1.76157296e-01f, -5.75473726e-01f, 4.68205422e-01f, 2.07165241e-01f, -7.64091492e-01f, 7.80096799e-02f, 1.35314196e-01f, -3.49344820e-01f, 1.70313612e-01f, 3.87419611e-01f, 2.44944558e-01f, 4.26660031e-01f};
static const int rnn_whh_row_ptr[17] = {0, 6, 6, 9, 9, 9, 17, 21, 21, 28, 30, 36, 36, 41, 43, 45, 45};
static const int rnn_whh_col_idx[45] = {0, 2, 5, 6, 8, 14, 2, 6, 8, 2, 6, 8, 9, 10, 12, 13, 14, 5, 6, 8, 14, 2, 5, 6, 8, 10, 13, 14, 6, 10, 2, 5, 8, 10, 12, 14, 2, 6, 8, 10, 14, 6, 10, 5, 14};
static const float rnn_whh_vals[45] = {7.98274875e-01f, 4.79970127e-01f, -2.49677110e+00f, -1.90715522e-01f, 5.65094613e-02f, -3.62329841e-01f, -5.74168921e-01f, -8.39396045e-02f, -7.70876557e-02f, 1.09658062e+00f, 1.81184053e-01f, -3.09336364e-01f, -1.63951620e-01f, 2.31742799e-01f, -4.08670962e-01f, -6.60160601e-01f, -1.20797604e-01f, 1.13710284e+00f, 5.29938996e-01f, 8.28062147e-02f, 3.83840591e-01f, 9.24107492e-01f, -2.54359365e-01f, 2.54530400e-01f, 7.82882273e-01f, -7.69142061e-03f, -4.99826640e-01f, -3.02506071e-02f, 7.03397393e-02f, -1.56355008e-01f, -4.64553028e-01f, 3.78033936e-01f, 3.94813567e-01f, 5.51042199e-01f, 1.99971169e-01f, 5.92973791e-02f, 2.43809998e-01f, -1.77161664e-01f, 4.53130662e-01f, -3.29084814e-01f, 1.13781869e-01f, 3.95028561e-01f, -2.72172034e-01f, 2.72327733e+00f, 8.12850595e-01f};

static inline void rnn_step(const float *restrict x, const float *restrict h_prev, float *restrict h_new) {
    /* Scalar register accumulators (hidden_size=16) */
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;
    float a8 = 0.0f;
    float a9 = 0.0f;
    float a10 = 0.0f;
    float a11 = 0.0f;
    float a12 = 0.0f;
    float a13 = 0.0f;
    float a14 = 0.0f;
    float a15 = 0.0f;

    /* W_ih @ x */
    a0 += 1.68531597e-01f * x[1];
    a0 += -4.13162947e-01f * x[7];
    a0 += -2.54636973e-01f * x[9];
    a0 += 1.78914517e-01f * x[13];
    a0 += -4.27030861e-01f * x[23];
    a2 += -4.20514345e+00f * x[1];
    a2 += 6.52536809e-01f * x[3];
    a2 += 4.33197081e-01f * x[7];
    a2 += -3.74331832e-01f * x[9];
    a5 += -2.92855650e-01f * x[1];
    a5 += 2.71043032e-01f * x[3];
    a5 += 1.02167375e-01f * x[5];
    a5 += 7.03014612e-01f * x[7];
    a5 += -5.44223748e-02f * x[8];
    a5 += -7.17168823e-02f * x[11];
    a5 += 6.01439513e-02f * x[12];
    a5 += 2.62825608e-01f * x[17];
    a5 += -4.28818464e-02f * x[18];
    a5 += 1.94470584e-02f * x[21];
    a5 += -5.32953143e-02f * x[22];
    a5 += -7.34930858e-02f * x[23];
    a5 += -1.49532571e-01f * x[27];
    a5 += -5.76528832e-02f * x[28];
    a5 += -8.79427269e-02f * x[29];
    a5 += -1.20487541e-01f * x[30];
    a5 += -1.19747043e-01f * x[31];
    a5 += -1.46210581e-01f * x[33];
    a5 += -1.00478008e-01f * x[34];
    a5 += -8.64426419e-02f * x[38];
    a5 += 2.36752123e-01f * x[39];
    a6 += -2.61347383e-01f * x[1];
    a6 += -1.49362117e-01f * x[5];
    a6 += -2.03382313e-01f * x[9];
    a6 += -4.95317504e-02f * x[23];
    a8 += -1.11973323e-01f * x[1];
    a8 += 2.84514636e-01f * x[3];
    a8 += -8.01908150e-02f * x[4];
    a8 += 9.31179971e-02f * x[5];
    a8 += 2.35845610e-01f * x[7];
    a8 += -9.12855268e-02f * x[8];
    a8 += 1.13604821e-01f * x[15];
    a8 += -7.43228719e-02f * x[16];
    a8 += 1.07917883e-01f * x[19];
    a8 += -4.19427380e-02f * x[21];
    a8 += 3.10547911e-02f * x[23];
    a8 += -6.41662776e-02f * x[25];
    a8 += -5.85629642e-02f * x[29];
    a8 += -6.46158531e-02f * x[31];
    a9 += -3.59674335e-01f * x[13];
    a9 += 3.53014827e-01f * x[21];
    a10 += -7.44672343e-02f * x[0];
    a10 += 4.23113614e-01f * x[1];
    a10 += -9.47814286e-02f * x[2];
    a10 += -5.38576126e-01f * x[3];
    a10 += -1.00267529e-01f * x[4];
    a10 += 1.08042583e-01f * x[5];
    a10 += -6.75306022e-01f * x[7];
    a10 += 1.05563760e-01f * x[9];
    a10 += -1.05189361e-01f * x[11];
    a10 += 4.49119918e-02f * x[12];
    a10 += 5.51175363e-02f * x[15];
    a10 += -3.34671438e-01f * x[17];
    a10 += 6.56088144e-02f * x[18];
    a10 += 1.36805996e-01f * x[19];
    a10 += -1.20203435e-01f * x[21];
    a10 += 9.28049311e-02f * x[23];
    a10 += 7.38209635e-02f * x[24];
    a10 += 1.33406252e-01f * x[27];
    a10 += 1.23119086e-01f * x[29];
    a10 += 7.59681016e-02f * x[30];
    a10 += 8.52617323e-02f * x[31];
    a10 += 2.64580846e-01f * x[33];
    a10 += 5.62069528e-02f * x[34];
    a10 += 2.20978260e-03f * x[35];
    a10 += 6.78830668e-02f * x[36];
    a10 += 5.12598567e-02f * x[37];
    a10 += 1.11819722e-01f * x[38];
    a10 += -2.55562127e-01f * x[39];
    a12 += -1.76157296e-01f * x[1];
    a12 += -5.75473726e-01f * x[3];
    a12 += 4.68205422e-01f * x[5];
    a12 += 2.07165241e-01f * x[9];
    a12 += -7.64091492e-01f * x[11];
    a12 += 7.80096799e-02f * x[13];
    a12 += 1.35314196e-01f * x[19];
    a12 += -3.49344820e-01f * x[21];
    a12 += 1.70313612e-01f * x[26];
    a12 += 3.87419611e-01f * x[29];
    a12 += 2.44944558e-01f * x[33];
    a12 += 4.26660031e-01f * x[37];

    /* W_hh @ h_prev */
    a0 += 7.98274875e-01f * h_prev[0];
    a0 += 4.79970127e-01f * h_prev[2];
    a0 += -2.49677110e+00f * h_prev[5];
    a0 += -1.90715522e-01f * h_prev[6];
    a0 += 5.65094613e-02f * h_prev[8];
    a0 += -3.62329841e-01f * h_prev[14];
    a2 += -5.74168921e-01f * h_prev[2];
    a2 += -8.39396045e-02f * h_prev[6];
    a2 += -7.70876557e-02f * h_prev[8];
    a5 += 1.09658062e+00f * h_prev[2];
    a5 += 1.81184053e-01f * h_prev[6];
    a5 += -3.09336364e-01f * h_prev[8];
    a5 += -1.63951620e-01f * h_prev[9];
    a5 += 2.31742799e-01f * h_prev[10];
    a5 += -4.08670962e-01f * h_prev[12];
    a5 += -6.60160601e-01f * h_prev[13];
    a5 += -1.20797604e-01f * h_prev[14];
    a6 += 1.13710284e+00f * h_prev[5];
    a6 += 5.29938996e-01f * h_prev[6];
    a6 += 8.28062147e-02f * h_prev[8];
    a6 += 3.83840591e-01f * h_prev[14];
    a8 += 9.24107492e-01f * h_prev[2];
    a8 += -2.54359365e-01f * h_prev[5];
    a8 += 2.54530400e-01f * h_prev[6];
    a8 += 7.82882273e-01f * h_prev[8];
    a8 += -7.69142061e-03f * h_prev[10];
    a8 += -4.99826640e-01f * h_prev[13];
    a8 += -3.02506071e-02f * h_prev[14];
    a9 += 7.03397393e-02f * h_prev[6];
    a9 += -1.56355008e-01f * h_prev[10];
    a10 += -4.64553028e-01f * h_prev[2];
    a10 += 3.78033936e-01f * h_prev[5];
    a10 += 3.94813567e-01f * h_prev[8];
    a10 += 5.51042199e-01f * h_prev[10];
    a10 += 1.99971169e-01f * h_prev[12];
    a10 += 5.92973791e-02f * h_prev[14];
    a12 += 2.43809998e-01f * h_prev[2];
    a12 += -1.77161664e-01f * h_prev[6];
    a12 += 4.53130662e-01f * h_prev[8];
    a12 += -3.29084814e-01f * h_prev[10];
    a12 += 1.13781869e-01f * h_prev[14];
    a13 += 3.95028561e-01f * h_prev[6];
    a13 += -2.72172034e-01f * h_prev[10];
    a14 += 2.72327733e+00f * h_prev[5];
    a14 += 8.12850595e-01f * h_prev[14];

    /* Apply relu and store */
    h_new[0] = a0 > 0.0f ? a0 : 0.0f;
    h_new[1] = a1 > 0.0f ? a1 : 0.0f;
    h_new[2] = a2 > 0.0f ? a2 : 0.0f;
    h_new[3] = a3 > 0.0f ? a3 : 0.0f;
    h_new[4] = a4 > 0.0f ? a4 : 0.0f;
    h_new[5] = a5 > 0.0f ? a5 : 0.0f;
    h_new[6] = a6 > 0.0f ? a6 : 0.0f;
    h_new[7] = a7 > 0.0f ? a7 : 0.0f;
    h_new[8] = a8 > 0.0f ? a8 : 0.0f;
    h_new[9] = a9 > 0.0f ? a9 : 0.0f;
    h_new[10] = a10 > 0.0f ? a10 : 0.0f;
    h_new[11] = a11 > 0.0f ? a11 : 0.0f;
    h_new[12] = a12 > 0.0f ? a12 : 0.0f;
    h_new[13] = a13 > 0.0f ? a13 : 0.0f;
    h_new[14] = a14 > 0.0f ? a14 : 0.0f;
    h_new[15] = a15 > 0.0f ? a15 : 0.0f;
}

/* Sparse linear: output (16 -> 3), 7 non-zero / 48 */
static const int output_row_ptr[4] = {0, 0, 5, 7};
static const int output_col_idx[7] = {0, 2, 6, 8, 10, 6, 8};
static const float output_vals[7] = {5.32523394e-01f, -2.13391945e-01f, -2.14178696e-01f, 1.05444759e-01f, -1.57693297e-01f, 1.79873377e-01f, -1.64520293e-01f};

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
