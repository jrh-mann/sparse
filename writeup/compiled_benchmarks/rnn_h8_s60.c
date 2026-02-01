/* Auto-generated sparse RNN implementation */
/* Architecture: rnn */
/* Non-zero weights: 164 / 408 (40.2% dense) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEQ_LEN 100
#define INPUT_DIM 40
#define HIDDEN_DIM 8
#define OUTPUT_DIM 3

/* RNN step: h_new = relu(W_ih @ x + W_hh @ h_prev [+ bias]) */
/* W_ih: 120 non-zero / 320, W_hh: 32 non-zero / 64 */
static const int rnn_wih_row_ptr[9] = {0, 7, 37, 37, 40, 40, 77, 110, 120};
static const int rnn_wih_col_idx[120] = {5, 9, 15, 17, 19, 27, 29, 0, 1, 3, 4, 5, 7, 9, 10, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 11, 13, 19, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 33, 34, 35, 36, 37, 38, 39, 0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23, 24, 26, 27, 29, 30, 31, 32, 33, 34, 35, 37, 38, 39, 1, 5, 7, 13, 17, 21, 27, 35, 37, 39};
static const float rnn_wih_vals[120] = {3.62626582e-01f, 1.59732535e-01f, 1.47194535e-01f, -1.68851122e-01f, 8.24881867e-02f, 1.65373623e-01f, -1.79055631e-01f, 1.26883328e-01f, -3.02586537e-02f, -3.50441992e-01f, -1.76137626e-01f, 2.05458850e-01f, 4.56499070e-01f, 2.29452342e-01f, -2.10661143e-01f, -1.15033738e-01f, 3.26106638e-01f, -1.89711094e-01f, -1.12663582e-01f, 7.18890503e-02f, -2.34474003e-01f, -2.90588886e-01f, -1.13385469e-01f, 6.25040308e-02f, -1.93788856e-01f, -6.31883442e-02f, 2.83473670e-01f, 1.34220824e-01f, -4.91756946e-01f, -2.26468548e-01f, -3.52790296e-01f, -1.83316976e-01f, -1.97356597e-01f, -7.83242956e-02f, -5.03660813e-02f, -1.42067432e-01f, 2.69678384e-01f, 3.08116943e-01f, 1.20819263e-01f, -4.70206738e-01f, 4.94716987e-02f, -4.31599408e-01f, -9.13457498e-02f, -7.84844041e-01f, 1.71762988e-01f, 1.45483702e-01f, 7.43710995e-02f, -1.59511968e-01f, 5.15086837e-02f, -6.40800834e-01f, -1.46950334e-01f, 6.50088564e-02f, 7.48996884e-02f, -3.50210071e-01f, 1.25487164e-01f, 1.14803582e-01f, -1.03908494e-01f, 1.65571123e-02f, -1.10936195e-01f, 4.07950319e-02f, 5.17065227e-02f, -9.51223820e-02f, -4.14675564e-01f, 1.75712243e-01f, 7.51436427e-02f, -1.17575631e-01f, -6.71482205e-01f, -1.69504985e-01f, -2.90309817e-01f, -2.06110626e-01f, 2.59911213e-02f, 7.26829544e-02f, 2.08796293e-01f, 5.29256165e-02f, -4.19279307e-01f, -1.19218968e-01f, 2.04571277e-01f, -2.11414963e-01f, -3.66672456e-01f, -1.56867966e-01f, 2.57810920e-01f, -1.07501931e-01f, -1.34119704e-01f, 3.63733828e-01f, -9.60668996e-02f, -1.06651016e-01f, 2.39813477e-01f, -2.23694131e-01f, -7.10964724e-02f, 8.98325518e-02f, 1.69826180e-01f, 5.60914837e-02f, 4.29553911e-02f, -2.48960987e-01f, 3.28927301e-02f, -6.41278252e-02f, -2.76693553e-02f, -1.30674496e-01f, -2.51707554e-01f, -2.06264313e-02f, -2.56860256e-01f, 5.67021258e-02f, 4.55804393e-02f, 3.82899940e-02f, -2.34209672e-01f, -2.01017529e-01f, 1.60370439e-01f, -2.07738921e-01f, 5.77587709e-02f, 1.97653249e-01f, -1.52762866e+00f, -3.77406329e-01f, 3.17837059e-01f, -2.55182505e-01f, -1.15312628e-01f, -3.48810464e-01f, -1.79821447e-01f, 2.22976804e-02f, -6.13019541e-02f, -2.14208320e-01f};
static const int rnn_whh_row_ptr[9] = {0, 5, 11, 11, 14, 20, 26, 30, 32};
static const int rnn_whh_col_idx[32] = {0, 1, 5, 6, 7, 0, 1, 4, 5, 6, 7, 3, 5, 7, 0, 1, 4, 5, 6, 7, 0, 1, 4, 5, 6, 7, 4, 5, 6, 7, 1, 7};
static const float rnn_whh_vals[32] = {6.74393058e-01f, -6.02978826e-01f, -4.64280397e-01f, 2.89798707e-01f, 4.79746133e-01f, 6.53239042e-02f, 2.31715053e-01f, 2.77617455e-01f, 2.39033177e-01f, -3.67770761e-01f, 3.51575732e-01f, 8.32178533e-01f, 6.35243654e-01f, -2.82011300e-01f, 2.39301249e-01f, 7.50758275e-02f, 5.80049276e-01f, 1.97312012e-01f, -1.15316778e-01f, -6.59398213e-02f, -3.48998994e-01f, 4.21774596e-01f, 2.22857252e-01f, 2.10353419e-01f, 1.19789153e-01f, -2.36354709e-01f, -1.24974102e-01f, 2.76336521e-02f, 8.38605583e-01f, 2.29728773e-01f, 4.49762255e-01f, 3.85290593e-01f};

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
    a0 += 3.62626582e-01f * x[5];
    a0 += 1.59732535e-01f * x[9];
    a0 += 1.47194535e-01f * x[15];
    a0 += -1.68851122e-01f * x[17];
    a0 += 8.24881867e-02f * x[19];
    a0 += 1.65373623e-01f * x[27];
    a0 += -1.79055631e-01f * x[29];
    a1 += 1.26883328e-01f * x[0];
    a1 += -3.02586537e-02f * x[1];
    a1 += -3.50441992e-01f * x[3];
    a1 += -1.76137626e-01f * x[4];
    a1 += 2.05458850e-01f * x[5];
    a1 += 4.56499070e-01f * x[7];
    a1 += 2.29452342e-01f * x[9];
    a1 += -2.10661143e-01f * x[10];
    a1 += -1.15033738e-01f * x[12];
    a1 += 3.26106638e-01f * x[13];
    a1 += -1.89711094e-01f * x[14];
    a1 += -1.12663582e-01f * x[16];
    a1 += 7.18890503e-02f * x[17];
    a1 += -2.34474003e-01f * x[18];
    a1 += -2.90588886e-01f * x[19];
    a1 += -1.13385469e-01f * x[20];
    a1 += 6.25040308e-02f * x[21];
    a1 += -1.93788856e-01f * x[22];
    a1 += -6.31883442e-02f * x[23];
    a1 += 2.83473670e-01f * x[27];
    a1 += 1.34220824e-01f * x[28];
    a1 += -4.91756946e-01f * x[29];
    a1 += -2.26468548e-01f * x[30];
    a1 += -3.52790296e-01f * x[31];
    a1 += -1.83316976e-01f * x[32];
    a1 += -1.97356597e-01f * x[33];
    a1 += -7.83242956e-02f * x[34];
    a1 += -5.03660813e-02f * x[35];
    a1 += -1.42067432e-01f * x[36];
    a1 += 2.69678384e-01f * x[39];
    a3 += 3.08116943e-01f * x[11];
    a3 += 1.20819263e-01f * x[13];
    a3 += -4.70206738e-01f * x[19];
    a5 += 4.94716987e-02f * x[0];
    a5 += -4.31599408e-01f * x[1];
    a5 += -9.13457498e-02f * x[2];
    a5 += -7.84844041e-01f * x[3];
    a5 += 1.71762988e-01f * x[4];
    a5 += 1.45483702e-01f * x[5];
    a5 += 7.43710995e-02f * x[6];
    a5 += -1.59511968e-01f * x[7];
    a5 += 5.15086837e-02f * x[8];
    a5 += -6.40800834e-01f * x[9];
    a5 += -1.46950334e-01f * x[10];
    a5 += 6.50088564e-02f * x[11];
    a5 += 7.48996884e-02f * x[12];
    a5 += -3.50210071e-01f * x[13];
    a5 += 1.25487164e-01f * x[14];
    a5 += 1.14803582e-01f * x[15];
    a5 += -1.03908494e-01f * x[16];
    a5 += 1.65571123e-02f * x[17];
    a5 += -1.10936195e-01f * x[18];
    a5 += 4.07950319e-02f * x[19];
    a5 += 5.17065227e-02f * x[20];
    a5 += -9.51223820e-02f * x[22];
    a5 += -4.14675564e-01f * x[23];
    a5 += 1.75712243e-01f * x[24];
    a5 += 7.51436427e-02f * x[25];
    a5 += -1.17575631e-01f * x[26];
    a5 += -6.71482205e-01f * x[27];
    a5 += -1.69504985e-01f * x[28];
    a5 += -2.90309817e-01f * x[29];
    a5 += -2.06110626e-01f * x[30];
    a5 += 2.59911213e-02f * x[33];
    a5 += 7.26829544e-02f * x[34];
    a5 += 2.08796293e-01f * x[35];
    a5 += 5.29256165e-02f * x[36];
    a5 += -4.19279307e-01f * x[37];
    a5 += -1.19218968e-01f * x[38];
    a5 += 2.04571277e-01f * x[39];
    a6 += -2.11414963e-01f * x[0];
    a6 += -3.66672456e-01f * x[1];
    a6 += -1.56867966e-01f * x[2];
    a6 += 2.57810920e-01f * x[3];
    a6 += -1.07501931e-01f * x[5];
    a6 += -1.34119704e-01f * x[6];
    a6 += 3.63733828e-01f * x[7];
    a6 += -9.60668996e-02f * x[8];
    a6 += -1.06651016e-01f * x[9];
    a6 += 2.39813477e-01f * x[11];
    a6 += -2.23694131e-01f * x[12];
    a6 += -7.10964724e-02f * x[13];
    a6 += 8.98325518e-02f * x[14];
    a6 += 1.69826180e-01f * x[15];
    a6 += 5.60914837e-02f * x[16];
    a6 += 4.29553911e-02f * x[19];
    a6 += -2.48960987e-01f * x[20];
    a6 += 3.28927301e-02f * x[21];
    a6 += -6.41278252e-02f * x[22];
    a6 += -2.76693553e-02f * x[23];
    a6 += -1.30674496e-01f * x[24];
    a6 += -2.51707554e-01f * x[26];
    a6 += -2.06264313e-02f * x[27];
    a6 += -2.56860256e-01f * x[29];
    a6 += 5.67021258e-02f * x[30];
    a6 += 4.55804393e-02f * x[31];
    a6 += 3.82899940e-02f * x[32];
    a6 += -2.34209672e-01f * x[33];
    a6 += -2.01017529e-01f * x[34];
    a6 += 1.60370439e-01f * x[35];
    a6 += -2.07738921e-01f * x[37];
    a6 += 5.77587709e-02f * x[38];
    a6 += 1.97653249e-01f * x[39];
    a7 += -1.52762866e+00f * x[1];
    a7 += -3.77406329e-01f * x[5];
    a7 += 3.17837059e-01f * x[7];
    a7 += -2.55182505e-01f * x[13];
    a7 += -1.15312628e-01f * x[17];
    a7 += -3.48810464e-01f * x[21];
    a7 += -1.79821447e-01f * x[27];
    a7 += 2.22976804e-02f * x[35];
    a7 += -6.13019541e-02f * x[37];
    a7 += -2.14208320e-01f * x[39];

    /* W_hh @ h_prev */
    a0 += 6.74393058e-01f * h_prev[0];
    a0 += -6.02978826e-01f * h_prev[1];
    a0 += -4.64280397e-01f * h_prev[5];
    a0 += 2.89798707e-01f * h_prev[6];
    a0 += 4.79746133e-01f * h_prev[7];
    a1 += 6.53239042e-02f * h_prev[0];
    a1 += 2.31715053e-01f * h_prev[1];
    a1 += 2.77617455e-01f * h_prev[4];
    a1 += 2.39033177e-01f * h_prev[5];
    a1 += -3.67770761e-01f * h_prev[6];
    a1 += 3.51575732e-01f * h_prev[7];
    a3 += 8.32178533e-01f * h_prev[3];
    a3 += 6.35243654e-01f * h_prev[5];
    a3 += -2.82011300e-01f * h_prev[7];
    a4 += 2.39301249e-01f * h_prev[0];
    a4 += 7.50758275e-02f * h_prev[1];
    a4 += 5.80049276e-01f * h_prev[4];
    a4 += 1.97312012e-01f * h_prev[5];
    a4 += -1.15316778e-01f * h_prev[6];
    a4 += -6.59398213e-02f * h_prev[7];
    a5 += -3.48998994e-01f * h_prev[0];
    a5 += 4.21774596e-01f * h_prev[1];
    a5 += 2.22857252e-01f * h_prev[4];
    a5 += 2.10353419e-01f * h_prev[5];
    a5 += 1.19789153e-01f * h_prev[6];
    a5 += -2.36354709e-01f * h_prev[7];
    a6 += -1.24974102e-01f * h_prev[4];
    a6 += 2.76336521e-02f * h_prev[5];
    a6 += 8.38605583e-01f * h_prev[6];
    a6 += 2.29728773e-01f * h_prev[7];
    a7 += 4.49762255e-01f * h_prev[1];
    a7 += 3.85290593e-01f * h_prev[7];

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
static const float output_vals[12] = {-1.65490031e-01f, 2.98591793e-01f, 6.22877441e-02f, -3.71783413e-02f, -2.53511637e-01f, -1.16133146e-01f, -1.04577728e-01f, -8.22302625e-02f, -2.13888496e-01f, 1.36920497e-01f, 1.85316443e-01f, 3.97233404e-02f};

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
