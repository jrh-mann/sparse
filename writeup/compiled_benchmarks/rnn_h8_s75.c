/* Auto-generated sparse RNN implementation */
/* Architecture: rnn */
/* Non-zero weights: 102 / 408 (25.0% dense) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEQ_LEN 100
#define INPUT_DIM 40
#define HIDDEN_DIM 8
#define OUTPUT_DIM 3

/* RNN step: h_new = relu(W_ih @ x + W_hh @ h_prev [+ bias]) */
/* W_ih: 72 non-zero / 320, W_hh: 22 non-zero / 64 */
static const int rnn_wih_row_ptr[9] = {0, 5, 22, 22, 25, 25, 45, 64, 72};
static const int rnn_wih_col_idx[72] = {5, 9, 15, 17, 27, 3, 5, 7, 9, 10, 13, 14, 18, 19, 22, 27, 29, 30, 31, 32, 33, 39, 11, 13, 19, 1, 3, 4, 5, 7, 9, 10, 11, 13, 14, 15, 23, 24, 27, 28, 29, 30, 35, 37, 39, 0, 1, 2, 3, 5, 7, 9, 11, 12, 13, 15, 20, 24, 26, 29, 33, 34, 35, 39, 1, 5, 7, 13, 17, 21, 27, 39};
static const float rnn_wih_vals[72] = {4.02998507e-01f, 1.29894450e-01f, 1.44197881e-01f, -1.45895153e-01f, 1.57470718e-01f, -2.59751230e-01f, 2.20338747e-01f, 3.54136974e-01f, 8.69340822e-03f, -2.54600257e-01f, 2.39529639e-01f, -2.35437915e-01f, -2.79364526e-01f, -8.27016681e-02f, -2.41436988e-01f, 2.16048151e-01f, -9.68617573e-02f, -2.75806934e-01f, -7.16691911e-02f, -2.25862280e-01f, -1.01358600e-01f, 1.54201731e-01f, 1.25626564e-01f, 1.80485472e-01f, -4.69815642e-01f, -6.10459566e-01f, -8.50873947e-01f, 1.68148890e-01f, 3.04782502e-02f, -2.36307129e-01f, -6.23589993e-01f, -1.38290629e-01f, 8.71084034e-02f, -3.79081070e-01f, 1.21439300e-01f, 1.47456706e-01f, -4.06343102e-01f, 1.68557301e-01f, -6.24456704e-01f, -1.62755087e-01f, -1.18696265e-01f, -2.01433033e-01f, 2.43421689e-01f, -3.80122185e-01f, 1.57251552e-01f, -9.08452123e-02f, -3.78389716e-01f, -3.70047651e-02f, 8.50447789e-02f, -2.35630423e-01f, 3.42415959e-01f, -1.43126547e-01f, 1.95675179e-01f, -1.01938285e-01f, -3.41264382e-02f, -1.41147897e-02f, -1.26352608e-01f, -1.39121739e-02f, -1.26303613e-01f, -1.78200319e-01f, -2.44460016e-01f, -7.75372833e-02f, 1.34143710e-01f, 2.18461394e-01f, -1.52785683e+00f, -3.65252137e-01f, 2.19669044e-01f, -3.30141366e-01f, -1.51106432e-01f, -3.27682912e-01f, -1.92515209e-01f, -2.55320102e-01f};
static const int rnn_whh_row_ptr[9] = {0, 5, 9, 9, 12, 13, 18, 20, 22};
static const int rnn_whh_col_idx[22] = {0, 1, 5, 6, 7, 1, 5, 6, 7, 3, 5, 7, 0, 0, 1, 5, 6, 7, 6, 7, 1, 7};
static const float rnn_whh_vals[22] = {6.92010522e-01f, -3.87308478e-01f, -4.20237720e-01f, 2.98870981e-01f, 4.91083711e-01f, 2.02838689e-01f, 3.24973285e-01f, -2.74175078e-01f, 3.73851359e-01f, 8.01794589e-01f, 6.21060193e-01f, -2.98972428e-01f, 2.33797446e-01f, -3.62759769e-01f, 2.65357584e-01f, 1.98845997e-01f, 6.89032227e-02f, -2.06246972e-01f, 5.84665418e-01f, 1.61936343e-01f, 4.03626770e-01f, 3.76151323e-01f};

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
    a0 += 4.02998507e-01f * x[5];
    a0 += 1.29894450e-01f * x[9];
    a0 += 1.44197881e-01f * x[15];
    a0 += -1.45895153e-01f * x[17];
    a0 += 1.57470718e-01f * x[27];
    a1 += -2.59751230e-01f * x[3];
    a1 += 2.20338747e-01f * x[5];
    a1 += 3.54136974e-01f * x[7];
    a1 += 8.69340822e-03f * x[9];
    a1 += -2.54600257e-01f * x[10];
    a1 += 2.39529639e-01f * x[13];
    a1 += -2.35437915e-01f * x[14];
    a1 += -2.79364526e-01f * x[18];
    a1 += -8.27016681e-02f * x[19];
    a1 += -2.41436988e-01f * x[22];
    a1 += 2.16048151e-01f * x[27];
    a1 += -9.68617573e-02f * x[29];
    a1 += -2.75806934e-01f * x[30];
    a1 += -7.16691911e-02f * x[31];
    a1 += -2.25862280e-01f * x[32];
    a1 += -1.01358600e-01f * x[33];
    a1 += 1.54201731e-01f * x[39];
    a3 += 1.25626564e-01f * x[11];
    a3 += 1.80485472e-01f * x[13];
    a3 += -4.69815642e-01f * x[19];
    a5 += -6.10459566e-01f * x[1];
    a5 += -8.50873947e-01f * x[3];
    a5 += 1.68148890e-01f * x[4];
    a5 += 3.04782502e-02f * x[5];
    a5 += -2.36307129e-01f * x[7];
    a5 += -6.23589993e-01f * x[9];
    a5 += -1.38290629e-01f * x[10];
    a5 += 8.71084034e-02f * x[11];
    a5 += -3.79081070e-01f * x[13];
    a5 += 1.21439300e-01f * x[14];
    a5 += 1.47456706e-01f * x[15];
    a5 += -4.06343102e-01f * x[23];
    a5 += 1.68557301e-01f * x[24];
    a5 += -6.24456704e-01f * x[27];
    a5 += -1.62755087e-01f * x[28];
    a5 += -1.18696265e-01f * x[29];
    a5 += -2.01433033e-01f * x[30];
    a5 += 2.43421689e-01f * x[35];
    a5 += -3.80122185e-01f * x[37];
    a5 += 1.57251552e-01f * x[39];
    a6 += -9.08452123e-02f * x[0];
    a6 += -3.78389716e-01f * x[1];
    a6 += -3.70047651e-02f * x[2];
    a6 += 8.50447789e-02f * x[3];
    a6 += -2.35630423e-01f * x[5];
    a6 += 3.42415959e-01f * x[7];
    a6 += -1.43126547e-01f * x[9];
    a6 += 1.95675179e-01f * x[11];
    a6 += -1.01938285e-01f * x[12];
    a6 += -3.41264382e-02f * x[13];
    a6 += -1.41147897e-02f * x[15];
    a6 += -1.26352608e-01f * x[20];
    a6 += -1.39121739e-02f * x[24];
    a6 += -1.26303613e-01f * x[26];
    a6 += -1.78200319e-01f * x[29];
    a6 += -2.44460016e-01f * x[33];
    a6 += -7.75372833e-02f * x[34];
    a6 += 1.34143710e-01f * x[35];
    a6 += 2.18461394e-01f * x[39];
    a7 += -1.52785683e+00f * x[1];
    a7 += -3.65252137e-01f * x[5];
    a7 += 2.19669044e-01f * x[7];
    a7 += -3.30141366e-01f * x[13];
    a7 += -1.51106432e-01f * x[17];
    a7 += -3.27682912e-01f * x[21];
    a7 += -1.92515209e-01f * x[27];
    a7 += -2.55320102e-01f * x[39];

    /* W_hh @ h_prev */
    a0 += 6.92010522e-01f * h_prev[0];
    a0 += -3.87308478e-01f * h_prev[1];
    a0 += -4.20237720e-01f * h_prev[5];
    a0 += 2.98870981e-01f * h_prev[6];
    a0 += 4.91083711e-01f * h_prev[7];
    a1 += 2.02838689e-01f * h_prev[1];
    a1 += 3.24973285e-01f * h_prev[5];
    a1 += -2.74175078e-01f * h_prev[6];
    a1 += 3.73851359e-01f * h_prev[7];
    a3 += 8.01794589e-01f * h_prev[3];
    a3 += 6.21060193e-01f * h_prev[5];
    a3 += -2.98972428e-01f * h_prev[7];
    a4 += 2.33797446e-01f * h_prev[0];
    a5 += -3.62759769e-01f * h_prev[0];
    a5 += 2.65357584e-01f * h_prev[1];
    a5 += 1.98845997e-01f * h_prev[5];
    a5 += 6.89032227e-02f * h_prev[6];
    a5 += -2.06246972e-01f * h_prev[7];
    a6 += 5.84665418e-01f * h_prev[6];
    a6 += 1.61936343e-01f * h_prev[7];
    a7 += 4.03626770e-01f * h_prev[1];
    a7 += 3.76151323e-01f * h_prev[7];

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

/* Sparse linear: output (8 -> 3), 8 non-zero / 24 */
static const int output_row_ptr[4] = {0, 2, 5, 8};
static const int output_col_idx[8] = {3, 5, 1, 5, 7, 5, 6, 7};
static const float output_vals[8] = {-1.64391086e-01f, 6.86855689e-02f, -3.39289546e-01f, -1.31724715e-01f, -1.38295621e-01f, 1.48257643e-01f, 8.33625644e-02f, -1.17651157e-01f};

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
