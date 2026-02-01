/* Auto-generated sparse RNN implementation */
/* Architecture: rnn */
/* Non-zero weights: 62 / 408 (15.2% dense) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEQ_LEN 100
#define INPUT_DIM 40
#define HIDDEN_DIM 8
#define OUTPUT_DIM 3

/* RNN step: h_new = relu(W_ih @ x + W_hh @ h_prev [+ bias]) */
/* W_ih: 36 non-zero / 320, W_hh: 21 non-zero / 64 */
static const int rnn_wih_row_ptr[9] = {0, 5, 8, 8, 9, 9, 22, 28, 36};
static const int rnn_wih_col_idx[36] = {5, 9, 15, 17, 27, 5, 7, 13, 19, 1, 3, 7, 9, 11, 13, 15, 23, 27, 30, 35, 37, 39, 1, 5, 7, 11, 35, 39, 1, 5, 7, 13, 17, 21, 27, 39};
static const float rnn_wih_vals[36] = {5.09254158e-01f, 9.61153805e-02f, 1.25265256e-01f, -1.02903530e-01f, 1.30631283e-01f, 4.60029036e-01f, 4.07019705e-01f, 4.41858023e-01f, -4.05655354e-01f, -8.74781668e-01f, -7.87022471e-01f, -1.34876147e-01f, -5.99586010e-01f, 1.56572536e-01f, -3.38471472e-01f, 2.23732591e-01f, -3.84259820e-01f, -6.05485439e-01f, -3.18915188e-01f, 2.39365250e-01f, -3.57737005e-01f, 2.05530822e-01f, -3.54987234e-01f, -1.45828411e-01f, 3.78247470e-01f, 2.68040061e-01f, 1.00071639e-01f, 9.71104577e-02f, -1.52029085e+00f, -3.12070817e-01f, 9.93309021e-02f, -3.57585520e-01f, -1.28472909e-01f, -2.87240207e-01f, 4.62169908e-02f, -2.04804763e-01f};
static const int rnn_whh_row_ptr[9] = {0, 5, 9, 9, 12, 12, 17, 19, 21};
static const int rnn_whh_col_idx[21] = {0, 1, 5, 6, 7, 1, 5, 6, 7, 3, 5, 7, 0, 1, 5, 6, 7, 6, 7, 1, 7};
static const float rnn_whh_vals[21] = {6.75173461e-01f, -1.73885986e-01f, -4.17746335e-01f, 3.75863820e-01f, 4.89472598e-01f, 3.22207093e-01f, 4.24558908e-01f, -3.21240276e-02f, 3.32663208e-01f, 7.65478313e-01f, 6.00203574e-01f, -3.25786769e-01f, -3.57786804e-01f, 2.04598278e-01f, 1.95344090e-01f, 9.88499150e-02f, -1.96848497e-01f, 5.13239741e-01f, 1.31416887e-01f, 3.55847031e-01f, 3.32872033e-01f};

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
    a0 += 5.09254158e-01f * x[5];
    a0 += 9.61153805e-02f * x[9];
    a0 += 1.25265256e-01f * x[15];
    a0 += -1.02903530e-01f * x[17];
    a0 += 1.30631283e-01f * x[27];
    a1 += 4.60029036e-01f * x[5];
    a1 += 4.07019705e-01f * x[7];
    a1 += 4.41858023e-01f * x[13];
    a3 += -4.05655354e-01f * x[19];
    a5 += -8.74781668e-01f * x[1];
    a5 += -7.87022471e-01f * x[3];
    a5 += -1.34876147e-01f * x[7];
    a5 += -5.99586010e-01f * x[9];
    a5 += 1.56572536e-01f * x[11];
    a5 += -3.38471472e-01f * x[13];
    a5 += 2.23732591e-01f * x[15];
    a5 += -3.84259820e-01f * x[23];
    a5 += -6.05485439e-01f * x[27];
    a5 += -3.18915188e-01f * x[30];
    a5 += 2.39365250e-01f * x[35];
    a5 += -3.57737005e-01f * x[37];
    a5 += 2.05530822e-01f * x[39];
    a6 += -3.54987234e-01f * x[1];
    a6 += -1.45828411e-01f * x[5];
    a6 += 3.78247470e-01f * x[7];
    a6 += 2.68040061e-01f * x[11];
    a6 += 1.00071639e-01f * x[35];
    a6 += 9.71104577e-02f * x[39];
    a7 += -1.52029085e+00f * x[1];
    a7 += -3.12070817e-01f * x[5];
    a7 += 9.93309021e-02f * x[7];
    a7 += -3.57585520e-01f * x[13];
    a7 += -1.28472909e-01f * x[17];
    a7 += -2.87240207e-01f * x[21];
    a7 += 4.62169908e-02f * x[27];
    a7 += -2.04804763e-01f * x[39];

    /* W_hh @ h_prev */
    a0 += 6.75173461e-01f * h_prev[0];
    a0 += -1.73885986e-01f * h_prev[1];
    a0 += -4.17746335e-01f * h_prev[5];
    a0 += 3.75863820e-01f * h_prev[6];
    a0 += 4.89472598e-01f * h_prev[7];
    a1 += 3.22207093e-01f * h_prev[1];
    a1 += 4.24558908e-01f * h_prev[5];
    a1 += -3.21240276e-02f * h_prev[6];
    a1 += 3.32663208e-01f * h_prev[7];
    a3 += 7.65478313e-01f * h_prev[3];
    a3 += 6.00203574e-01f * h_prev[5];
    a3 += -3.25786769e-01f * h_prev[7];
    a5 += -3.57786804e-01f * h_prev[0];
    a5 += 2.04598278e-01f * h_prev[1];
    a5 += 1.95344090e-01f * h_prev[5];
    a5 += 9.88499150e-02f * h_prev[6];
    a5 += -1.96848497e-01f * h_prev[7];
    a6 += 5.13239741e-01f * h_prev[6];
    a6 += 1.31416887e-01f * h_prev[7];
    a7 += 3.55847031e-01f * h_prev[1];
    a7 += 3.32872033e-01f * h_prev[7];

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

/* Sparse linear: output (8 -> 3), 5 non-zero / 24 */
static const int output_row_ptr[4] = {0, 1, 3, 5};
static const int output_col_idx[5] = {3, 1, 7, 5, 7};
static const float output_vals[5] = {-1.73075899e-01f, -4.98889655e-01f, -1.40039250e-01f, 2.86446780e-01f, -1.12644263e-01f};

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
