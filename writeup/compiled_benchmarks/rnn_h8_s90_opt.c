/* Auto-generated sparse RNN implementation */
/* Architecture: rnn */
/* Non-zero weights: 41 / 408 (10.0% dense) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEQ_LEN 100
#define INPUT_DIM 40
#define HIDDEN_DIM 8
#define OUTPUT_DIM 3

/* RNN step: h_new = relu(W_ih @ x + W_hh @ h_prev [+ bias]) */
/* W_ih: 21 non-zero / 320, W_hh: 16 non-zero / 64 */
static const int rnn_wih_row_ptr[9] = {0, 1, 1, 1, 2, 2, 12, 15, 21};
static const int rnn_wih_col_idx[21] = {5, 19, 1, 3, 9, 11, 13, 15, 23, 27, 35, 37, 1, 7, 11, 1, 5, 13, 17, 21, 39};
static const float rnn_wih_vals[21] = {4.28698331e-01f, -3.21396619e-01f, -1.00713825e+00f, -7.60943711e-01f, -5.44902503e-01f, 3.03790092e-01f, -2.11107969e-01f, 3.10286343e-01f, -3.28697115e-01f, -5.95538318e-01f, 3.31332296e-01f, -3.18561047e-01f, -3.55203867e-01f, 3.87103051e-01f, 2.37007394e-01f, -1.64572453e+00f, -3.01429093e-01f, -2.56767571e-01f, -2.25852858e-02f, -1.86290383e-01f, -1.57935753e-01f};
static const int rnn_whh_row_ptr[9] = {0, 5, 5, 5, 8, 8, 12, 14, 16};
static const int rnn_whh_col_idx[16] = {0, 1, 5, 6, 7, 3, 5, 7, 0, 1, 5, 7, 6, 7, 1, 7};
static const float rnn_whh_vals[16] = {6.66861176e-01f, -1.71500117e-01f, -5.03368020e-01f, 3.86316121e-01f, 4.67237443e-01f, 7.36525655e-01f, 5.43368518e-01f, -3.77855003e-01f, -3.56087446e-01f, 2.01792061e-01f, 2.67636210e-01f, -1.85442820e-01f, 5.92678547e-01f, 1.51997432e-01f, 3.50196600e-01f, 3.70529264e-01f};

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
    a0 += 4.28698331e-01f * x[5];
    a3 += -3.21396619e-01f * x[19];
    a5 += -1.00713825e+00f * x[1];
    a5 += -7.60943711e-01f * x[3];
    a5 += -5.44902503e-01f * x[9];
    a5 += 3.03790092e-01f * x[11];
    a5 += -2.11107969e-01f * x[13];
    a5 += 3.10286343e-01f * x[15];
    a5 += -3.28697115e-01f * x[23];
    a5 += -5.95538318e-01f * x[27];
    a5 += 3.31332296e-01f * x[35];
    a5 += -3.18561047e-01f * x[37];
    a6 += -3.55203867e-01f * x[1];
    a6 += 3.87103051e-01f * x[7];
    a6 += 2.37007394e-01f * x[11];
    a7 += -1.64572453e+00f * x[1];
    a7 += -3.01429093e-01f * x[5];
    a7 += -2.56767571e-01f * x[13];
    a7 += -2.25852858e-02f * x[17];
    a7 += -1.86290383e-01f * x[21];
    a7 += -1.57935753e-01f * x[39];

    /* W_hh @ h_prev */
    a0 += 6.66861176e-01f * h_prev[0];
    a0 += -1.71500117e-01f * h_prev[1];
    a0 += -5.03368020e-01f * h_prev[5];
    a0 += 3.86316121e-01f * h_prev[6];
    a0 += 4.67237443e-01f * h_prev[7];
    a3 += 7.36525655e-01f * h_prev[3];
    a3 += 5.43368518e-01f * h_prev[5];
    a3 += -3.77855003e-01f * h_prev[7];
    a5 += -3.56087446e-01f * h_prev[0];
    a5 += 2.01792061e-01f * h_prev[1];
    a5 += 2.67636210e-01f * h_prev[5];
    a5 += -1.85442820e-01f * h_prev[7];
    a6 += 5.92678547e-01f * h_prev[6];
    a6 += 1.51997432e-01f * h_prev[7];
    a7 += 3.50196600e-01f * h_prev[1];
    a7 += 3.70529264e-01f * h_prev[7];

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

/* Sparse linear: output (8 -> 3), 4 non-zero / 24 */
static const int output_row_ptr[4] = {0, 1, 2, 4};
static const int output_col_idx[4] = {3, 7, 5, 7};
static const float output_vals[4] = {-1.27016261e-01f, -2.76460052e-01f, 4.08808023e-01f, -1.58891067e-01f};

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
