/* Auto-generated sparse RNN implementation */
/* Architecture: rnn */
/* Non-zero weights: 82 / 408 (20.1% dense) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEQ_LEN 100
#define INPUT_DIM 40
#define HIDDEN_DIM 8
#define OUTPUT_DIM 3

/* RNN step: h_new = relu(W_ih @ x + W_hh @ h_prev [+ bias]) */
/* W_ih: 55 non-zero / 320, W_hh: 21 non-zero / 64 */
static const int rnn_wih_row_ptr[9] = {0, 5, 18, 18, 19, 19, 37, 47, 55};
static const int rnn_wih_col_idx[55] = {5, 9, 15, 17, 27, 3, 5, 7, 10, 13, 14, 18, 19, 22, 27, 30, 32, 39, 19, 1, 3, 4, 7, 9, 10, 11, 13, 15, 23, 24, 27, 28, 29, 30, 35, 37, 39, 1, 3, 5, 7, 9, 11, 29, 33, 35, 39, 1, 5, 7, 13, 17, 21, 27, 39};
static const float rnn_wih_vals[55] = {4.95582014e-01f, 1.70430124e-01f, 1.71601340e-01f, -9.47193056e-02f, 1.93871185e-01f, -1.47763789e-01f, 2.60860980e-01f, 3.33154678e-01f, -2.12761000e-01f, 2.23440364e-01f, -1.93978399e-01f, -2.37347841e-01f, -5.03845187e-03f, -2.00094610e-01f, 2.00138241e-01f, -2.34228253e-01f, -1.83526173e-01f, 1.16854697e-01f, -3.93537641e-01f, -7.63127804e-01f, -8.20462704e-01f, 1.63315266e-01f, -1.68552428e-01f, -6.28052950e-01f, -1.39237776e-01f, 1.37883693e-01f, -3.60255867e-01f, 1.78408533e-01f, -4.13119972e-01f, 1.62531286e-01f, -6.43460512e-01f, -1.64341241e-01f, -8.09964985e-02f, -2.03905642e-01f, 2.41982773e-01f, -3.71111721e-01f, 1.56122178e-01f, -3.14667791e-01f, 1.55004067e-02f, -1.51045531e-01f, 4.03752297e-01f, -2.91525126e-02f, 3.03168148e-01f, -1.55228168e-01f, -1.89371124e-01f, 1.65497079e-01f, 2.00211078e-01f, -1.50056827e+00f, -3.46431613e-01f, 1.22314639e-01f, -3.75321358e-01f, -2.37636134e-01f, -3.76473725e-01f, -1.82399079e-01f, -3.19806874e-01f};
static const int rnn_whh_row_ptr[9] = {0, 5, 9, 9, 12, 12, 17, 19, 21};
static const int rnn_whh_col_idx[21] = {0, 1, 5, 6, 7, 1, 5, 6, 7, 3, 5, 7, 0, 1, 5, 6, 7, 6, 7, 1, 7};
static const float rnn_whh_vals[21] = {6.95763648e-01f, -2.57346272e-01f, -4.58087236e-01f, 3.14697444e-01f, 4.71410662e-01f, 1.91806704e-01f, 3.45189542e-01f, -2.21914247e-01f, 3.77505511e-01f, 7.93691039e-01f, 6.13933623e-01f, -3.37979376e-01f, -3.66677403e-01f, 2.42976040e-01f, 2.00647086e-01f, 9.68702957e-02f, -1.86568260e-01f, 5.48274875e-01f, 1.15662888e-01f, 3.31238031e-01f, 3.61349076e-01f};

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
    a0 += 4.95582014e-01f * x[5];
    a0 += 1.70430124e-01f * x[9];
    a0 += 1.71601340e-01f * x[15];
    a0 += -9.47193056e-02f * x[17];
    a0 += 1.93871185e-01f * x[27];
    a1 += -1.47763789e-01f * x[3];
    a1 += 2.60860980e-01f * x[5];
    a1 += 3.33154678e-01f * x[7];
    a1 += -2.12761000e-01f * x[10];
    a1 += 2.23440364e-01f * x[13];
    a1 += -1.93978399e-01f * x[14];
    a1 += -2.37347841e-01f * x[18];
    a1 += -5.03845187e-03f * x[19];
    a1 += -2.00094610e-01f * x[22];
    a1 += 2.00138241e-01f * x[27];
    a1 += -2.34228253e-01f * x[30];
    a1 += -1.83526173e-01f * x[32];
    a1 += 1.16854697e-01f * x[39];
    a3 += -3.93537641e-01f * x[19];
    a5 += -7.63127804e-01f * x[1];
    a5 += -8.20462704e-01f * x[3];
    a5 += 1.63315266e-01f * x[4];
    a5 += -1.68552428e-01f * x[7];
    a5 += -6.28052950e-01f * x[9];
    a5 += -1.39237776e-01f * x[10];
    a5 += 1.37883693e-01f * x[11];
    a5 += -3.60255867e-01f * x[13];
    a5 += 1.78408533e-01f * x[15];
    a5 += -4.13119972e-01f * x[23];
    a5 += 1.62531286e-01f * x[24];
    a5 += -6.43460512e-01f * x[27];
    a5 += -1.64341241e-01f * x[28];
    a5 += -8.09964985e-02f * x[29];
    a5 += -2.03905642e-01f * x[30];
    a5 += 2.41982773e-01f * x[35];
    a5 += -3.71111721e-01f * x[37];
    a5 += 1.56122178e-01f * x[39];
    a6 += -3.14667791e-01f * x[1];
    a6 += 1.55004067e-02f * x[3];
    a6 += -1.51045531e-01f * x[5];
    a6 += 4.03752297e-01f * x[7];
    a6 += -2.91525126e-02f * x[9];
    a6 += 3.03168148e-01f * x[11];
    a6 += -1.55228168e-01f * x[29];
    a6 += -1.89371124e-01f * x[33];
    a6 += 1.65497079e-01f * x[35];
    a6 += 2.00211078e-01f * x[39];
    a7 += -1.50056827e+00f * x[1];
    a7 += -3.46431613e-01f * x[5];
    a7 += 1.22314639e-01f * x[7];
    a7 += -3.75321358e-01f * x[13];
    a7 += -2.37636134e-01f * x[17];
    a7 += -3.76473725e-01f * x[21];
    a7 += -1.82399079e-01f * x[27];
    a7 += -3.19806874e-01f * x[39];

    /* W_hh @ h_prev */
    a0 += 6.95763648e-01f * h_prev[0];
    a0 += -2.57346272e-01f * h_prev[1];
    a0 += -4.58087236e-01f * h_prev[5];
    a0 += 3.14697444e-01f * h_prev[6];
    a0 += 4.71410662e-01f * h_prev[7];
    a1 += 1.91806704e-01f * h_prev[1];
    a1 += 3.45189542e-01f * h_prev[5];
    a1 += -2.21914247e-01f * h_prev[6];
    a1 += 3.77505511e-01f * h_prev[7];
    a3 += 7.93691039e-01f * h_prev[3];
    a3 += 6.13933623e-01f * h_prev[5];
    a3 += -3.37979376e-01f * h_prev[7];
    a5 += -3.66677403e-01f * h_prev[0];
    a5 += 2.42976040e-01f * h_prev[1];
    a5 += 2.00647086e-01f * h_prev[5];
    a5 += 9.68702957e-02f * h_prev[6];
    a5 += -1.86568260e-01f * h_prev[7];
    a6 += 5.48274875e-01f * h_prev[6];
    a6 += 1.15662888e-01f * h_prev[7];
    a7 += 3.31238031e-01f * h_prev[1];
    a7 += 3.61349076e-01f * h_prev[7];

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

/* Sparse linear: output (8 -> 3), 6 non-zero / 24 */
static const int output_row_ptr[4] = {0, 1, 4, 6};
static const int output_col_idx[6] = {3, 1, 5, 7, 5, 7};
static const float output_vals[6] = {-1.83433488e-01f, -3.60724270e-01f, -1.34262145e-01f, -1.44915223e-01f, 1.91059142e-01f, -1.18736625e-01f};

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
