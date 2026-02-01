/* Auto-generated sparse RNN implementation */
/* Architecture: rnn */
/* Non-zero weights: 95 / 944 (10.1% dense) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEQ_LEN 100
#define INPUT_DIM 40
#define HIDDEN_DIM 16
#define OUTPUT_DIM 3

/* RNN step: h_new = relu(W_ih @ x + W_hh @ h_prev [+ bias]) */
/* W_ih: 54 non-zero / 640, W_hh: 35 non-zero / 256 */
static const int rnn_wih_row_ptr[17] = {0, 1, 1, 5, 5, 5, 20, 22, 22, 28, 28, 47, 47, 54, 54, 54, 54};
static const int rnn_wih_col_idx[54] = {23, 1, 3, 7, 9, 1, 3, 5, 7, 11, 17, 23, 27, 29, 30, 31, 33, 34, 38, 39, 1, 9, 1, 3, 5, 7, 15, 19, 1, 2, 3, 4, 5, 7, 9, 11, 15, 17, 19, 21, 23, 27, 29, 31, 33, 38, 39, 1, 3, 5, 9, 11, 21, 29};
static const float rnn_wih_vals[54] = {-4.20462012e-01f, -4.22879171e+00f, 6.55039191e-01f, 3.71949196e-01f, -4.15632963e-01f, -3.09713602e-01f, 3.18055540e-01f, 9.92088988e-02f, 6.97588444e-01f, -6.64348826e-02f, 2.59584725e-01f, -9.96137112e-02f, -1.68831334e-01f, -4.68942486e-02f, -6.21250384e-02f, -7.40223452e-02f, -1.66591316e-01f, -4.28929403e-02f, -2.94898618e-02f, 2.44444534e-01f, -2.19828054e-01f, -6.17385730e-02f, -8.05705711e-02f, 2.36246854e-01f, 1.08143725e-01f, 1.90461740e-01f, 1.01163037e-01f, 1.45050272e-01f, 4.03585166e-01f, -6.28440157e-02f, -5.32706499e-01f, -6.79319352e-02f, 1.53980464e-01f, -6.99787676e-01f, 1.01084471e-01f, -1.16841696e-01f, 5.69095574e-02f, -3.36394668e-01f, 1.37926966e-01f, -5.29825613e-02f, 7.62330145e-02f, 1.61811262e-01f, 1.68608800e-01f, 1.08577721e-01f, 2.36201927e-01f, 1.38238445e-01f, -2.79388785e-01f, -1.19160831e-01f, -5.45175612e-01f, 5.70607483e-01f, 2.89145023e-01f, -6.85742915e-01f, -3.30170453e-01f, 3.66799921e-01f};
static const int rnn_whh_row_ptr[17] = {0, 4, 4, 7, 7, 7, 13, 17, 17, 20, 20, 26, 26, 31, 33, 35, 35};
static const int rnn_whh_col_idx[35] = {0, 2, 6, 14, 2, 6, 8, 2, 6, 8, 10, 12, 14, 5, 6, 8, 14, 2, 6, 8, 2, 5, 8, 10, 12, 14, 2, 6, 8, 10, 14, 6, 10, 5, 14};
static const float rnn_whh_vals[35] = {7.85966635e-01f, 4.72882956e-01f, -1.87923819e-01f, -3.57520640e-01f, -6.53979123e-01f, -1.52060926e-01f, 3.77011951e-03f, 1.09906578e+00f, 1.69613823e-01f, -3.04045230e-01f, 2.49290764e-01f, -4.17300820e-01f, -1.32365584e-01f, 1.18819368e+00f, 5.59389710e-01f, 1.12338001e-02f, 4.41661507e-01f, 9.59763527e-01f, 1.98795468e-01f, 8.00788641e-01f, -4.62241024e-01f, 4.14900780e-01f, 3.82835716e-01f, 5.44016480e-01f, 1.92710012e-01f, 7.67355785e-02f, 2.60541946e-01f, -1.91860214e-01f, 4.27634805e-01f, -3.52753460e-01f, 1.03206322e-01f, 3.89345616e-01f, -2.67986208e-01f, 2.79853344e+00f, 8.55270028e-01f};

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
    a0 += -4.20462012e-01f * x[23];
    a2 += -4.22879171e+00f * x[1];
    a2 += 6.55039191e-01f * x[3];
    a2 += 3.71949196e-01f * x[7];
    a2 += -4.15632963e-01f * x[9];
    a5 += -3.09713602e-01f * x[1];
    a5 += 3.18055540e-01f * x[3];
    a5 += 9.92088988e-02f * x[5];
    a5 += 6.97588444e-01f * x[7];
    a5 += -6.64348826e-02f * x[11];
    a5 += 2.59584725e-01f * x[17];
    a5 += -9.96137112e-02f * x[23];
    a5 += -1.68831334e-01f * x[27];
    a5 += -4.68942486e-02f * x[29];
    a5 += -6.21250384e-02f * x[30];
    a5 += -7.40223452e-02f * x[31];
    a5 += -1.66591316e-01f * x[33];
    a5 += -4.28929403e-02f * x[34];
    a5 += -2.94898618e-02f * x[38];
    a5 += 2.44444534e-01f * x[39];
    a6 += -2.19828054e-01f * x[1];
    a6 += -6.17385730e-02f * x[9];
    a8 += -8.05705711e-02f * x[1];
    a8 += 2.36246854e-01f * x[3];
    a8 += 1.08143725e-01f * x[5];
    a8 += 1.90461740e-01f * x[7];
    a8 += 1.01163037e-01f * x[15];
    a8 += 1.45050272e-01f * x[19];
    a10 += 4.03585166e-01f * x[1];
    a10 += -6.28440157e-02f * x[2];
    a10 += -5.32706499e-01f * x[3];
    a10 += -6.79319352e-02f * x[4];
    a10 += 1.53980464e-01f * x[5];
    a10 += -6.99787676e-01f * x[7];
    a10 += 1.01084471e-01f * x[9];
    a10 += -1.16841696e-01f * x[11];
    a10 += 5.69095574e-02f * x[15];
    a10 += -3.36394668e-01f * x[17];
    a10 += 1.37926966e-01f * x[19];
    a10 += -5.29825613e-02f * x[21];
    a10 += 7.62330145e-02f * x[23];
    a10 += 1.61811262e-01f * x[27];
    a10 += 1.68608800e-01f * x[29];
    a10 += 1.08577721e-01f * x[31];
    a10 += 2.36201927e-01f * x[33];
    a10 += 1.38238445e-01f * x[38];
    a10 += -2.79388785e-01f * x[39];
    a12 += -1.19160831e-01f * x[1];
    a12 += -5.45175612e-01f * x[3];
    a12 += 5.70607483e-01f * x[5];
    a12 += 2.89145023e-01f * x[9];
    a12 += -6.85742915e-01f * x[11];
    a12 += -3.30170453e-01f * x[21];
    a12 += 3.66799921e-01f * x[29];

    /* W_hh @ h_prev */
    a0 += 7.85966635e-01f * h_prev[0];
    a0 += 4.72882956e-01f * h_prev[2];
    a0 += -1.87923819e-01f * h_prev[6];
    a0 += -3.57520640e-01f * h_prev[14];
    a2 += -6.53979123e-01f * h_prev[2];
    a2 += -1.52060926e-01f * h_prev[6];
    a2 += 3.77011951e-03f * h_prev[8];
    a5 += 1.09906578e+00f * h_prev[2];
    a5 += 1.69613823e-01f * h_prev[6];
    a5 += -3.04045230e-01f * h_prev[8];
    a5 += 2.49290764e-01f * h_prev[10];
    a5 += -4.17300820e-01f * h_prev[12];
    a5 += -1.32365584e-01f * h_prev[14];
    a6 += 1.18819368e+00f * h_prev[5];
    a6 += 5.59389710e-01f * h_prev[6];
    a6 += 1.12338001e-02f * h_prev[8];
    a6 += 4.41661507e-01f * h_prev[14];
    a8 += 9.59763527e-01f * h_prev[2];
    a8 += 1.98795468e-01f * h_prev[6];
    a8 += 8.00788641e-01f * h_prev[8];
    a10 += -4.62241024e-01f * h_prev[2];
    a10 += 4.14900780e-01f * h_prev[5];
    a10 += 3.82835716e-01f * h_prev[8];
    a10 += 5.44016480e-01f * h_prev[10];
    a10 += 1.92710012e-01f * h_prev[12];
    a10 += 7.67355785e-02f * h_prev[14];
    a12 += 2.60541946e-01f * h_prev[2];
    a12 += -1.91860214e-01f * h_prev[6];
    a12 += 4.27634805e-01f * h_prev[8];
    a12 += -3.52753460e-01f * h_prev[10];
    a12 += 1.03206322e-01f * h_prev[14];
    a13 += 3.89345616e-01f * h_prev[6];
    a13 += -2.67986208e-01f * h_prev[10];
    a14 += 2.79853344e+00f * h_prev[5];
    a14 += 8.55270028e-01f * h_prev[14];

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

/* Sparse linear: output (16 -> 3), 6 non-zero / 48 */
static const int output_row_ptr[4] = {0, 0, 4, 6};
static const int output_col_idx[6] = {2, 6, 8, 10, 6, 8};
static const float output_vals[6] = {-1.91236369e-03f, -3.00536215e-01f, 1.37980133e-01f, -8.20759237e-02f, 2.20779210e-01f, -1.62645429e-01f};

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
