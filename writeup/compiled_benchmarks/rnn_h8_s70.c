/* Auto-generated sparse RNN implementation */
/* Architecture: rnn */
/* Non-zero weights: 123 / 408 (30.1% dense) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEQ_LEN 100
#define INPUT_DIM 40
#define HIDDEN_DIM 8
#define OUTPUT_DIM 3

/* RNN step: h_new = relu(W_ih @ x + W_hh @ h_prev [+ bias]) */
/* W_ih: 82 non-zero / 320, W_hh: 29 non-zero / 64 */
static const int rnn_wih_row_ptr[9] = {0, 5, 25, 25, 28, 28, 54, 74, 82};
static const int rnn_wih_col_idx[82] = {5, 9, 15, 17, 27, 3, 4, 5, 7, 9, 10, 13, 14, 17, 18, 19, 22, 27, 29, 30, 31, 32, 33, 36, 39, 11, 13, 19, 1, 3, 4, 5, 7, 9, 10, 11, 13, 14, 15, 16, 18, 22, 23, 24, 25, 26, 27, 28, 29, 30, 35, 37, 38, 39, 0, 1, 2, 3, 5, 7, 9, 11, 12, 13, 15, 20, 24, 26, 29, 33, 34, 35, 37, 39, 1, 5, 7, 13, 17, 21, 27, 39};
static const float rnn_wih_vals[82] = {3.38407129e-01f, 1.21545836e-01f, 1.41860023e-01f, -1.46241128e-01f, 1.50388807e-01f, -4.11557913e-01f, -1.81125835e-01f, 1.70898646e-01f, 3.85321349e-01f, 9.71152484e-02f, -2.16509044e-01f, 2.67709881e-01f, -1.96921155e-01f, 4.98717092e-02f, -2.41346836e-01f, -2.67238826e-01f, -2.02749178e-01f, 2.16101080e-01f, -3.11061651e-01f, -2.37171009e-01f, -2.83568472e-01f, -1.88884288e-01f, -2.18579814e-01f, -1.49125636e-01f, 2.52637595e-01f, 2.45247185e-01f, 1.51736543e-01f, -5.01286983e-01f, -5.14318228e-01f, -8.58933985e-01f, 1.85993865e-01f, 1.00176729e-01f, -2.37051770e-01f, -6.19053304e-01f, -1.24510437e-01f, 7.77644366e-02f, -3.56771737e-01f, 1.39371514e-01f, 1.40659362e-01f, -8.25030580e-02f, -9.08797160e-02f, -7.64835551e-02f, -4.02321905e-01f, 1.87368497e-01f, 7.98176005e-02f, -9.95743051e-02f, -6.16427720e-01f, -1.48567587e-01f, -1.90682784e-01f, -1.86605796e-01f, 2.44884476e-01f, -4.26138371e-01f, -1.04266979e-01f, 1.98666558e-01f, -2.61914313e-01f, -3.18059266e-01f, -2.07804397e-01f, 2.80910760e-01f, -1.43673331e-01f, 3.44093919e-01f, -1.53596342e-01f, 2.44700953e-01f, -2.72753239e-01f, -7.91849867e-02f, 1.71897471e-01f, -2.96991318e-01f, -1.82405815e-01f, -2.98682660e-01f, -1.48240194e-01f, -1.85838670e-01f, -2.49322459e-01f, 1.47137001e-01f, -1.83884650e-01f, 1.72514036e-01f, -1.49057031e+00f, -3.64790767e-01f, 2.74341583e-01f, -2.80308664e-01f, -9.66450796e-02f, -3.19597304e-01f, -1.95679665e-01f, -1.67620555e-01f};
static const int rnn_whh_row_ptr[9] = {0, 5, 11, 11, 14, 18, 24, 27, 29};
static const int rnn_whh_col_idx[29] = {0, 1, 5, 6, 7, 0, 1, 4, 5, 6, 7, 3, 5, 7, 0, 4, 6, 7, 0, 1, 4, 5, 6, 7, 4, 6, 7, 1, 7};
static const float rnn_whh_vals[29] = {6.90092325e-01f, -5.42815089e-01f, -4.47699547e-01f, 2.90442407e-01f, 4.67007607e-01f, 4.56748232e-02f, 2.61235088e-01f, 2.65457720e-01f, 3.20981771e-01f, -3.55639547e-01f, 3.83690506e-01f, 8.35159004e-01f, 6.23008788e-01f, -2.79935151e-01f, 2.37660408e-01f, 6.03935719e-01f, -1.14247568e-01f, -7.90629983e-02f, -3.40263277e-01f, 3.41081858e-01f, 1.90585017e-01f, 2.18131810e-01f, 1.21284716e-01f, -2.08758563e-01f, -1.26714915e-01f, 8.22333276e-01f, 2.33609870e-01f, 4.76492584e-01f, 3.70688766e-01f};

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
    a0 += 3.38407129e-01f * x[5];
    a0 += 1.21545836e-01f * x[9];
    a0 += 1.41860023e-01f * x[15];
    a0 += -1.46241128e-01f * x[17];
    a0 += 1.50388807e-01f * x[27];
    a1 += -4.11557913e-01f * x[3];
    a1 += -1.81125835e-01f * x[4];
    a1 += 1.70898646e-01f * x[5];
    a1 += 3.85321349e-01f * x[7];
    a1 += 9.71152484e-02f * x[9];
    a1 += -2.16509044e-01f * x[10];
    a1 += 2.67709881e-01f * x[13];
    a1 += -1.96921155e-01f * x[14];
    a1 += 4.98717092e-02f * x[17];
    a1 += -2.41346836e-01f * x[18];
    a1 += -2.67238826e-01f * x[19];
    a1 += -2.02749178e-01f * x[22];
    a1 += 2.16101080e-01f * x[27];
    a1 += -3.11061651e-01f * x[29];
    a1 += -2.37171009e-01f * x[30];
    a1 += -2.83568472e-01f * x[31];
    a1 += -1.88884288e-01f * x[32];
    a1 += -2.18579814e-01f * x[33];
    a1 += -1.49125636e-01f * x[36];
    a1 += 2.52637595e-01f * x[39];
    a3 += 2.45247185e-01f * x[11];
    a3 += 1.51736543e-01f * x[13];
    a3 += -5.01286983e-01f * x[19];
    a5 += -5.14318228e-01f * x[1];
    a5 += -8.58933985e-01f * x[3];
    a5 += 1.85993865e-01f * x[4];
    a5 += 1.00176729e-01f * x[5];
    a5 += -2.37051770e-01f * x[7];
    a5 += -6.19053304e-01f * x[9];
    a5 += -1.24510437e-01f * x[10];
    a5 += 7.77644366e-02f * x[11];
    a5 += -3.56771737e-01f * x[13];
    a5 += 1.39371514e-01f * x[14];
    a5 += 1.40659362e-01f * x[15];
    a5 += -8.25030580e-02f * x[16];
    a5 += -9.08797160e-02f * x[18];
    a5 += -7.64835551e-02f * x[22];
    a5 += -4.02321905e-01f * x[23];
    a5 += 1.87368497e-01f * x[24];
    a5 += 7.98176005e-02f * x[25];
    a5 += -9.95743051e-02f * x[26];
    a5 += -6.16427720e-01f * x[27];
    a5 += -1.48567587e-01f * x[28];
    a5 += -1.90682784e-01f * x[29];
    a5 += -1.86605796e-01f * x[30];
    a5 += 2.44884476e-01f * x[35];
    a5 += -4.26138371e-01f * x[37];
    a5 += -1.04266979e-01f * x[38];
    a5 += 1.98666558e-01f * x[39];
    a6 += -2.61914313e-01f * x[0];
    a6 += -3.18059266e-01f * x[1];
    a6 += -2.07804397e-01f * x[2];
    a6 += 2.80910760e-01f * x[3];
    a6 += -1.43673331e-01f * x[5];
    a6 += 3.44093919e-01f * x[7];
    a6 += -1.53596342e-01f * x[9];
    a6 += 2.44700953e-01f * x[11];
    a6 += -2.72753239e-01f * x[12];
    a6 += -7.91849867e-02f * x[13];
    a6 += 1.71897471e-01f * x[15];
    a6 += -2.96991318e-01f * x[20];
    a6 += -1.82405815e-01f * x[24];
    a6 += -2.98682660e-01f * x[26];
    a6 += -1.48240194e-01f * x[29];
    a6 += -1.85838670e-01f * x[33];
    a6 += -2.49322459e-01f * x[34];
    a6 += 1.47137001e-01f * x[35];
    a6 += -1.83884650e-01f * x[37];
    a6 += 1.72514036e-01f * x[39];
    a7 += -1.49057031e+00f * x[1];
    a7 += -3.64790767e-01f * x[5];
    a7 += 2.74341583e-01f * x[7];
    a7 += -2.80308664e-01f * x[13];
    a7 += -9.66450796e-02f * x[17];
    a7 += -3.19597304e-01f * x[21];
    a7 += -1.95679665e-01f * x[27];
    a7 += -1.67620555e-01f * x[39];

    /* W_hh @ h_prev */
    a0 += 6.90092325e-01f * h_prev[0];
    a0 += -5.42815089e-01f * h_prev[1];
    a0 += -4.47699547e-01f * h_prev[5];
    a0 += 2.90442407e-01f * h_prev[6];
    a0 += 4.67007607e-01f * h_prev[7];
    a1 += 4.56748232e-02f * h_prev[0];
    a1 += 2.61235088e-01f * h_prev[1];
    a1 += 2.65457720e-01f * h_prev[4];
    a1 += 3.20981771e-01f * h_prev[5];
    a1 += -3.55639547e-01f * h_prev[6];
    a1 += 3.83690506e-01f * h_prev[7];
    a3 += 8.35159004e-01f * h_prev[3];
    a3 += 6.23008788e-01f * h_prev[5];
    a3 += -2.79935151e-01f * h_prev[7];
    a4 += 2.37660408e-01f * h_prev[0];
    a4 += 6.03935719e-01f * h_prev[4];
    a4 += -1.14247568e-01f * h_prev[6];
    a4 += -7.90629983e-02f * h_prev[7];
    a5 += -3.40263277e-01f * h_prev[0];
    a5 += 3.41081858e-01f * h_prev[1];
    a5 += 1.90585017e-01f * h_prev[4];
    a5 += 2.18131810e-01f * h_prev[5];
    a5 += 1.21284716e-01f * h_prev[6];
    a5 += -2.08758563e-01f * h_prev[7];
    a6 += -1.26714915e-01f * h_prev[4];
    a6 += 8.22333276e-01f * h_prev[6];
    a6 += 2.33609870e-01f * h_prev[7];
    a7 += 4.76492584e-01f * h_prev[1];
    a7 += 3.70688766e-01f * h_prev[7];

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
static const float output_vals[12] = {-1.78725988e-01f, 2.71801353e-01f, 1.05305865e-01f, -3.13722296e-03f, -3.69689912e-01f, -1.08392745e-01f, -1.19038358e-01f, -6.76978752e-02f, -2.53529042e-01f, 9.10275057e-02f, 1.97209045e-01f, 2.70906128e-02f};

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
