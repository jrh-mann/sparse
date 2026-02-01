/* Auto-generated sparse RNN implementation */
/* Model: MicroRNN_MC, hidden_dim=32, input=40, output=3, ReLU activation */
/* Non-zero weights: W_ih=73, W_hh=140, W_out=33, total=246 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIDDEN_DIM 32
#define INPUT_DIM 40
#define OUTPUT_DIM 3
#define SEQ_LEN 100

/* Compute one RNN timestep: new_h = ReLU(W_ih @ x + W_hh @ h_prev) */
static void rnn_step(const float *x, const float *h_prev, float *h_new) {
    float acc[HIDDEN_DIM];
    memset(acc, 0, sizeof(acc));

    /* W_ih @ x — input-to-hidden (sparse) */
    acc[0] += 1.18899224e-02f * x[2];
    acc[0] += -2.83738673e-01f * x[3];
    acc[1] += 1.33904234e-01f * x[5];
    acc[1] += 7.44579375e-01f * x[27];
    acc[3] += -1.64158249e+00f * x[1];
    acc[4] += 4.27692503e-01f * x[1];
    acc[5] += 5.45100011e-02f * x[26];
    acc[5] += 3.39646675e-02f * x[30];
    acc[5] += 6.71836808e-02f * x[32];
    acc[5] += 1.37133105e-02f * x[34];
    acc[5] += 4.23144491e-04f * x[38];
    acc[6] += 2.43347138e-02f * x[0];
    acc[6] += 4.18436453e-02f * x[2];
    acc[6] += 1.32408449e-02f * x[4];
    acc[6] += 2.38724872e-02f * x[6];
    acc[6] += -1.63215902e-02f * x[16];
    acc[6] += -1.19984150e-02f * x[18];
    acc[6] += -3.74475360e-01f * x[19];
    acc[6] += 4.43400651e-01f * x[27];
    acc[7] += -3.52048606e-01f * x[36];
    acc[9] += 4.15338725e-02f * x[4];
    acc[9] += 3.79290096e-02f * x[8];
    acc[9] += -1.20589539e-01f * x[38];
    acc[10] += 4.61620837e-02f * x[7];
    acc[10] += 4.05369788e-01f * x[23];
    acc[12] += -6.40895188e-01f * x[1];
    acc[12] += 6.03784680e-01f * x[3];
    acc[13] += -4.46761131e-01f * x[1];
    acc[13] += 2.45197058e-01f * x[3];
    acc[14] += -9.64821726e-02f * x[21];
    acc[14] += 5.31298161e-01f * x[23];
    acc[14] += 4.67753317e-03f * x[36];
    acc[15] += -4.68028009e-01f * x[21];
    acc[16] += -4.08045232e-01f * x[3];
    acc[16] += -1.08302124e-01f * x[34];
    acc[16] += -1.50113866e-01f * x[38];
    acc[17] += 5.58365770e-02f * x[6];
    acc[17] += -2.06043929e-01f * x[27];
    acc[17] += -7.08382204e-02f * x[32];
    acc[19] += -2.14674413e-01f * x[38];
    acc[20] += 1.70114785e-01f * x[23];
    acc[20] += -1.04017630e-01f * x[31];
    acc[20] += -1.28847687e-02f * x[36];
    acc[20] += -1.55319450e-02f * x[38];
    acc[21] += 8.41544047e-02f * x[1];
    acc[21] += -1.40428925e+00f * x[3];
    acc[21] += -1.73420161e-02f * x[5];
    acc[21] += -3.33882540e-01f * x[7];
    acc[21] += 1.32762641e-01f * x[34];
    acc[22] += 2.51448363e-01f * x[23];
    acc[24] += 8.31366926e-02f * x[0];
    acc[24] += 8.81313980e-02f * x[2];
    acc[24] += -4.52198625e-01f * x[3];
    acc[24] += 5.99546693e-02f * x[6];
    acc[24] += -1.24454781e-01f * x[7];
    acc[24] += 5.57452701e-02f * x[8];
    acc[24] += -2.42912360e-02f * x[11];
    acc[24] += -7.22296536e-02f * x[19];
    acc[24] += -7.07514957e-02f * x[34];
    acc[24] += -7.96402320e-02f * x[38];
    acc[25] += 4.73646432e-01f * x[1];
    acc[25] += -4.48226929e-01f * x[28];
    acc[27] += -2.95909196e-01f * x[6];
    acc[28] += -6.63846731e-02f * x[6];
    acc[29] += -4.79086600e-02f * x[0];
    acc[29] += -2.54776150e-01f * x[1];
    acc[29] += -4.66215014e-02f * x[2];
    acc[29] += -3.34199928e-02f * x[27];
    acc[29] += 1.06206551e-01f * x[36];
    acc[29] += 1.17719546e-01f * x[38];
    acc[29] += -3.84899437e-01f * x[39];
    acc[31] += -4.32162642e-01f * x[16];
    acc[31] += -4.29737568e-01f * x[20];

    /* W_hh @ h_prev — hidden-to-hidden (sparse) */
    acc[0] += -7.78024793e-01f * h_prev[0];
    acc[0] += -9.10427690e-01f * h_prev[3];
    acc[0] += 7.78722391e-02f * h_prev[5];
    acc[0] += -5.10627450e-03f * h_prev[6];
    acc[0] += -1.09060240e+00f * h_prev[8];
    acc[0] += 3.92868936e-01f * h_prev[12];
    acc[0] += -1.88545331e-01f * h_prev[20];
    acc[0] += 5.71756303e-01f * h_prev[29];
    acc[1] += 5.78704894e-01f * h_prev[16];
    acc[1] += 3.18350643e-01f * h_prev[17];
    acc[1] += 1.04898356e-01f * h_prev[24];
    acc[1] += 2.23037377e-01f * h_prev[29];
    acc[1] += -5.18617988e-01f * h_prev[30];
    acc[2] += 4.78711754e-01f * h_prev[8];
    acc[2] += 7.82712042e-01f * h_prev[27];
    acc[3] += -8.85393083e-01f * h_prev[4];
    acc[3] += 3.85817528e-01f * h_prev[18];
    acc[3] += 1.64767325e-01f * h_prev[20];
    acc[3] += -8.89403164e-01f * h_prev[21];
    acc[3] += -3.54239680e-02f * h_prev[24];
    acc[3] += -1.70702374e+00f * h_prev[27];
    acc[3] += -9.67424870e-01f * h_prev[31];
    acc[4] += 6.63178802e-01f * h_prev[3];
    acc[4] += -1.02693832e+00f * h_prev[21];
    acc[5] += -8.03085208e-01f * h_prev[0];
    acc[5] += -9.21070218e-01f * h_prev[5];
    acc[5] += 1.57801863e-02f * h_prev[6];
    acc[5] += 1.48879981e+00f * h_prev[10];
    acc[5] += -1.00753880e+00f * h_prev[14];
    acc[5] += 4.11352426e-01f * h_prev[19];
    acc[5] += -1.48519680e-01f * h_prev[24];
    acc[6] += 7.43562520e-01f * h_prev[11];
    acc[6] += -4.75013435e-01f * h_prev[14];
    acc[6] += 1.75144002e-01f * h_prev[17];
    acc[6] += -6.60061121e-01f * h_prev[20];
    acc[7] += -4.43803549e-01f * h_prev[2];
    acc[7] += 6.08212650e-01f * h_prev[7];
    acc[7] += 5.58826149e-01f * h_prev[9];
    acc[7] += 1.03761125e+00f * h_prev[18];
    acc[8] += 5.68678498e-01f * h_prev[0];
    acc[8] += -4.99568462e-01f * h_prev[6];
    acc[8] += 5.44647098e-01f * h_prev[10];
    acc[8] += 5.89006662e-01f * h_prev[15];
    acc[8] += -2.60333210e-01f * h_prev[29];
    acc[9] += 1.23698175e+00f * h_prev[5];
    acc[9] += 8.36455107e-01f * h_prev[9];
    acc[9] += 7.78836429e-01f * h_prev[10];
    acc[9] += 1.06700313e+00f * h_prev[13];
    acc[9] += -2.01080237e-02f * h_prev[17];
    acc[9] += -4.16483842e-02f * h_prev[21];
    acc[9] += 9.74688232e-02f * h_prev[24];
    acc[10] += -2.27672052e+00f * h_prev[3];
    acc[10] += -9.80079174e-01f * h_prev[10];
    acc[10] += -9.87734050e-02f * h_prev[20];
    acc[10] += 4.20669883e-01f * h_prev[21];
    acc[10] += -3.77962500e-01f * h_prev[22];
    acc[10] += 6.24335967e-02f * h_prev[24];
    acc[10] += 5.72855696e-02f * h_prev[29];
    acc[11] += 1.33497214e+00f * h_prev[8];
    acc[11] += 6.52078032e-01f * h_prev[11];
    acc[12] += 2.21651316e-01f * h_prev[12];
    acc[12] += 3.66880387e-01f * h_prev[21];
    acc[13] += -7.46751189e-01f * h_prev[3];
    acc[13] += -2.26603240e-01f * h_prev[6];
    acc[13] += -6.09473109e-01f * h_prev[12];
    acc[13] += -1.24000287e+00f * h_prev[13];
    acc[14] += -4.68158156e-01f * h_prev[16];
    acc[14] += 3.40783536e-01f * h_prev[17];
    acc[14] += -4.90505427e-01f * h_prev[30];
    acc[15] += -9.55124915e-01f * h_prev[15];
    acc[15] += -1.08135879e+00f * h_prev[21];
    acc[15] += -5.08945346e-01f * h_prev[25];
    acc[16] += -5.07274747e-01f * h_prev[15];
    acc[16] += 7.58591592e-01f * h_prev[16];
    acc[16] += -5.92340708e-01f * h_prev[31];
    acc[17] += -1.49792171e+00f * h_prev[1];
    acc[17] += 4.87653553e-01f * h_prev[13];
    acc[17] += 9.36114967e-01f * h_prev[17];
    acc[17] += 3.12582997e-04f * h_prev[24];
    acc[18] += 8.14588189e-01f * h_prev[1];
    acc[18] += -6.47002220e-01f * h_prev[3];
    acc[18] += -9.59539950e-01f * h_prev[20];
    acc[19] += 6.30985677e-01f * h_prev[1];
    acc[20] += 1.17998086e-01f * h_prev[1];
    acc[20] += -9.67861593e-01f * h_prev[3];
    acc[20] += -4.63283472e-02f * h_prev[6];
    acc[20] += 6.63386166e-01f * h_prev[10];
    acc[20] += -6.33639157e-01f * h_prev[18];
    acc[20] += 8.57922792e-01f * h_prev[20];
    acc[20] += 2.12569952e-01f * h_prev[21];
    acc[20] += 3.52380425e-02f * h_prev[24];
    acc[21] += 5.70175469e-01f * h_prev[3];
    acc[21] += 1.74051479e-01f * h_prev[6];
    acc[21] += -4.48045969e-01f * h_prev[19];
    acc[21] += 4.47259732e-02f * h_prev[21];
    acc[21] += -4.10369277e-01f * h_prev[24];
    acc[21] += -4.06219274e-01f * h_prev[27];
    acc[21] += 2.62597531e-01f * h_prev[29];
    acc[21] += -4.10188705e-01f * h_prev[31];
    acc[22] += 6.45148218e-01f * h_prev[5];
    acc[22] += 1.33476901e+00f * h_prev[10];
    acc[22] += 7.43756413e-01f * h_prev[22];
    acc[23] += 3.71168345e-01f * h_prev[3];
    acc[23] += -1.21411252e+00f * h_prev[5];
    acc[23] += -2.28351951e+00f * h_prev[8];
    acc[23] += -1.26615608e+00f * h_prev[10];
    acc[23] += -1.87035680e+00f * h_prev[13];
    acc[23] += 6.38220072e-01f * h_prev[23];
    acc[24] += -5.87195456e-01f * h_prev[3];
    acc[24] += 2.19940826e-01f * h_prev[5];
    acc[24] += -9.92673337e-02f * h_prev[10];
    acc[24] += 5.77728078e-02f * h_prev[20];
    acc[24] += -1.38182700e-01f * h_prev[21];
    acc[24] += 7.00841248e-01f * h_prev[24];
    acc[26] += -1.15563059e+00f * h_prev[15];
    acc[26] += -5.69419205e-01f * h_prev[18];
    acc[26] += 6.28639579e-01f * h_prev[26];
    acc[27] += 3.84465337e-01f * h_prev[3];
    acc[27] += 6.13593638e-01f * h_prev[8];
    acc[27] += 1.11627698e+00f * h_prev[11];
    acc[27] += -4.10872608e-01f * h_prev[21];
    acc[27] += 4.86187160e-01f * h_prev[27];
    acc[28] += -7.35264540e-01f * h_prev[3];
    acc[28] += -1.23156011e+00f * h_prev[5];
    acc[28] += -1.85430336e+00f * h_prev[8];
    acc[28] += -2.47844720e+00f * h_prev[10];
    acc[28] += -2.45063615e+00f * h_prev[13];
    acc[28] += 4.03160840e-01f * h_prev[23];
    acc[28] += 1.33563355e-01f * h_prev[24];
    acc[28] += 9.15716588e-01f * h_prev[28];
    acc[28] += 9.29595307e-02f * h_prev[29];
    acc[29] += 1.92401066e-01f * h_prev[21];
    acc[29] += -2.65168220e-01f * h_prev[24];
    acc[29] += 7.31035948e-01f * h_prev[29];
    acc[30] += 6.45863593e-01f * h_prev[1];
    acc[30] += -8.12845111e-01f * h_prev[17];
    acc[30] += -7.13484108e-01f * h_prev[21];
    acc[30] += 9.47594821e-01f * h_prev[30];
    acc[31] += 6.49210751e-01f * h_prev[9];
    acc[31] += 5.50600410e-01f * h_prev[31];

    /* ReLU activation */
    for (int i = 0; i < HIDDEN_DIM; i++) {
        h_new[i] = acc[i] > 0.0f ? acc[i] : 0.0f;
    }
}

/* Compute output logits: logits = W_out @ h */
static void output_layer(const float *h, float *logits) {
    memset(logits, 0, OUTPUT_DIM * sizeof(float));
    logits[0] += 3.73128831e-01f * h[1];
    logits[0] += 6.55174613e-01f * h[2];
    logits[0] += 1.01336694e+00f * h[8];
    logits[0] += 5.52830398e-02f * h[9];
    logits[0] += 4.67642426e-01f * h[10];
    logits[0] += 7.42086172e-01f * h[11];
    logits[0] += 9.02387023e-01f * h[15];
    logits[0] += -5.75478017e-01f * h[17];
    logits[0] += -7.51540840e-01f * h[18];
    logits[0] += 3.88797373e-01f * h[21];
    logits[0] += 5.98745942e-01f * h[27];
    logits[0] += -6.66613102e-01f * h[28];
    logits[1] += -7.21548378e-01f * h[0];
    logits[1] += -5.55865765e-01f * h[3];
    logits[1] += -8.71831775e-01f * h[5];
    logits[1] += -1.26227462e+00f * h[8];
    logits[1] += -1.29746568e+00f * h[9];
    logits[1] += -2.46435261e+00f * h[10];
    logits[1] += -1.94771397e+00f * h[13];
    logits[1] += -5.66006303e-01f * h[16];
    logits[1] += 1.22595167e+00f * h[28];
    logits[2] += 7.42678225e-01f * h[5];
    logits[2] += 7.67469406e-01f * h[6];
    logits[2] += 9.17623341e-01f * h[7];
    logits[2] += 6.22287452e-01f * h[9];
    logits[2] += 8.21205378e-01f * h[10];
    logits[2] += 7.62686312e-01f * h[13];
    logits[2] += -6.95737183e-01f * h[14];
    logits[2] += 7.10425496e-01f * h[16];
    logits[2] += 1.90873668e-01f * h[17];
    logits[2] += -7.78675973e-01f * h[28];
    logits[2] += -2.50046134e-01f * h[29];
    logits[2] += -5.26200712e-01f * h[30];
}

/* Run full inference on input[SEQ_LEN][INPUT_DIM], return predicted class */
int sparse_rnn_predict(const float *input) {
    float h[HIDDEN_DIM];
    float h_new[HIDDEN_DIM];
    memset(h, 0, sizeof(h));

    for (int t = 0; t < SEQ_LEN; t++) {
        rnn_step(input + t * INPUT_DIM, h, h_new);
        memcpy(h, h_new, sizeof(h));
    }

    float logits[OUTPUT_DIM];
    output_layer(h, logits);

    /* argmax */
    int best = 0;
    for (int i = 1; i < OUTPUT_DIM; i++) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

/* Batch inference: process n_samples, write predictions to out[] */
void sparse_rnn_predict_batch(const float *input, int *out, int n_samples) {
    for (int s = 0; s < n_samples; s++) {
        out[s] = sparse_rnn_predict(input + s * SEQ_LEN * INPUT_DIM);
    }
}

/* Get raw logits for one sample */
void sparse_rnn_logits(const float *input, float *logits_out) {
    float h[HIDDEN_DIM];
    float h_new[HIDDEN_DIM];
    memset(h, 0, sizeof(h));

    for (int t = 0; t < SEQ_LEN; t++) {
        rnn_step(input + t * INPUT_DIM, h, h_new);
        memcpy(h, h_new, sizeof(h));
    }

    output_layer(h, logits_out);
}

/* Standalone: read binary input from file, predict */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin> [output.bin]\n", argv[0]);
        fprintf(stderr, "  input.bin: N samples of %d floats each\n", SEQ_LEN * INPUT_DIM);
        return 1;
    }

    FILE *fin = fopen(argv[1], "rb");
    if (!fin) { perror("fopen input"); return 1; }

    /* Get file size to determine number of samples */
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
        fprintf(stderr, "Predictions written to %s\n", argv[2]);
    } else {
        for (int i = 0; i < n_samples && i < 20; i++) {
            printf("Sample %d: class %d\n", i, preds[i]);
        }
    }

    free(data);
    free(preds);
    return 0;
}
