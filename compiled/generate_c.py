#!/usr/bin/env python3
"""
Generate a standalone C implementation of the sparse MicroRNN_MC model.

Reads the sparse model checkpoint and outputs a C file that hardcodes
all non-zero weights as explicit multiply-add operations.
"""
import sys
from pathlib import Path

import torch

# Setup imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "training"))

from config import Config
from train_fi2010 import MicroRNN_MC

# Model parameters
HIDDEN_DIM = 32
N_FEATURES = 40
N_CLASSES = 3
SEQ_LEN = 100
CHECKPOINT = PROJECT_ROOT / "sparsify" / "runs" / "fi2010_h32_alllayers" / "model_sparse_final.pt"
OUTPUT_C = PROJECT_ROOT / "compiled" / "sparse_rnn.c"


def load_sparse_model(ckpt_path):
    """Load model and return state dict."""
    config = Config(
        hidden_dim=HIDDEN_DIM,
        n_layers=1,
        bias=False,
        features=[f"lob_{i}" for i in range(N_FEATURES)],
        seq_len=SEQ_LEN,
    )
    model = MicroRNN_MC(config, n_classes=N_CLASSES)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def extract_nonzero(tensor, name):
    """Extract non-zero entries as (row, col, value) tuples."""
    entries = []
    indices = torch.nonzero(tensor, as_tuple=False)
    for idx in indices:
        r, c = idx[0].item(), idx[1].item()
        v = tensor[r, c].item()
        entries.append((r, c, v))
    print(f"  {name}: {len(entries)} non-zero out of {tensor.numel()}")
    return entries


def generate_c_code(model):
    """Generate the C source code as a string."""
    sd = model.state_dict()

    # Extract weight matrices
    # nn.RNN weight naming: weight_ih_l0 shape (hidden_dim, input_size)
    #                       weight_hh_l0 shape (hidden_dim, hidden_dim)
    W_ih = sd["rnn.weight_ih_l0"]  # (32, 40)
    W_hh = sd["rnn.weight_hh_l0"]  # (32, 32)
    W_out = sd["output.weight"]     # (3, 32)

    print(f"Weight shapes: W_ih={list(W_ih.shape)}, W_hh={list(W_hh.shape)}, W_out={list(W_out.shape)}")

    nz_ih = extract_nonzero(W_ih, "W_ih")
    nz_hh = extract_nonzero(W_hh, "W_hh")
    nz_out = extract_nonzero(W_out, "W_out")

    total_nz = len(nz_ih) + len(nz_hh) + len(nz_out)
    print(f"  Total non-zero weights: {total_nz}")

    lines = []
    lines.append("/* Auto-generated sparse RNN implementation */")
    lines.append("/* Model: MicroRNN_MC, hidden_dim=32, input=40, output=3, ReLU activation */")
    lines.append(f"/* Non-zero weights: W_ih={len(nz_ih)}, W_hh={len(nz_hh)}, W_out={len(nz_out)}, total={total_nz} */")
    lines.append("")
    lines.append("#include <stdio.h>")
    lines.append("#include <stdlib.h>")
    lines.append("#include <string.h>")
    lines.append("")
    lines.append(f"#define HIDDEN_DIM {HIDDEN_DIM}")
    lines.append(f"#define INPUT_DIM {N_FEATURES}")
    lines.append(f"#define OUTPUT_DIM {N_CLASSES}")
    lines.append(f"#define SEQ_LEN {SEQ_LEN}")
    lines.append("")

    # ---- RNN step function ----
    lines.append("/* Compute one RNN timestep: new_h = ReLU(W_ih @ x + W_hh @ h_prev) */")
    lines.append("static void rnn_step(const float *x, const float *h_prev, float *h_new) {")
    lines.append("    float acc[HIDDEN_DIM];")
    lines.append("    memset(acc, 0, sizeof(acc));")
    lines.append("")
    lines.append("    /* W_ih @ x — input-to-hidden (sparse) */")

    # Group by output neuron for readability
    for r, c, v in nz_ih:
        lines.append(f"    acc[{r}] += {v:.8e}f * x[{c}];")

    lines.append("")
    lines.append("    /* W_hh @ h_prev — hidden-to-hidden (sparse) */")
    for r, c, v in nz_hh:
        lines.append(f"    acc[{r}] += {v:.8e}f * h_prev[{c}];")

    lines.append("")
    lines.append("    /* ReLU activation */")
    lines.append("    for (int i = 0; i < HIDDEN_DIM; i++) {")
    lines.append("        h_new[i] = acc[i] > 0.0f ? acc[i] : 0.0f;")
    lines.append("    }")
    lines.append("}")
    lines.append("")

    # ---- Output function ----
    lines.append("/* Compute output logits: logits = W_out @ h */")
    lines.append("static void output_layer(const float *h, float *logits) {")
    lines.append("    memset(logits, 0, OUTPUT_DIM * sizeof(float));")
    for r, c, v in nz_out:
        lines.append(f"    logits[{r}] += {v:.8e}f * h[{c}];")
    lines.append("}")
    lines.append("")

    # ---- Full inference function ----
    lines.append("/* Run full inference on input[SEQ_LEN][INPUT_DIM], return predicted class */")
    lines.append("int sparse_rnn_predict(const float *input) {")
    lines.append("    float h[HIDDEN_DIM];")
    lines.append("    float h_new[HIDDEN_DIM];")
    lines.append("    memset(h, 0, sizeof(h));")
    lines.append("")
    lines.append("    for (int t = 0; t < SEQ_LEN; t++) {")
    lines.append("        rnn_step(input + t * INPUT_DIM, h, h_new);")
    lines.append("        memcpy(h, h_new, sizeof(h));")
    lines.append("    }")
    lines.append("")
    lines.append("    float logits[OUTPUT_DIM];")
    lines.append("    output_layer(h, logits);")
    lines.append("")
    lines.append("    /* argmax */")
    lines.append("    int best = 0;")
    lines.append("    for (int i = 1; i < OUTPUT_DIM; i++) {")
    lines.append("        if (logits[i] > logits[best]) best = i;")
    lines.append("    }")
    lines.append("    return best;")
    lines.append("}")
    lines.append("")

    # ---- Batch inference for ctypes ----
    lines.append("/* Batch inference: process n_samples, write predictions to out[] */")
    lines.append("void sparse_rnn_predict_batch(const float *input, int *out, int n_samples) {")
    lines.append("    for (int s = 0; s < n_samples; s++) {")
    lines.append("        out[s] = sparse_rnn_predict(input + s * SEQ_LEN * INPUT_DIM);")
    lines.append("    }")
    lines.append("}")
    lines.append("")

    # ---- Also output logits (for verification) ----
    lines.append("/* Get raw logits for one sample */")
    lines.append("void sparse_rnn_logits(const float *input, float *logits_out) {")
    lines.append("    float h[HIDDEN_DIM];")
    lines.append("    float h_new[HIDDEN_DIM];")
    lines.append("    memset(h, 0, sizeof(h));")
    lines.append("")
    lines.append("    for (int t = 0; t < SEQ_LEN; t++) {")
    lines.append("        rnn_step(input + t * INPUT_DIM, h, h_new);")
    lines.append("        memcpy(h, h_new, sizeof(h));")
    lines.append("    }")
    lines.append("")
    lines.append("    output_layer(h, logits_out);")
    lines.append("}")
    lines.append("")

    # ---- Main function for standalone testing ----
    lines.append("/* Standalone: read binary input from file, predict */")
    lines.append("int main(int argc, char **argv) {")
    lines.append('    if (argc < 2) {')
    lines.append('        fprintf(stderr, "Usage: %s <input.bin> [output.bin]\\n", argv[0]);')
    lines.append('        fprintf(stderr, "  input.bin: N samples of %d floats each\\n", SEQ_LEN * INPUT_DIM);')
    lines.append('        return 1;')
    lines.append('    }')
    lines.append("")
    lines.append('    FILE *fin = fopen(argv[1], "rb");')
    lines.append('    if (!fin) { perror("fopen input"); return 1; }')
    lines.append("")
    lines.append("    /* Get file size to determine number of samples */")
    lines.append("    fseek(fin, 0, SEEK_END);")
    lines.append("    long fsize = ftell(fin);")
    lines.append("    fseek(fin, 0, SEEK_SET);")
    lines.append("    int sample_bytes = SEQ_LEN * INPUT_DIM * (int)sizeof(float);")
    lines.append("    int n_samples = (int)(fsize / sample_bytes);")
    lines.append('    fprintf(stderr, "Processing %d samples...\\n", n_samples);')
    lines.append("")
    lines.append("    float *data = (float *)malloc(fsize);")
    lines.append("    fread(data, 1, fsize, fin);")
    lines.append("    fclose(fin);")
    lines.append("")
    lines.append("    int *preds = (int *)malloc(n_samples * sizeof(int));")
    lines.append("    sparse_rnn_predict_batch(data, preds, n_samples);")
    lines.append("")
    lines.append('    if (argc >= 3) {')
    lines.append('        FILE *fout = fopen(argv[2], "wb");')
    lines.append("        fwrite(preds, sizeof(int), n_samples, fout);")
    lines.append("        fclose(fout);")
    lines.append('        fprintf(stderr, "Predictions written to %s\\n", argv[2]);')
    lines.append("    } else {")
    lines.append("        for (int i = 0; i < n_samples && i < 20; i++) {")
    lines.append('            printf("Sample %d: class %d\\n", i, preds[i]);')
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    free(data);")
    lines.append("    free(preds);")
    lines.append("    return 0;")
    lines.append("}")
    lines.append("")

    return "\n".join(lines)


def main():
    print(f"Loading checkpoint: {CHECKPOINT}")
    model = load_sparse_model(CHECKPOINT)

    print("Generating C code...")
    c_code = generate_c_code(model)

    OUTPUT_C.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_C, "w") as f:
        f.write(c_code)

    print(f"Written {len(c_code)} bytes to {OUTPUT_C}")
    print(f"Lines: {c_code.count(chr(10))}")


if __name__ == "__main__":
    main()
