# 4F13 Coursework 3: Latent Dirichlet Allocation

| File | Question |
|---|---|
| `Q_a.py` | (a) Maximum likelihood word distribution |
| `Q_b.py` | (b) Bayesian inference with a Dirichlet prior |
| `Q_c.py` | (c) Test log probability and per-word perplexity |
| `bmm.py` | (d) Gibbs sampling for a mixture of multinomials |
| `lda.py` | (e) LDA: topic proportions, perplexity, word entropy |

`kos_doc_data.mat` is the data and `sampleDiscrete.py` is a helper from the coursework.
Figures are saved to `images/`.

## Usage

Requires NumPy, SciPy and Matplotlib. Run from the repository root:

```bash
python Q_a.py
python Q_b.py
python Q_c.py
python bmm.py
for K in 5 10 20 30 50; do python lda.py --K $K; done   # saves results/lda_K{K}.npz
python lda.py --plot                                    # figure and topic table
```
