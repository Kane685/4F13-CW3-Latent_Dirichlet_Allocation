import numpy as np
import scipy.io as sio
from scipy.special import gammaln
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ALPHA = 1.0     # same prior strength as in q_b.py
DOC_ID = 2001

data = sio.loadmat('kos_doc_data.mat')
A = data['A']
B = data['B']
V = data['V']
vocab = np.array([str(v[0][0]) for v in V])

W = int(max(A[:, 1].max(), B[:, 1].max()))
counts = np.bincount(A[:, 1] - 1, weights=A[:, 2], minlength=W)
N = counts.sum()
p = (counts + ALPHA) / (N + W * ALPHA)
logp = np.log(p)


def doc_stats(rows):
    """rows: the [doc, word, count] rows of one document."""
    w = rows[:, 1] - 1
    c = rows[:, 2].astype(float)
    n_d = c.sum()
    lp_cat = np.sum(c * logp[w])
    log_coef = gammaln(n_d + 1) - np.sum(gammaln(c + 1))
    return lp_cat, lp_cat + log_coef, n_d


# ---- document 2001 ----
rows = B[B[:, 0] == DOC_ID]
lp_cat, lp_mult, n_d = doc_stats(rows)
print(f'alpha = {ALPHA}')
print(f'Document {DOC_ID}: {len(rows)} unique words, {int(n_d)} tokens')
print(f'  log p (categorical) = {lp_cat:.2f}')
print(f'  log p (multinomial) = {lp_mult:.2f}   '
      f'(= categorical + log multinomial coefficient {lp_mult - lp_cat:.2f})')
print(f'  per-word perplexity = exp({-lp_cat:.2f} / {int(n_d)}) = '
      f'{np.exp(-lp_cat / n_d):.2f}')

# ---- all documents in B ----
doc_ids = np.unique(B[:, 0])
stats = np.array([doc_stats(B[B[:, 0] == d]) for d in doc_ids])
lp_docs, _, n_docs = stats.T
perp_docs = np.exp(-lp_docs / n_docs)

total_perp = np.exp(-lp_docs.sum() / n_docs.sum())
print(f'\nAll of B: {len(doc_ids)} documents, {int(n_docs.sum())} tokens')
print(f'  total log p (categorical) = {lp_docs.sum():.1f}')
print(f'  per-word perplexity       = {total_perp:.2f}')
print(f'  (geometric mean over tokens, not the mean of per-document perplexities: '
      f'mean = {perp_docs.mean():.2f})')

print(f'\nPer-document perplexity: min {perp_docs.min():.1f}, '
      f'median {np.median(perp_docs):.1f}, max {perp_docs.max():.1f}')


def describe(label, i):
    d = doc_ids[i]
    r = B[B[:, 0] == d]
    top = r[np.argsort(-r[:, 2])][:8]
    words = ', '.join(f'{vocab[w - 1]}({c})' for _, w, c in top)
    print(f'  {label}: doc {d}, {int(n_docs[i])} tokens, perplexity '
          f'{perp_docs[i]:.1f}\n      most frequent: {words}')


describe('lowest ', np.argmin(perp_docs))
describe('highest', np.argmax(perp_docs))

# Average log p_w of the words in each doc vs perplexity: docs made of common
# words score well, docs full of rare/specialised words score badly.
frac_rare = np.array([
    np.sum(r[:, 2] * (counts[r[:, 1] - 1] < 10)) / r[:, 2].sum()
    for r in (B[B[:, 0] == d] for d in doc_ids)])
corr = np.corrcoef(frac_rare, np.log(perp_docs))[0, 1]
print(f'\nCorrelation between fraction of rare tokens (n_w < 10 in A) '
      f'and log perplexity: {corr:.2f}')

# ---- figures ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ax = axes[0]
ax.hist(perp_docs, bins=40, color='steelblue')
ax.axvline(total_perp, color='k', ls='--', label=f'All of B: {total_perp:.0f}')
ax.axvline(np.exp(-lp_cat / n_d), color='C3', ls='--',
           label=f'Doc {DOC_ID}: {np.exp(-lp_cat / n_d):.0f}')
ax.set_xlabel('Per-word perplexity')
ax.set_ylabel('Number of test documents')
ax.set_title('Per-document perplexity in B')
ax.legend()

ax = axes[1]
ax.scatter(frac_rare, perp_docs, s=8, alpha=0.5)
ax.set_yscale('log')
ax.set_xlabel(r'Fraction of tokens that are rare in A ($n_w$ < 10)')
ax.set_ylabel('Per-word perplexity (log scale)')
ax.set_title(f'Rare words drive perplexity up (corr = {corr:.2f})')

fig.tight_layout()
fig.savefig('q_c_perplexity.png', dpi=150)
print('\nSaved q_c_perplexity.png')
