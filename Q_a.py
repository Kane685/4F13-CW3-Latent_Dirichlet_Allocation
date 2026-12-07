import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')  # save to file, no display needed
import matplotlib.pyplot as plt

data = sio.loadmat('kos_doc_data.mat')
A = data['A']          # [doc_id, word_id, count], 1-indexed
B = data['B']
V = data['V']          # vocabulary, V[w-1][0][0] is the word string

W = int(max(A[:, 1].max(), B[:, 1].max()))   # vocabulary size

# ---- ML estimate: beta_w = n_w / sum_v n_v ----
counts = np.bincount(A[:, 1] - 1, weights=A[:, 2], minlength=W)
N_train = counts.sum()
beta_ml = counts / N_train

print(f'Vocabulary size W         = {W}')
print(f'Training tokens           = {int(N_train)}')
print(f'Sum of beta_ml            = {beta_ml.sum():.6f}')

# ---- top-20 bar chart ----
top = np.argsort(-beta_ml)[:20]
words = [V[i][0][0] for i in top]

plt.rcParams['font.size'] = 9.5
fig, ax = plt.subplots(figsize=(6.5, 2.1))   # drawn at its final size in the report
ax.bar(range(20), beta_ml[top], color='steelblue')
ax.set_xticks(range(20))
ax.set_xticklabels(words, rotation=45, ha='right')
ax.set_xlim(-0.6, 19.6)
ax.set_ylabel('Probability')
ax.grid(axis='y', alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig('images/Q_a_top20.png', dpi=200, bbox_inches='tight')
print('\nTop 20 words:')
for w, p in zip(words, beta_ml[top]):
    print(f'  {w:15s} {p:.5f}')

# ---- highest / lowest possible test-set log probability ----
p_max = beta_ml.max()
w_max = V[np.argmax(beta_ml)][0][0]
unseen = np.where(counts == 0)[0]
p_min_seen = beta_ml[counts > 0].min()

print(f'\nMost probable word        : "{w_max}", beta = {p_max:.5f}, '
      f'log beta = {np.log(p_max):.4f}')
print(f'Least probable seen word  : beta = {p_min_seen:.3e}, '
      f'log beta = {np.log(p_min_seen):.4f}')
print(f'Words never seen in A     : {len(unseen)}  -> beta = 0, log beta = -inf')
if len(unseen):
    print('  e.g.', [str(V[i][0][0]) for i in unseen[:10]])

# Test-set log prob for a test set of N tokens:
#   max  = N * log(max beta)          (every token is the most probable word)
#   min  = -inf if any unseen word is allowed, else N * log(min beta)
N_test = int(B[:, 2].sum())
print(f'\nFor a test set of N tokens:')
print(f'  highest log prob = N * {np.log(p_max):.4f}')
print(f'  lowest  log prob = ' +
      ('-inf (any test set containing a word unseen in A)' if len(unseen)
       else f'N * {np.log(p_min_seen):.4f}'))
print(f'With N = {N_test} (size of B): highest = {N_test * np.log(p_max):.1f}')

# Actual log prob of the given test set B under the ML model, for reference
with np.errstate(divide='ignore'):
    lp_B = np.sum(B[:, 2] * np.log(beta_ml[B[:, 1] - 1]))
n_unseen_B = np.sum(B[counts[B[:, 1] - 1] == 0, 2])
print(f'Actual log prob of B      = {lp_B}  '
      f'({int(n_unseen_B)} tokens in B are unseen in A)')
