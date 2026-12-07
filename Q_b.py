import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data = sio.loadmat('kos_doc_data.mat')
A = data['A']          # [doc_id, word_id, count], 1-indexed
B = data['B']
V = data['V']
vocab = np.array([str(v[0][0]) for v in V])

W = int(max(A[:, 1].max(), B[:, 1].max()))
counts = np.bincount(A[:, 1] - 1, weights=A[:, 2], minlength=W)
N = counts.sum()


def ml_pred(counts):
    return counts / counts.sum()


def bayes_pred(counts, gamma):
    return (counts + gamma) / (counts.sum() + len(counts) * gamma)


def test_log_prob(pred, B):
    with np.errstate(divide='ignore'):
        return np.sum(B[:, 2] * np.log(pred[B[:, 1] - 1]))


gamma = 1.0
p_ml = ml_pred(counts)
p_bayes = bayes_pred(counts, gamma)
lam = N / (N + W * gamma)

print(f'W = {W}, N = {int(N)}, gamma = {gamma}')
print(f'Shrinkage weight lambda = N/(N+W*gamma) = {lam:.4f}')
print(f'  -> p_bayes = {lam:.4f} * p_ml + {1 - lam:.4f} * (1/W)')
assert np.allclose(p_bayes, lam * p_ml + (1 - lam) / W)

# ---- compare common / rare / unseen words ----
def show(title, idx):
    print(f'\n{title}')
    print(f'  {"word":15s} {"n_w":>6s} {"ML":>11s} {"Bayes":>11s} {"Bayes/ML":>9s}')
    for i in idx:
        ratio = p_bayes[i] / p_ml[i] if p_ml[i] > 0 else np.inf
        print(f'  {vocab[i]:15s} {int(counts[i]):6d} {p_ml[i]:11.3e} '
              f'{p_bayes[i]:11.3e} {ratio:9.3f}')

order = np.argsort(-counts)
show('Common words (top 10):', order[:10])
show('Rare words (seen once, first 5):', np.where(counts == 1)[0][:5])
show('Unseen words (n_w = 0, first 5):', np.where(counts == 0)[0][:5])

# ---- test set B: ML vs Bayes ----
N_test = B[:, 2].sum()
lp_ml = test_log_prob(p_ml, B)
print(f'\nTest set B ({int(N_test)} tokens):')
print(f'  ML    log prob = {lp_ml}, perplexity = {np.exp(-lp_ml / N_test)}')

for a in [0.01, 0.1, 1, 10, 100]:
    lp = test_log_prob(bayes_pred(counts, a), B)
    print(f'  Bayes gamma={a:<6g} log prob = {lp:.1f}, '
          f'perplexity = {np.exp(-lp / N_test):.2f}')
print(f'  (Uniform over W words would give perplexity = {W})')

# ---- figure: ML vs Bayes for common words (left) and rare words (right) ----
fig, axes = plt.subplots(1, 2, figsize=(13, 6))


def compare_barh(ax, idx, labels, title, legend_loc='lower right'):
    y = np.arange(len(idx))
    ax.barh(y - 0.2, p_ml[idx], height=0.4, label='Maximum likelihood')
    ax.barh(y + 0.2, p_bayes[idx], height=0.4, label=rf'Bayes ($\gamma$={gamma:g})')
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel('Predictive probability')
    ax.set_title(title)
    ax.legend(loc=legend_loc)


# (1) common words: the 20 most frequent, nearly identical under ML and Bayes
top = order[:20]
compare_barh(axes[0], top, vocab[top], 'Common words: almost unchanged')

# (2) rare words: 5 words each with training count 0, 1, 2, 3
rare = np.concatenate([np.where(counts == n)[0][:5] for n in range(4)])
rare_labels = [f'{vocab[i]} ({int(counts[i])})' for i in rare]
compare_barh(axes[1], rare, rare_labels,
             r'Rare words (training count $n_w$ in brackets)',
             legend_loc='upper right')   # top rows (unseen words) have short bars
axes[1].ticklabel_format(axis='x', style='sci', scilimits=(0, 0))

fig.tight_layout()
fig.savefig('images/q_b_compare.png', dpi=200, bbox_inches='tight')
print('\nSaved images/q_b_compare.png')
