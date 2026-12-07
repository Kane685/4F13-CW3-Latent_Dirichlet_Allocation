"""
LDA with collapsed Gibbs sampling on the KOS data.

Usage:
  python lda.py --K 20        run one value of K (50 sweeps) and save results/lda_K20.npz
  python lda.py --plot        make the figures from all saved results
"""
import argparse
import glob
import os
import scipy.io as sio
import numpy as np
from scipy.sparse import coo_matrix as sparse
from scipy.special import gammaln
from sampleDiscrete import sampleDiscrete
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def topic_stats(skd, swk, sk, alpha, gamma):
    """
    For the current Gibbs state, returns
      theta   [K]  corpus-level topic proportions, (n_k + alpha) / sum_j (n_j + alpha),
                   n_k = number of words assigned to topic k
      entropy [K]  word entropy of each topic in bits, H_k = -sum_w beta_wk log2 beta_wk,
                   beta_wk = (n_wk + gamma) / (n_k + W gamma)
      logjoint     collapsed log p(w, z) with theta_d and beta_k integrated out:
         log p(z)   = sum_d [log G(K a) - log G(N_d + K a) + sum_k (log G(n_kd + a) - log G(a))]
         log p(w|z) = sum_k [log G(W g) - log G(n_k + W g) + sum_w (log G(n_wk + g) - log G(g))]
    """
    W, K = swk.shape
    theta = (sk + alpha) / np.sum(sk + alpha)
    beta = (swk + gamma) / (sk + W * gamma)
    entropy = -np.sum(beta * np.log2(beta), axis=0)
    Nd = skd.sum(axis=0)
    lp_z = np.sum(gammaln(K * alpha) - gammaln(Nd + K * alpha)) + np.sum(gammaln(skd + alpha) - gammaln(alpha))
    lp_w = np.sum(gammaln(W * gamma) - gammaln(sk + W * gamma)) + np.sum(gammaln(swk + gamma) - gammaln(gamma))
    return theta, entropy, lp_z + lp_w


def test_perplexity(B, swk, sk, alpha, gamma, rng, num_test_iters=10):
    """
    Per-word perplexity of the test set B with the training word-topic counts fixed,
    as in the original script: for each test document, its topic proportions theta_d
    are inferred by Gibbs sampling the topics of its words, then its words are scored
    with p(w) = sum_k theta_dk beta_kw.
    rng is a separate random generator, so evaluating does not change the training chain.
    """
    W, K = swk.shape
    phi = (gamma + swk) / (W * gamma + sk)  # beta_kw, fixed during testing
    lp, n_words = 0.0, 0
    for d in np.unique(B[:, 0]):
        rows = B[B[:, 0] == d]
        tokens = np.repeat(rows[:, 1] - 1, rows[:, 2])  # one entry per word occurrence
        z = rng.randint(K, size=len(tokens))  # random initial topics
        Skd = np.bincount(z, minlength=K).astype(float)
        for it in range(num_test_iters):
            for i in rng.permutation(len(tokens)):
                Skd[z[i]] -= 1
                b = (alpha + Skd) * phi[tokens[i]]
                z[i] = sampleDiscrete(b, rng.rand())
                Skd[z[i]] += 1
        theta_d = (alpha + Skd) / np.sum(alpha + Skd)
        lp += np.sum(np.log(phi[tokens] @ theta_d))
        n_words += len(tokens)
    return np.exp(-lp / n_words)


def LDA(A, B, K, alpha, gamma, num_gibbs_iters=50, eval_every=5):
    """
    Latent Dirichlet Allocation, collapsed Gibbs sampling.

    :param A: Training data [rows, 3] = (doc_id, word_id, count)
    :param B: Test data [rows, 3]
    :param K: number of topics
    :param alpha: parameter of the Dirichlet over topic proportions
    :param gamma: parameter of the Dirichlet over words
    :param num_gibbs_iters: number of Gibbs sweeps
    :param eval_every: compute the test perplexity every this many sweeps
    :return: dict with the word-topic counts and the history of topic proportions,
             word entropies, log joint and test perplexities
    """
    W = np.max([np.max(A[:, 1]), np.max(B[:, 1])])  # vocabulary size
    D = np.max(A[:, 0])  # number of documents in A
    rng_test = np.random.RandomState(12345)  # separate generator for test evaluation

    # A's columns are doc_id, word_id, count
    swd = sparse((A[:, 2], (A[:, 1]-1, A[:, 0]-1))).tocsr()

    # Initialization: assign every word occurrence to a random topic
    skd = np.zeros((K, D))  # words in document d assigned to each topic
    swk = np.zeros((W, K))  # count of each word assigned to each topic
    s = []  # per-document word-topic counts (sparse)
    for d in range(D):
        z = np.zeros((W, K))
        words_in_doc_d = A[np.where(A[:, 0] == d+1), 1][0]-1
        for w in words_in_doc_d:
            c = swd[w, d]  # occurrences of word w in document d
            for i in range(c):
                k = np.floor(K*np.random.rand())
                z[w, int(k)] += 1
        skd[:, d] = np.sum(z, axis=0)
        swk += z
        s.append(sparse(z))

    sk = np.sum(skd, axis=1)  # number of words assigned to each topic

    # Sweep 0 = random initialisation
    theta_hist = np.zeros((num_gibbs_iters + 1, K))
    entropy_hist = np.zeros((num_gibbs_iters + 1, K))
    logjoint_hist = np.zeros(num_gibbs_iters + 1)
    theta_hist[0], entropy_hist[0], logjoint_hist[0] = topic_stats(skd, swk, sk, alpha, gamma)
    perp_sweeps, perp = [], []

    def evaluate(sweep):
        perp_sweeps.append(sweep)
        perp.append(test_perplexity(B, swk, sk, alpha, gamma, rng_test))
        print(f'  K={K} sweep {sweep:3d}: test perplexity = {perp[-1]:.1f}', flush=True)

    evaluate(0)
    for iter in range(num_gibbs_iters):
        for d in range(D):
            z = s[d].todense()  # word-topic counts for document d
            words_in_doc_d = A[np.where(A[:, 0] == d + 1), 1][0] - 1
            for w in words_in_doc_d:
                a = z[w, :].copy()  # how often word w in doc d is assigned to each topic
                indices = np.where(a > 0)[1]
                np.random.shuffle(indices)
                for k in indices:
                    k = int(k)
                    for i in range(int(a[0, k])):
                        # remove this occurrence from the counts
                        z[w, k] -= 1
                        swk[w, k] -= 1
                        sk[k] -= 1
                        skd[k, d] -= 1
                        b = (alpha + skd[:, d]) * (gamma + swk[w, :]) \
                            / (W * gamma + sk)
                        kk = sampleDiscrete(b, np.random.rand())  # new topic
                        # add it back with the new topic
                        z[w, kk] += 1
                        swk[w, kk] += 1
                        sk[kk] += 1
                        skd[kk, d] += 1
            s[d] = sparse(z)

        theta_hist[iter + 1], entropy_hist[iter + 1], logjoint_hist[iter + 1] = \
            topic_stats(skd, swk, sk, alpha, gamma)
        if (iter + 1) % eval_every == 0:
            evaluate(iter + 1)

    return dict(swk=swk, theta=theta_hist, entropy=entropy_hist, logjoint=logjoint_hist,
                perp_sweeps=np.array(perp_sweeps), perp=np.array(perp))


def load_data():
    data = sio.loadmat('kos_doc_data.mat')
    return np.array(data['A']), data['B'], data['V']


def run(K, alpha=.1, gamma=.1, num_sweeps=50, seed=0):
    np.random.seed(seed)
    A, B, V = load_data()
    res = LDA(A, B, K, alpha, gamma, num_sweeps)
    os.makedirs('results', exist_ok=True)
    np.savez(f'results/lda_K{K}.npz', K=K, alpha=alpha, gamma=gamma, **res)
    print(f'K={K}: test perplexity after {num_sweeps} sweeps = {res["perp"][-1]:.2f}')
    print('Log joint at sweeps 1, 10, 20, 30, 40, 50 =',
          np.round(res['logjoint'][[1, 10, 20, 30, 40, 50]], 0))


def plot():
    A, B, V = load_data()
    runs = {int(np.load(f)['K']): np.load(f) for f in glob.glob('results/lda_K*.npz')}
    Ks = sorted(runs)

    # ---- K = 20: topic summary ----
    r = runs[20]
    theta_hist, entropy_hist, swk = r['theta'], r['entropy'], r['swk']
    K, gamma = 20, float(r['gamma'])
    W = swk.shape[0]
    num_sweeps = theta_hist.shape[0] - 1
    print(f'K=20: mean topic entropy at sweeps 0 and {num_sweeps} = '
          f'{entropy_hist[0].mean():.2f}, {entropy_hist[-1].mean():.2f} bits')

    counts = np.bincount(A[:, 1] - 1, weights=A[:, 2], minlength=W)
    p_uni = (counts + gamma) / (counts.sum() + W * gamma)
    H_uniform = np.log2(W)
    H_unigram = -np.sum(p_uni * np.log2(p_uni))

    order = np.argsort(-theta_hist[-1])
    print('K=20 topics (final proportion, entropy in bits, top 10 words):')
    for k in order:
        words = ' '.join(str(V[i][0][0]) for i in np.argsort(-swk[:, k])[:10])
        print(f'  {theta_hist[-1, k]:.3f}  {entropy_hist[-1, k]:5.2f}  {words}')

    # Figure: topic proportions, word entropy (K = 20) and test perplexity (all K)
    # against sweep. The same colour denotes the same topic in the first two panels.
    print('\nTest perplexity after the last sweep:')
    for K_ in Ks:
        print(f'  K={K_:3d}: {runs[K_]["perp"][-1]:.1f}')
    plt.rcParams['font.size'] = 9.5
    sweeps = np.arange(num_sweeps + 1)
    colors = plt.cm.tab20(np.linspace(0, 1, K))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.5, 2.3))
    for rank, k in enumerate(order):
        ax1.plot(sweeps, theta_hist[:, k], color=colors[rank], lw=1)
        ax2.plot(sweeps, entropy_hist[:, k], color=colors[rank], lw=1)
    ax1.set_ylabel(r'Topic proportion $\hat\theta_k$')
    ax2.axhline(H_uniform, color='k', ls=':', lw=1)
    ax2.axhline(H_unigram, color='k', ls='--', lw=1)
    ax2.text(1, H_uniform - 0.08, 'uniform', va='top', fontsize=8)
    ax2.text(1, H_unigram + 0.08, 'unigram', va='bottom', fontsize=8)
    ax2.set_ylabel('Word entropy $H_k$ (bits)')
    pcolors = plt.cm.viridis(np.linspace(0, 0.9, len(Ks)))
    for c, K_ in zip(pcolors, Ks):
        ax3.plot(runs[K_]['perp_sweeps'][1:], runs[K_]['perp'][1:], 'o-', ms=2, lw=1, color=c)
        ax3.text(num_sweeps + 1.5, runs[K_]['perp'][-1], f'K={K_}', va='center',
                 fontsize=8, color=c)
    ax3.set_ylabel('Test perplexity of B')
    for ax in (ax1, ax2, ax3):
        ax.set_xlabel('Gibbs sweep')
        ax.set_xlim(0, num_sweeps)
        ax.grid(alpha=0.3)
    fig.tight_layout(w_pad=0.6)
    fig.savefig('images/q_e_lda.png', dpi=200, bbox_inches='tight')
    print('Saved images/q_e_lda.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--K', type=int, help='number of topics to run')
    parser.add_argument('--plot', action='store_true', help='make figures from saved results')
    args = parser.parse_args()
    if args.plot:
        plot()
    else:
        run(args.K if args.K is not None else 20)
