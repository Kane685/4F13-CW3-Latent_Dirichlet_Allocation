from sampleDiscrete import sampleDiscrete
import scipy.io as sio
import numpy as np
from scipy.special import gammaln
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def log_joint(swk, sk_docs, alpha, gamma):
    """
    Collapsed log joint log p(w, z) with theta and beta integrated out:
      log p(z)   = log G(K a) - log G(D + K a) + sum_k [log G(D_k + a) - log G(a)]
      log p(w|z) = sum_k [log G(W g) - log G(n_k + W g) + sum_w (log G(n_wk + g) - log G(g))]
    """
    W, K = swk.shape
    Dk = sk_docs.ravel()
    D = Dk.sum()
    lp_z = gammaln(K * alpha) - gammaln(D + K * alpha) + np.sum(gammaln(Dk + alpha) - gammaln(alpha))
    nk = swk.sum(axis=0)
    lp_w = np.sum(gammaln(W * gamma) - gammaln(nk + W * gamma)) + np.sum(gammaln(swk + gamma) - gammaln(gamma))
    return lp_z + lp_w


def BMM(A, B, K, alpha, gamma, num_iters_gibbs=50):
    """
    Bayesian mixture of multinomials, collapsed Gibbs sampling.

    :param A: Training data [rows, 3] = (doc_id, word_id, count)
    :param B: Test data [rows, 3]
    :param K: number of mixture components
    :param alpha: parameter of the Dirichlet over mixture components
    :param gamma: parameter of the Dirichlet over words
    :param num_iters_gibbs: number of Gibbs sweeps
    :return: test perplexity,
             mixing proportions after each sweep [num_iters_gibbs+1, K],
             log joint after each sweep [num_iters_gibbs+1]
    """
    W = np.max([np.max(A[:, 1]), np.max(B[:, 1])])  # vocabulary size
    D = np.max(A[:, 0])  # number of documents in A

    # Initialization: assign each document a mixture component at random
    sd = np.floor(K * np.random.rand(D)).astype(int)   # mixture component assignment
    swk = np.zeros((W, K))  # count of each word in each component
    sk_docs = np.zeros((K, 1), dtype=int)  # number of documents in each component
    for d in range(D):
        training_documents = np.where(A[:, 0] == d+1)  # rows of document d
        w = np.array(A[training_documents, 1])  # word ids in document d
        c = np.array(A[training_documents, 2])  # their counts
        k = sd[d]
        swk[w-1, k] += c
        sk_docs[k] += 1

    sk_words = np.sum(swk, axis=0)  # number of words in each component

    # Sweep 0 = random initialisation.
    # Mixing proportions: posterior mean of theta given z, (D_k + alpha) / (D + K alpha).
    theta_hist = np.zeros((num_iters_gibbs + 1, K))
    logjoint_hist = np.zeros(num_iters_gibbs + 1)
    theta_hist[0] = (sk_docs.ravel() + alpha) / (D + K * alpha)
    logjoint_hist[0] = log_joint(swk, sk_docs, alpha, gamma)

    for iter in range(num_iters_gibbs):
        for d in range(D):
            training_documents = np.where(A[:, 0] == d+1)  # rows of document d
            w = A[training_documents, 1]  # word ids in document d
            c = A[training_documents, 2]  # their counts
            old_class = sd[d]
            # remove document d from the counts
            swk[w-1, old_class] -= c
            sk_docs[old_class] -= 1
            sk_words[old_class] -= np.sum(c)
            # log probability of document d under each component
            lb = np.zeros(K)
            for k in range(K):
                ll = np.dot(np.log(swk[w-1, k] + gamma) - np.log(sk_words[k] + gamma * W), c.T).item()
                lb[k] = np.log(sk_docs[k, 0] + alpha) + ll
            b = np.exp(lb - np.max(lb))  # unnormalised probabilities
            kk = sampleDiscrete(b, np.random.rand())  # sample new component
            # add document d back with its new component
            swk[w-1, kk] += c
            sk_docs[kk] += 1
            sk_words[kk] += np.sum(c)
            sd[d] = kk

        theta_hist[iter + 1] = (sk_docs.ravel() + alpha) / (D + K * alpha)
        logjoint_hist[iter + 1] = log_joint(swk, sk_docs, alpha, gamma)

    # test documents: log p(doc) = log sum_k theta_k prod_w beta_kw^c_w
    lp = 0
    nd = 0
    for doc in np.unique(B[:, 0]):
        test_docs = np.where(B[:, 0] == doc)
        w = B[test_docs, 1]
        c = B[test_docs, 2]
        z = np.log(sk_docs.ravel() + alpha) - np.log(np.sum(sk_docs + alpha))
        for k in range(K):
            b = (swk[:, k] + gamma) / (sk_words[k] + gamma * W)
            z[k] += np.dot(c, np.log(b[w-1]).T).item()
        lp += np.log(np.sum(np.exp(z - np.max(z)))) + np.max(z)  # log-sum-exp
        nd += np.sum(c)

    perplexity = np.exp(-lp/nd)

    return perplexity, theta_hist, logjoint_hist


if __name__ == '__main__':
    data = sio.loadmat('kos_doc_data.mat')
    A = np.array(data['A'])
    B = data['B']
    K = 20  # number of clusters
    alpha = 10  # parameter of the Dirichlet over mixture components
    gamma = .1  # parameter of the Dirichlet over words

    # Run several independent chains (different random seeds)
    num_sweeps = 200
    seeds = [1, 2, 3]
    results = {}
    for seed in seeds:
        np.random.seed(seed)
        perplexity, theta_hist, logjoint_hist = BMM(A, B, K, alpha, gamma, num_sweeps)
        results[seed] = theta_hist
        print(f'Seed {seed}:')
        print(f'  test perplexity = {perplexity:.2f}')
        print(f'  final log joint = {logjoint_hist[-1]:.1f}')
        print(f'  final mixing proportions (sorted) = '
              f'{np.round(np.sort(theta_hist[-1])[::-1], 3)}')

    # Mixing proportions vs sweep, one panel per seed.
    # Component labels are arbitrary, so colour by final size: the 5 largest
    # components get distinct colours (same colour = same rank in every panel),
    # the remaining 15 are grey.
    plt.rcParams['font.size'] = 9.5
    sweeps = np.arange(num_sweeps + 1)
    fig, axes = plt.subplots(1, len(seeds), figsize=(6.5, 2.3), sharey=True)
    for ax, seed in zip(axes, seeds):
        theta_hist = results[seed]
        order = np.argsort(-theta_hist[-1])
        for k in order[5:]:
            ax.plot(sweeps, theta_hist[:, k], color='0.75', lw=0.7)
        for rank, k in enumerate(order[:5]):
            ax.plot(sweeps, theta_hist[:, k], color=f'C{rank}', lw=1.2,
                    label=f'Rank {rank + 1}')
        ax.set_title(f'Seed {seed}', fontsize=9.5)
        ax.set_xlabel('Gibbs sweep')
        ax.set_xlim(0, num_sweeps)
        ax.set_xticks([0, 100, 200])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(r'$\hat\theta_k$')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig('images/q_d_mixing.png', dpi=200, bbox_inches='tight')
    print('Saved images/q_d_mixing.png')
