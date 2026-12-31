"""Small, dependency-free statistics for recommender comparisons.

Two sampling units are kept apart:
  * seed  - training randomness on a fixed split: mean, sample SD and a t-based 95% CI
            over seeds (n=3 gives a wide interval; it is not evidence of superiority).
  * user  - evaluation-set sampling: per-user metrics, paired over the same users.
            Paired bootstrap CI of the mean difference and a paired sign-flip
            permutation test. Per-user values are averaged over seeds first, so
            seeds are not treated as independent users.
"""
from collections import defaultdict
import math
import random
import statistics

from foodyrec.evaluation.metrics import user_metrics

# Two-sided 95% Student t quantiles, df 1..30; df > 30 uses the normal 1.96 approximation.
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t_quantile(df):
    return T975[df - 1] if 1 <= df <= 30 else 1.96


def seed_summary(values):
    values = list(values)
    n = len(values)
    mean = statistics.mean(values)
    if n < 2:
        return {'n': n, 'mean': mean, 'sample_std': None, 'ci95': None}
    sd = statistics.stdev(values)
    half = t_quantile(n - 1) * sd / math.sqrt(n)
    return {'n': n, 'mean': mean, 'sample_std': sd, 'ci95': [mean - half, mean + half]}


def per_user_metrics(topk_rows, targets, k, saved_k=20):
    """Exact per-user Recall@k/nDCG@k from saved top-k lists.

    Lists are saved as ranking[:saved_k]; a shorter list is the complete candidate ranking
    (small catalog), so it is exact for any k. A list of length saved_k may be truncated,
    so k > saved_k is refused.
    """
    result = {}
    for row in topk_rows:
        items = row['items']
        if len(items) < k and len(items) >= saved_k:
            raise ValueError(f'Saved ranking was truncated at {len(items)} items, cannot compute @{k}')
        user = row['user_id']
        if not targets.get(user):
            raise ValueError(f'User {user} has no targets')
        result[user] = user_metrics(items[:k], targets[user], k)
    return result


def seed_averaged(per_seed):
    """per_seed: list of {user: {metric: value}} -> {user: {metric: mean over seeds}}."""
    users = set(per_seed[0])
    if any(set(p) != users for p in per_seed):
        raise ValueError('Seeds evaluated different users; not paired')
    out = {}
    for user in users:
        out[user] = {m: statistics.mean(p[user][m] for p in per_seed) for m in per_seed[0][user]}
    return out


def paired_bootstrap(a, b, n_resamples=10000, seed=0):
    if len(a) != len(b) or not a:
        raise ValueError('Paired samples must have equal nonzero length')
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return {'mean_difference': sum(diffs) / n, 'ci95': [means[int(.025 * n_resamples)], means[int(.975 * n_resamples) - 1]],
            'resamples': n_resamples}


def paired_permutation(a, b, n_resamples=10000, seed=0):
    """Two-sided sign-flip test of mean paired difference (exact for small n is not attempted)."""
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs)) / len(diffs)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        total = sum(d if rng.random() < .5 else -d for d in diffs)
        extreme += abs(total) / len(diffs) >= observed - 1e-15
    return {'p_value': (extreme + 1) / (n_resamples + 1), 'resamples': n_resamples,
            'nonzero_pairs': sum(d != 0 for d in diffs), 'ties': sum(d == 0 for d in diffs)}


def compare_paired(per_user_a, per_user_b, metric, n_resamples=10000, seed=0):
    users = sorted(set(per_user_a) & set(per_user_b))
    if set(per_user_a) != set(per_user_b):
        raise ValueError('Models were evaluated on different users')
    a = [per_user_a[u][metric] for u in users]
    b = [per_user_b[u][metric] for u in users]
    wins = sum(x > y for x, y in zip(a, b))
    losses = sum(x < y for x, y in zip(a, b))
    return {'metric': metric, 'users': len(users), 'mean_a': statistics.mean(a), 'mean_b': statistics.mean(b),
            'wins_a': wins, 'wins_b': losses, 'ties': len(users) - wins - losses,
            'bootstrap': paired_bootstrap(a, b, n_resamples, seed),
            'permutation': paired_permutation(a, b, n_resamples, seed)}


def interpret(result, alpha=.05):
    ci = result['bootstrap']['ci95']
    p = result['permutation']['p_value']
    if ci[0] > 0 and p < alpha:
        return 'A higher; CI excludes 0 (exploratory, single split)'
    if ci[1] < 0 and p < alpha:
        return 'B higher; CI excludes 0 (exploratory, single split)'
    return 'No reliable difference: CI includes 0 or p >= 0.05'


def targets_from_rows(rows):
    targets = defaultdict(set)
    for r in rows:
        targets[r['user_id']].add(r['item_id'])
    return targets


def validation_history(tables):
    return targets_from_rows(r for r in tables['seen_history.jsonl'] if r['observed_in'] == 'train')


def validate_validation_topk(rows, tables, k):
    """Check the saved prefix against the locked full-ranking validation candidates."""
    cohort = set(tables['eval_users.json']['validation'])
    targets = targets_from_rows(tables['validation.jsonl'])
    if not cohort or set(targets) != cohort or len(rows) != len(cohort) or {r['user_id'] for r in rows} != cohort:
        raise ValueError('Saved rankings and validation targets must cover exactly the locked validation users')
    seen = validation_history(tables)
    catalog = set(range(len(tables['id_maps.json']['items'])))
    for row in rows:
        user, items = row['user_id'], row['items']
        candidates = catalog - seen[user]
        unique = set(items)
        if not targets[user] <= candidates:
            raise ValueError(f'User {user}: validation targets outside the candidate set')
        if len(unique) != len(items) or not unique <= candidates:
            raise ValueError(f'User {user}: saved ranking contains repeated or ineligible items')
        if len(items) < min(k, len(candidates)):
            raise ValueError(f'User {user}: saved ranking is too short to evaluate @{k}')
