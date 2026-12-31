"""Binary, full-catalog ranking metrics; macro average over evaluable users."""
import math


def user_metrics(ranked, targets, k):
    if k < 1 or not targets:
        raise ValueError('Positive K and nonempty targets required')
    if len(ranked) != len(set(ranked)):
        raise ValueError('Repeated recommendation item')
    top = ranked[:k]
    hits = sum(item in targets for item in top)
    dcg = sum(1 / math.log2(index + 2) for index, item in enumerate(top) if item in targets)
    ideal = sum(1 / math.log2(index + 2) for index in range(min(k, len(targets))))
    return {'recall': hits / len(targets), 'ndcg': dcg / ideal}
