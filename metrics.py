"""Recompute Moderate car 3D AP_R40 from paired matching events."""
import numpy as np
SEEDS = ("804", "805", "806")
CSS = "joint_with_prior"
REPLICATES = 2000
RNG = 12152026
# Use repeated additions, as in the original 41-point threshold loop.
RECALL = np.r_[0.0, np.cumsum(np.full(40, 1.0 / 40))]


def threshold_ranks(n, count):
    """One-based ranks in descending pass-one scores, including ties.

    KITTI keeps the current score unless the next rank is nearer to the
    target recall. This equivalent rank calculation uses the two adjacent
    integers per target, retains the lower rank on ties and includes the
    last available score once when recall runs out. These samples have
    many more than 40 annotations, so consecutive targets cannot collide.
    """
    if n < 80 or not 0 < count <= n:
        raise ValueError("Unexpected recall range for this evidence")
    lower = np.floor(RECALL * n).astype(np.int64)
    nearer_next = ((lower + 1) / n - RECALL) < (RECALL - lower / n)
    ranks = lower + nearer_next
    ranks[0] = 1
    end = int(np.searchsorted(ranks, count))
    return np.minimum(ranks[:end + 1], count)


def r40(draws, ng, one, two):
    """Replay the original and all paired draws from the two sorted passes."""
    if np.any(np.diff(one[0]) > 0) or np.any(np.diff(two[0]) > 0):
        raise ValueError("Scores must be in descending order")
    frames1, frames2 = one[1].astype(np.intp), two[1].astype(np.intp)
    negative_scores = -two[0]
    output = np.empty(len(draws))
    for b, weights in enumerate(draws):
        # Repeated scores are represented by their cumulative multiplicities.
        cumulative = np.cumsum(weights[frames1], dtype=np.int64)
        ranks = threshold_ranks(ng @ weights, cumulative[-1])
        scores = one[0, np.searchsorted(cumulative, ranks)]
        # The second pass stores TP/FP increments at all local score changes.
        # Include every detection of exactly the threshold score.
        stop = np.searchsorted(negative_scores, -scores, side="right")
        if np.any(stop == 0):
            raise ValueError("Missing score events")
        multiplicity = weights[frames2]
        tp = np.cumsum(two[2] * multiplicity)[stop - 1]
        fp = np.cumsum(two[3] * multiplicity)[stop - 1]
        precision = np.zeros(41)
        precision[:len(scores)] = tp / (tp + fp)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        output[b] = np.cumsum(envelope[1:])[-1] * (100.0 / 40)
    return output


def describe(values):
    sample = values[1:]
    return dict(estimate=values[0], p025=np.quantile(sample, 0.025),
                p975=np.quantile(sample, 0.975), bootstrap_sd=sample.std(ddof=1),
                positive_fraction=np.mean(sample > 0))


