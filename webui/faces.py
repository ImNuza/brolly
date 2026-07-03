"""On-demand face clustering: greedy centroid assignment over stored detections.

The faces page groups unlabeled detections into per-person clusters at
request time; nothing here persists (design D2: clusters are ephemeral,
identity persists only by naming). Pure numpy over sidecar detection rows,
kept separate from app.py so the math is testable without FastAPI fakes and
from sidecar.py so that layer stays free of embedding semantics.
"""

from __future__ import annotations

import numpy as np

# Minimum cosine between a detection and a cluster's running mean embedding
# to join that cluster. Calibrated on the real library at M0 (2,920
# detections): 0.55 keeps one person's footage in one dominant, visually
# pure cluster (recall 0.98) while distinct people in the same crowd frames
# never fuse. See design.md's calibration record for the measurements.
FACE_CLUSTER_THRESHOLD = 0.55

# The page's strictness control, mirroring search strictness: Strict splits
# an over-merged pair of lookalikes (0.62 measured to separate by pose with
# zero contamination), Loose gathers an over-split person (0.48 measured at
# full recall with no new fusions). Same M0 calibration record.
CLUSTER_THRESHOLDS = {
    "strict": 0.62,
    "normal": FACE_CLUSTER_THRESHOLD,
    "loose": 0.48,
}

_EMBEDDING_DIM = 512


def cluster_faces(rows: list[dict], threshold: float = FACE_CLUSTER_THRESHOLD) -> list[dict]:
    """Group detection *rows* into clusters of the same person.

    Each row needs `det_score` and `embedding` (the sidecar's raw float32
    bytes, L2-normalized by the writer). Detections walk in det_score-
    descending order (ties keep input order, so output is deterministic
    given input order): each joins the FIRST cluster, in founding order,
    whose re-normalized running-mean embedding matches at >= *threshold*,
    else founds a new cluster. First-match, not best-match, per design D1:
    M0 measured best-match fragmenting a person by pose, while first-match
    lets the earliest, sharpest-seeded cluster win borderline detections.

    Returns clusters in founding order as {"indexes": [...], "centroid":
    ndarray}: indexes are positions in *rows* in join order (the seed, the
    cluster's best detection, first) and the centroid is the final
    L2-normalized float32 mean. One pass, O(n x k) dot products, no n x n
    matrix, so a whole-library call stays cheap (design D1).
    """
    if not rows:
        return []

    embeddings = np.stack(
        [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
    )
    order = sorted(range(len(rows)), key=lambda i: -float(rows[i]["det_score"]))

    # Preallocated running state, one slot per possible cluster: sums hold
    # unnormalized member sums, centroids their re-normalized means.
    max_k = len(rows)
    sums = np.zeros((max_k, _EMBEDDING_DIM), dtype=np.float32)
    centroids = np.zeros((max_k, _EMBEDDING_DIM), dtype=np.float32)
    members: list[list[int]] = []

    for i in order:
        e = embeddings[i]
        joined = None
        if members:
            sims = centroids[: len(members)] @ e
            hits = np.nonzero(sims >= threshold)[0]
            if hits.size:
                joined = int(hits[0])
        if joined is None:
            k = len(members)
            sums[k] = e
            norm = float(np.linalg.norm(e))
            centroids[k] = e / norm if norm > 0 else e
            members.append([i])
        else:
            sums[joined] += e
            norm = float(np.linalg.norm(sums[joined]))
            centroids[joined] = sums[joined] / norm if norm > 0 else sums[joined]
            members[joined].append(i)

    return [
        {"indexes": m, "centroid": centroids[k].copy()}
        for k, m in enumerate(members)
    ]
