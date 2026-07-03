"""Tests for webui.faces, the on-demand face clustering helper.

cluster_faces is a pure function over detection rows (no database, no app
state), so these tests need no BROLL_DATA isolation: they feed crafted
embeddings and assert on the returned clusters. Embeddings are built as
unit vectors at chosen angles in a 2D plane inside the 512-dim space, so
the cosine between any two is exactly cos(angle difference) and every
threshold interaction is controllable.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from webui import faces


def emb_at(degrees: float) -> bytes:
    """A unit 512-dim float32 embedding at *degrees* in the (dim0, dim1)
    plane, as the raw bytes sidecar rows carry."""
    v = np.zeros(512, dtype=np.float32)
    v[0] = math.cos(math.radians(degrees))
    v[1] = math.sin(math.radians(degrees))
    return v.tobytes()


def row(degrees: float, det_score: float) -> dict:
    return {"det_score": det_score, "embedding": emb_at(degrees)}


class TestCalibratedConstants:
    def test_default_threshold_matches_m0_calibration(self):
        assert faces.FACE_CLUSTER_THRESHOLD == 0.55

    def test_strictness_map_matches_m0_calibration(self):
        assert faces.CLUSTER_THRESHOLDS == {
            "strict": 0.62,
            "normal": 0.55,
            "loose": 0.48,
        }


class TestClusterFacesBasics:
    def test_empty_rows_returns_empty(self):
        assert faces.cluster_faces([], threshold=0.55) == []

    def test_single_row_is_one_cluster(self):
        clusters = faces.cluster_faces([row(0.0, 0.9)], threshold=0.55)
        assert len(clusters) == 1
        assert clusters[0]["indexes"] == [0]

    def test_identical_embeddings_form_one_cluster(self):
        rows = [row(0.0, 0.9), row(0.0, 0.8), row(0.0, 0.7)]
        clusters = faces.cluster_faces(rows, threshold=0.55)
        assert len(clusters) == 1
        assert sorted(clusters[0]["indexes"]) == [0, 1, 2]

    def test_orthogonal_embeddings_form_separate_clusters(self):
        rows = [row(0.0, 0.9), row(90.0, 0.8)]
        clusters = faces.cluster_faces(rows, threshold=0.55)
        assert len(clusters) == 2
        assert [c["indexes"] for c in clusters] == [[0], [1]]

    def test_centroid_is_normalized_float32(self):
        clusters = faces.cluster_faces([row(30.0, 0.9)], threshold=0.55)
        centroid = clusters[0]["centroid"]
        assert centroid.dtype == np.float32
        assert centroid.shape == (512,)
        assert np.linalg.norm(centroid) == pytest.approx(1.0, abs=1e-5)


class TestThresholdParameter:
    def test_pair_at_cosine_05_merges_below_threshold(self):
        # cos(60 deg) = 0.5 exactly.
        rows = [row(0.0, 0.9), row(60.0, 0.8)]
        clusters = faces.cluster_faces(rows, threshold=0.45)
        assert len(clusters) == 1

    def test_pair_at_cosine_05_splits_above_threshold(self):
        rows = [row(0.0, 0.9), row(60.0, 0.8)]
        clusters = faces.cluster_faces(rows, threshold=0.55)
        assert len(clusters) == 2


class TestSeedingAndDeterminism:
    def test_highest_det_score_seeds_the_cluster(self):
        """Detections walk in det_score-descending order, so the sharpest
        face founds the cluster and is the first index in it, regardless of
        input position."""
        rows = [row(5.0, 0.6), row(0.0, 0.95), row(2.0, 0.7)]
        clusters = faces.cluster_faces(rows, threshold=0.55)
        assert len(clusters) == 1
        assert clusters[0]["indexes"][0] == 1

    def test_det_score_ties_keep_input_order(self):
        rows = [row(0.0, 0.9), row(90.0, 0.9)]
        clusters = faces.cluster_faces(rows, threshold=0.55)
        assert [c["indexes"] for c in clusters] == [[0], [1]]

    def test_same_input_gives_identical_output(self):
        rows = [row(d, 0.9 - d / 1000) for d in (0.0, 10.0, 55.0, 90.0, 140.0)]
        first = faces.cluster_faces(rows, threshold=0.55)
        second = faces.cluster_faces(rows, threshold=0.55)
        assert [c["indexes"] for c in first] == [c["indexes"] for c in second]
        for a, b in zip(first, second):
            assert np.array_equal(a["centroid"], b["centroid"])


class TestAssignmentRule:
    def test_first_match_wins_over_best_match(self):
        """Design D1 pins first-match assignment: a detection matching two
        clusters above threshold joins the earliest-founded one, even when
        the later cluster is the better cosine (M0 measured best-match
        fragmenting a person by pose; see the calibration record)."""
        rows = [
            row(0.0, 0.9),   # founds cluster 0
            row(60.0, 0.8),  # cos to c0 = 0.5 < 0.6, founds cluster 1
            row(40.0, 0.7),  # cos to c0 ~ 0.766, to c1 ~ 0.94: joins c0 (first)
        ]
        clusters = faces.cluster_faces(rows, threshold=0.6)
        assert clusters[0]["indexes"] == [0, 2]
        assert clusters[1]["indexes"] == [1]

    def test_running_centroid_gathers_drifted_pose(self):
        """The centroid is the re-normalized running mean, so a detection
        too far from the seed can still join once earlier members pulled
        the mean toward it (how M0 gathered profile shots)."""
        rows = [
            row(0.0, 0.9),    # seed
            row(20.0, 0.85),  # cos(20) ~ 0.94 joins; centroid now at 10 deg
            row(35.0, 0.8),   # cos to seed 0.819 < 0.9, but to centroid cos(25) ~ 0.906
        ]
        clusters = faces.cluster_faces(rows, threshold=0.9)
        assert len(clusters) == 1
        assert clusters[0]["indexes"] == [0, 1, 2]

    def test_zero_norm_embedding_does_not_crash(self):
        """A zero embedding should never occur (the writer L2-normalizes),
        but if one sneaks in it must isolate as its own cluster rather than
        poisoning centroids with NaN."""
        zero = {"det_score": 0.9, "embedding": np.zeros(512, dtype=np.float32).tobytes()}
        rows = [row(0.0, 0.95), zero, row(1.0, 0.85)]
        clusters = faces.cluster_faces(rows, threshold=0.55)
        sizes = sorted(len(c["indexes"]) for c in clusters)
        assert sizes == [1, 2]
        for c in clusters:
            assert not np.isnan(c["centroid"]).any()
