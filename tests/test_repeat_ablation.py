from wise_n.semantic_training.repeat_ablation import _matched_coverage_report


def test_repeat_ablation_matches_answer_counts_and_reports_common_cases():
    # The intentionally incorrect high-confidence prediction must still be
    # selected first: correctness is measured after confidence-only ranking.
    no_repeat = (
        ("test-a", 0.99, False),
        ("test-b", 0.80, True),
        ("test-c", 0.60, False),
        ("test-x", 0.40, True),
    )
    repeat = (
        ("test-b", 0.95, False),
        ("test-c", 0.70, True),
        ("test-d", 0.50, True),
    )

    report = _matched_coverage_report(
        no_repeat, repeat, total_examples=10
    )

    assert report["no_forced_repeat_answered"] == 4
    assert report["repeat_quota_answered"] == 3
    assert report["shared_answerable_test_examples"] == 2

    global_points = report["different_answerable_examples_matched"]
    assert global_points
    for point in global_points:
        assert point["no_forced_repeats"]["accepted"] == point["repeat_quota"]["accepted"]
        assert point["no_forced_repeats"]["coverage"] == point["repeat_quota"]["coverage"]
    assert global_points[0]["no_forced_repeats"]["correct"] == 0

    shared_points = report["same_answerable_examples_matched"]
    assert shared_points
    for point in shared_points:
        assert point["available_capacity"] == 2
        assert point["no_forced_repeats"]["accepted"] == point["repeat_quota"]["accepted"]
        assert point["no_forced_repeats"]["coverage"] == point["repeat_quota"]["coverage"]


def test_repeat_ablation_returns_no_matched_points_when_no_arm_can_answer():
    report = _matched_coverage_report((), (), total_examples=5)
    assert report["different_answerable_examples_matched"] == []
    assert report["same_answerable_examples_matched"] == []
    assert report["shared_answerable_test_examples"] == 0
