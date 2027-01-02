from __future__ import annotations

import json

from benchmarks.clinc150_external_v14 import run


def test_clinc_external_audit_excludes_complete_domains_from_training(tmp_path):
    payload = {
        "train": [
            ["banking balance account", "balance"],
            ["show account balance", "balance"],
            ["pay bank bill", "pay_bill"],
            ["submit my bill payment", "pay_bill"],
            ["traffic update", "traffic"],
            ["current traffic", "traffic"],
            ["flight status", "flight_status"],
            ["check flight status", "flight_status"],
        ],
        "val": [
            ["check balance", "balance"],
            ["pay my bill", "pay_bill"],
            ["traffic is busy", "traffic"],
            ["flight status now", "flight_status"],
        ],
        "test": [
            ["account balance now", "balance"],
            ["pay the bill", "pay_bill"],
            ["traffic condition", "traffic"],
            ["flight status update", "flight_status"],
        ],
        "oos_val": [
            ["tell me about quantum physics", "oos"],
            ["explain ancient history", "oos"],
        ],
        "oos_test": [
            ["what are black holes", "oos"],
            ["how do plants grow", "oos"],
        ],
    }
    domains = {
        "banking": ["balance", "pay_bill"],
        "auto_and_commute": ["traffic"],
        "travel": ["flight_status"],
    }
    dataset_path = tmp_path / "clinc.json"
    domains_path = tmp_path / "domains.json"
    dataset_path.write_text(json.dumps(payload), encoding="utf-8")
    domains_path.write_text(json.dumps(domains), encoding="utf-8")

    report = run(dataset_path, domains_path)
    assert report["dataset"]["heldout_domains"] == ["auto_and_commute", "travel"]
    assert report["dataset"]["model_training_examples"] == 4
    assert report["dataset"]["trained_intent_classes"] == 2
    assert report["dataset"]["heldout_domain_test_examples"] == 2
    assert report["dataset"]["seen_test_examples"] == 2
    assert "unseen_domain_test" in report["metrics"]
    assert "oos_test" in report["metrics"]
