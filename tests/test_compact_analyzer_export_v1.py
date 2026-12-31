from benchmarks.export_compact_analyzer_v1 import export_compact_model
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer


def test_exported_compact_analyzer_round_trips_with_training_provenance(tmp_path):
    training = tmp_path / "tiny.conllu"
    training.write_text(
        "1\tMaya\tMaya\tPROPN\t_\tNumber=Sing\t2\tnsubj\t_\t_\n"
        "2\tdelivered\tdeliver\tVERB\t_\tTense=Past\t0\troot\t_\t_\n"
        "3\tparcel\tparcel\tNOUN\t_\tNumber=Sing\t2\tobj\t_\t_\n\n",
        encoding="utf-8",
    )
    output = tmp_path / "model.json"
    summary = export_compact_model(training, output)
    import json
    payload = json.loads(output.read_text(encoding="utf-8"))
    restored = EnglishLinguisticTransfer.from_compact_dict(payload)
    assert summary["training_sentences"] == 1
    assert summary["training_tokens"] == 3
    assert restored.training_sentences == 1
    assert payload["training_provenance"]["split"] == "train"
    assert payload["training_provenance"]["graph_attached"] is False
    assert len(payload["training_provenance"]["training_file_sha256"]) == 64
