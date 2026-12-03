import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(("k", "recall"), [(1, 0.75), (2, 1.0)])
def test_guide_recall_changes_when_both_passages_fit(k, recall):
    root = Path(__file__).resolve().parents[1]
    output = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "examples.compare",
            "examples/documents",
            "examples/data/first-questions.jsonl",
            "--candidate-k",
            "5",
            "--k",
            str(k),
        ],
        cwd=root,
        text=True,
    )
    result = json.loads(output)
    assert result["query_count"] == 2
    assert result["candidate_recall"] == 1
    assert result["baseline"]["recall_at_k"] == recall
