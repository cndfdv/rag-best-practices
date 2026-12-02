"""Checks on the experimental controls without loading model weights."""
import numpy as np

from examples.study_splitters import MODES, StudySplitters


class TopicEncoder:
    """Return one of two unit vectors while recording each E5 input prefix."""

    def __init__(self):
        self.prefixes = []

    def encode(self, texts, **kwargs):
        self.prefixes.extend(t.partition(": ")[0] for t in texts)
        return np.array([[0, 1] if "склад" in t else [1, 0] for t in texts])


def test_relative_cut_respects_ties_and_preserves_position():
    from types import SimpleNamespace
    encoder = TopicEncoder()
    study = StudySplitters(SimpleNamespace(model=encoder))
    sentences = ["Срок " + "а" * 60 + ".", "Срок " + "б" * 60 + ".",
                 "Про склад " + "в" * 60 + ".", "Про склад " + "г" * 60 + "."]
    text = " ".join(sentences)
    study.prepare([text])
    assert {"query", "passage"} == set(encoder.prefixes)
    assert study.spans(text, "sentences", 380) == [(0, len(text))]
    for mode in ("query-p80", "query-078", "passage-078"):
        spans = study.spans(text, mode, 380)
        assert [text[a:b] for a, b in spans] == [" ".join(sentences[:2]), " ".join(sentences[2:])]


def test_constant_signal_does_not_create_relative_boundaries():
    from types import SimpleNamespace
    study = StudySplitters(SimpleNamespace(model=TopicEncoder()))
    text = " ".join(["Правило для текстов без смены темы."] * 29)
    study.prepare([text])
    for budget in (380, 600):
        control = study.spans(text, "sentences", budget)
        for mode in MODES:
            spans = study.spans(text, mode, budget)
            assert all(0 < end - start <= budget for start, end in spans)
            assert "".join("".join(text[a:b].split()) for a, b in spans) == "".join(text.split())
            if mode != "fixed":
                assert spans == control
