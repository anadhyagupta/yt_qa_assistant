from yt_qa.answering import (
    INSUFFICIENT_MESSAGE,
    answer_question,
    assess_evidence,
    linkify_timestamps,
    validate_citations,
)
from yt_qa.ollama_client import OllamaError


class FakeLLM:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def test_answerable_question_is_accepted(garden_retriever):
    res = answer_question("How often should I water the plants?", garden_retriever)
    assert res.status == "passages"
    assert res.evidence.sufficient
    assert any("Water deeply" in h.chunk.text for h in res.hits)


def test_unanswerable_question_is_refused(garden_retriever):
    res = answer_question("How much does a greenhouse cost?", garden_retriever)
    assert res.status == "insufficient_evidence"
    assert res.answer_text == INSUFFICIENT_MESSAGE


def test_gibberish_is_refused(garden_retriever):
    res = answer_question("qwerty zxcvb", garden_retriever)
    # semantic search always returns nearest chunks; the evidence gate must still refuse
    assert res.status == "insufficient_evidence"


def test_llm_not_called_when_evidence_insufficient(garden_retriever):
    llm = FakeLLM(reply="[0:15] made up")
    res = answer_question("How much does a greenhouse cost?", garden_retriever, answer_mode="ollama", llm=llm)
    assert res.status == "insufficient_evidence" and llm.calls == 0


def test_ollama_down_falls_back_to_passages(garden_retriever):
    llm = FakeLLM(error=OllamaError("Ollama is not running"))
    res = answer_question("How often should I water?", garden_retriever, answer_mode="ollama", llm=llm)
    assert res.status == "passages" and res.mode_used == "retrieval"
    assert any("Ollama" in w for w in res.warnings)


def test_ollama_valid_citation_is_accepted(garden_retriever):
    llm = FakeLLM(reply="Water deeply two or three times a week [1:45].")
    res = answer_question("How often should I water?", garden_retriever, answer_mode="ollama", llm=llm)
    assert res.status == "generated" and res.citations == [105.0]


def test_ollama_without_valid_citation_is_discarded(garden_retriever):
    llm = FakeLLM(reply="Every day, definitely [59:59].")
    res = answer_question("How often should I water?", garden_retriever, answer_mode="ollama", llm=llm)
    assert res.status == "passages"
    assert any("unverified" in w for w in res.warnings)


def test_ollama_declares_insufficient(garden_retriever):
    llm = FakeLLM(reply="INSUFFICIENT_EVIDENCE")
    res = answer_question("How often should I water?", garden_retriever, answer_mode="ollama", llm=llm)
    assert res.status == "insufficient_evidence"


def test_validate_and_linkify(garden_retriever):
    hits = garden_retriever.search("water", k=2)
    t = int(hits[0].chunk.start)
    valid, invalid = validate_citations(f"x [{t // 60}:{t % 60:02d}] y [99:00]", hits)
    assert valid == [float(t)] and invalid == [5940.0]
    text = linkify_timestamps("See [1:30].", "dQw4w9WgXcQ")
    assert "&t=90s" in text
    assert linkify_timestamps("See [1:30].", "sample_video") == "See [1:30]."


def test_assess_evidence_empty():
    assert not assess_evidence("anything", []).sufficient
