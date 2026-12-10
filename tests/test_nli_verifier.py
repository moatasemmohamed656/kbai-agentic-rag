"""Tests for the NLI semantic support checker and its Verifier integration."""

import json

import pytest

from agents.nli_verifier import ModernBertNLISupport, NliSupportReport, split_claims
from agents.verifier import VerifierAgent
from config.settings import Settings
from core.errors import AgentError
from core.state import AgentState, EvidenceChunk


def chunk(chunk_id: str, text: str, doc_name: str = "registration_deadlines.txt") -> EvidenceChunk:
    """Create one evidence chunk for a semantic check."""
    return EvidenceChunk(chunk_id=chunk_id, doc_id="doc", doc_name=doc_name, page=None, text=text, score=0.9)


def state(answer: str = "", **overrides) -> AgentState:
    """Create a knowledge-route state with one cited chunk and one unrelated chunk."""
    defaults = {
        "route": "knowledge",
        "answer": answer,
        "candidates": [
            chunk("c1", "The autumn registration portal closes at 11:59 p.m. on September 3."),
            chunk("c2", "Library loans last 21 days."),
        ],
        "citations": ["c1"],
    }
    defaults.update(overrides)
    return AgentState(session_id="test", question="When does autumn registration close?", **defaults)


class ScriptedSupport(ModernBertNLISupport):
    """Return scripted predictions so tests never load a model."""

    def __init__(self, script: dict[str, dict] | None = None, default: dict | None = None, **kwargs) -> None:
        """Store per-claim scripted predictions."""
        super().__init__("scripted-model", **kwargs)
        self._script = script or {}
        self._default = default or {"label": "FORWARD_ENTAILMENT", "confidence": 0.9}
        self.seen_pairs: list[tuple[str, str]] = []

    def classify_pairs(self, pairs):  # type: ignore[override]
        """Return scripted label decisions and record the checked pairs."""
        results = []
        for premise, hypothesis in pairs:
            self.seen_pairs.append((premise, hypothesis))
            results.append(dict(self._script.get(hypothesis, self._default)))
        return results


class StubLLM:
    """Record prompts and return a scripted verification."""

    def __init__(self, response: dict | None = None) -> None:
        """Store the scripted LLM response."""
        self.response = response or {"status": "pass", "reason": "The answer is supported."}
        self.prompts: list[str] = []

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict:
        """Record the prompt and return the scripted response."""
        del system_instruction
        self.prompts.append(prompt)
        return dict(self.response)


class StubSupport:
    """Return a fixed support report and record calls."""

    def __init__(self, support_report: NliSupportReport) -> None:
        """Store the report returned for every call."""
        self.report = support_report
        self.calls: list[tuple[str, list[str], list[str]]] = []

    def check_claims(self, answer: str, evidence, citations=()) -> NliSupportReport:
        """Record the call and return the stored report."""
        self.calls.append((answer, [item.chunk_id for item in evidence], list(citations)))
        return self.report


def make_report(status: str = "pass", reason: str = "Semantic check: all claims are entailed by the evidence.") -> NliSupportReport:
    """Create a minimal support report."""
    return NliSupportReport(status=status, reason=reason, model_name="stub")


def test_split_claims_splits_sentences_and_drops_fragments() -> None:
    """Split multi-sentence answers and ignore fragments shorter than the minimum."""
    claims = split_claims("The deadline is September 3. Late work needs approval!\nNo")
    assert claims == ["The deadline is September 3.", "Late work needs approval!"]
    assert split_claims("   ") == []
    assert split_claims("The portal closes at 11:59 p.m. on September 3.") == [
        "The portal closes at 11:59 p.m. on September 3."
    ]


def test_check_claims_pairs_claims_with_the_best_matching_sentence() -> None:
    """Split chunks into sentences and check the sentence that overlaps the claim."""
    support = ScriptedSupport()
    evidence = [
        chunk(
            "c1",
            "Library loans last 21 days. The autumn registration portal closes at 11:59 p.m. on September 3. "
            "Course reserves cannot be renewed.",
        )
    ]
    report = support.check_claims("The portal closes on September 3.", evidence, ["c1"])
    assert support.seen_pairs[0][0].startswith("The autumn registration portal closes")
    assert report.checks and report.checks[0].unit.startswith("The autumn registration portal closes")
    assert json.loads(json.dumps(report.to_dict()))["checks"][0]["chunk_id"] == "c1"


def test_check_claims_passes_when_evidence_entails_every_claim() -> None:
    """Treat forward entailment from evidence to claim as support."""
    support = ScriptedSupport(default={"label": "FORWARD_ENTAILMENT", "confidence": 0.9})
    report = support.check_claims("The portal closes on September 3.", [chunk("c1", "cited text")], ["c1"])
    assert report.status == "pass"
    assert report.supported_claims == ["The portal closes on September 3."]
    assert report.unsupported_claims == []
    assert [checked.chunk_id for checked in report.checks] == ["c1"]
    assert support.seen_pairs == [("cited text", "The portal closes on September 3.")]


def test_check_claims_revises_unsupported_claims() -> None:
    """Return revise when the best evidence decision does not support a claim."""
    support = ScriptedSupport(script={"The deadline is October 1.": {"label": "NEGATIVE_OTHER", "confidence": 0.9}})
    report = support.check_claims("The deadline is October 1.", [chunk("c1", "cited text")], ["c1"])
    assert report.status == "revise"
    assert report.unsupported_claims == ["The deadline is October 1."]
    assert "NEGATIVE_OTHER" in report.reason


def test_check_claims_treats_overclaim_as_revise() -> None:
    """Return revise when only the claim entails the evidence (claim is too strong)."""
    support = ScriptedSupport(default={"label": "BACKWARD_ENTAILMENT", "confidence": 0.8})
    report = support.check_claims("Every deadline is October 1.", [chunk("c1", "cited text")], ["c1"])
    assert report.status == "revise"
    assert report.unsupported_claims == ["Every deadline is October 1."]


def test_check_claims_reports_uncertain_below_threshold() -> None:
    """Keep low-confidence decisions advisory instead of failing the check."""
    support = ScriptedSupport(default={"label": "NEGATIVE_OTHER", "confidence": 0.4}, confidence_threshold=0.55)
    report = support.check_claims("The deadline is October 1.", [chunk("c1", "cited text")], ["c1"])
    assert report.status == "pass"
    assert report.uncertain_claims == ["The deadline is October 1."]
    assert report.unsupported_claims == []


def test_check_claims_retrieves_more_without_evidence() -> None:
    """Ask for more evidence when no chunk can be checked."""
    support = ScriptedSupport()
    report = support.check_claims("A supported claim.", [], [])
    assert report.status == "retrieve_more"
    assert report.checks == []


def test_check_claims_prefers_cited_chunks() -> None:
    """Only check chunks that the answer actually cites."""
    support = ScriptedSupport()
    support.check_claims("The portal closes on September 3.", [chunk("c0", "unrelated text"), chunk("c1", "cited text")], ["c1"])
    assert [premise for premise, _ in support.seen_pairs] == ["cited text"]


def test_report_serializes_as_json() -> None:
    """Serialize the report into the verification state without custom encoders."""
    support = ScriptedSupport()
    report = support.check_claims("The portal closes on September 3.", [chunk("c1", "cited text")], ["c1"])
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["status"] == "pass"
    assert payload["checks"][0]["chunk_id"] == "c1"


def test_support_model_validates_arguments() -> None:
    """Reject empty model names and out-of-range thresholds early."""
    with pytest.raises(ValueError):
        ModernBertNLISupport("   ")
    with pytest.raises(ValueError):
        ModernBertNLISupport("model", confidence_threshold=1.5)


def test_settings_validate_nli_options() -> None:
    """Validate the NLI verifier settings and reject invalid values."""
    assert Settings(nli_verifier_enabled=False).nli_verifier_enabled is False
    with pytest.raises(ValueError):
        Settings(nli_verifier_action="ignore")
    with pytest.raises(ValueError):
        Settings(nli_confidence_threshold=1.5)
    with pytest.raises(ValueError):
        Settings(nli_confidence_threshold=True)
    with pytest.raises(ValueError):
        Settings(nli_model_name=" ")


def test_verifier_enforces_semantic_failures_without_calling_the_llm() -> None:
    """Short-circuit to revise when the semantic check finds an unsupported claim."""
    llm = StubLLM()
    support = StubSupport(make_report("revise", "Semantic check: 1 of 1 claim(s) are not supported by the evidence."))
    verifier = VerifierAgent(llm, nli_support=support, nli_action="enforce")
    result = verifier.execute(state("The deadline is October 1."))
    assert result.output["verification"]["status"] == "revise"
    assert result.output["verification"]["semantic_check"]["status"] == "revise"
    assert llm.prompts == []


def test_verifier_defaults_to_advisory_semantics() -> None:
    """Keep the LLM decision by default and record the semantic report."""
    llm = StubLLM({"status": "pass", "reason": "The answer is supported."})
    support = StubSupport(make_report("revise", "Semantic check: unsupported claim."))
    result = VerifierAgent(llm, nli_support=support).execute(state("The deadline is October 1."))
    assert result.output["verification"]["status"] == "pass"
    assert result.output["verification"]["semantic_check"]["status"] == "revise"
    assert llm.prompts and "SEMANTIC SUPPORT CHECK (NLI)" in llm.prompts[0]


def test_verifier_advisory_records_semantics_but_defers_to_the_llm() -> None:
    """Include the semantic report in the prompt without forcing a revision."""
    llm = StubLLM({"status": "pass", "reason": "The answer is supported."})
    support = StubSupport(make_report("revise", "Semantic check: unsupported claim."))
    verifier = VerifierAgent(llm, nli_support=support, nli_action="advisory")
    result = verifier.execute(state("The deadline is October 1."))
    assert result.output["verification"]["status"] == "pass"
    assert llm.prompts and "SEMANTIC SUPPORT CHECK (NLI)" in llm.prompts[0]
    assert result.output["verification"]["semantic_check"]["status"] == "revise"


def test_verifier_falls_back_when_the_support_model_fails() -> None:
    """Keep the LLM check working when the optional model cannot run."""

    class FailingSupport:
        def check_claims(self, answer, evidence, citations=()):
            raise AgentError("model unavailable")

    llm = StubLLM()
    result = VerifierAgent(llm, nli_support=FailingSupport()).execute(state("The portal closes on September 3."))
    assert result.output["verification"]["status"] == "pass"
    assert llm.prompts and "unavailable" in llm.prompts[0]


def test_verifier_skips_semantic_check_for_general_route() -> None:
    """Never run the document support check on general-knowledge answers."""
    calls: list[str] = []

    class RecordingSupport:
        def check_claims(self, answer, evidence, citations=()):
            calls.append(answer)
            return make_report()

    llm = StubLLM()
    general = state("A general answer.", route="general", candidates=[], citations=[])
    result = VerifierAgent(llm, nli_support=RecordingSupport()).execute(general)
    assert calls == []
    assert result.output["verification"]["status"] == "pass"
