"""Unit tests for the Reranker. No model, network, or other agent is needed."""

import copy
import math
import time
from types import SimpleNamespace

import pytest

from agents.reranker import (
    RerankerAgent,
    apply_prior,
    build_idf,
    combine_features,
    content_tokens,
    dice_similarity,
    jaccard,
    is_valid_chunk,
    normalize_prior,
    safe_float,
    stem,
)
from core.base_agent import BaseAgent
from core.state import AgentState, EvidenceChunk


def chunk(chunk_id: str, text: str, doc_name: str = "Handbook.pdf", doc_id: str = "d1", page: int | None = 1, score: float = 0.0) -> EvidenceChunk:
    return EvidenceChunk(chunk_id=chunk_id, doc_id=doc_id, doc_name=doc_name, page=page, text=text, score=score)


def make_state(candidates, question: str = "What is the thesis deadline for masters students?", **overrides) -> AgentState:
    return AgentState(session_id="s1", question=question, candidates=candidates, **overrides)


def ranked_ids(result) -> list[str]:
    return [item.chunk_id for item in result.output["ranked_evidence"]]


DEADLINE = chunk("deadline", "The thesis deadline for masters students is May 15. Late submissions need dean approval.", "Graduate Handbook.pdf", "d1", 12, 0.40)
DEFENSE = chunk("defense", "Defense requirements: the thesis is presented to a committee of three faculty members.", "Graduate Handbook.pdf", "d1", 13, 0.50)
CAFETERIA = chunk("cafe", "The cafeteria serves lunch from 11 am to 2 pm. Meal plan signup closes Friday.", "Cafeteria Menu.pdf", "d2", 1, 0.55)
LIBRARY = chunk("library", "Library borrowing rules: books may be borrowed for fourteen days.", "Library Guide.pdf", "d3", 3, 0.45)


# ---- Contract with BaseAgent / AgentState ----

def test_is_a_base_agent_with_a_name():
    assert isinstance(RerankerAgent(), BaseAgent)
    assert RerankerAgent.name == "reranker"


def test_output_only_contains_ranked_evidence_and_merges_into_state():
    state = make_state([DEADLINE, DEFENSE, CAFETERIA])
    result = RerankerAgent().execute(state)
    assert result.ok and result.agent_name == "reranker"
    assert set(result.output) == {"ranked_evidence"}
    state.merge(result.output)  # would raise StateError on an unknown field
    assert state.ranked_evidence[0].chunk_id == "deadline"


def test_works_with_an_older_state_that_lacks_resolved_question_and_subquestions():
    legacy = SimpleNamespace(question="thesis deadline masters students", candidates=[DEADLINE, CAFETERIA])
    result = RerankerAgent().run(legacy)  # type: ignore[arg-type]
    assert result.ok and ranked_ids(result) == ["deadline"]


def test_run_does_not_mutate_state_or_candidates():
    candidates = [copy.copy(DEADLINE), copy.copy(DEFENSE), copy.copy(CAFETERIA)]
    state = make_state(candidates)
    snapshot = copy.deepcopy(state.to_dict())
    RerankerAgent().execute(state)
    assert state.to_dict() == snapshot
    assert state.ranked_evidence == []
    assert [c.score for c in state.candidates] == [0.40, 0.50, 0.55]


# ---- Ranking quality ----

def test_relevant_chunk_ranks_first_and_irrelevant_ones_are_dropped():
    result = RerankerAgent().execute(make_state([CAFETERIA, LIBRARY, DEFENSE, DEADLINE]))
    ids = ranked_ids(result)
    assert ids[0] == "deadline"
    assert "library" not in ids and "cafe" not in ids
    assert len(ids) < 4


def test_ranking_ignores_a_misleading_retriever_score():
    boosted = chunk("cafe", CAFETERIA.text, score=0.99)
    result = RerankerAgent().execute(make_state([boosted, chunk("deadline", DEADLINE.text, score=0.01)]))
    assert ranked_ids(result)[0] == "deadline"


def test_scores_are_relevance_values_in_unit_range_and_non_increasing():
    result = RerankerAgent().execute(make_state([DEFENSE, DEADLINE, CAFETERIA]))
    scores = [item.score for item in result.output["ranked_evidence"]]
    assert scores and all(0.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 0.5


def test_top_k_limits_output():
    topics = ["fees", "housing", "visa", "library", "advisor", "format", "ethics", "funding", "language", "archive"]
    many = [chunk(f"c{i}", f"The thesis deadline for masters students interacts with {topic} rules in section {i}.") for i, topic in enumerate(topics)]
    result = RerankerAgent(top_k=3).execute(make_state(many))
    assert len(result.output["ranked_evidence"]) == 3


def test_exact_phrase_beats_scattered_words():
    phrase = chunk("phrase", "Students must meet the thesis deadline before graduation.")
    scattered = chunk("scatter", "The deadline for the housing form differs. A thesis is a long document for students.")
    result = RerankerAgent().execute(make_state([scattered, phrase], question="thesis deadline students"))
    assert ranked_ids(result)[0] == "phrase"


def test_morphological_variants_match():
    plural = chunk("c1", "Submission deadlines for theses are announced each term.")
    unrelated = chunk("c2", "Parking permits are issued at the security office.")
    result = RerankerAgent().execute(make_state([unrelated, plural], question="What is the submission deadline?"))
    assert ranked_ids(result) == ["c1"]


def test_fuzzy_match_gives_partial_credit_below_exact():
    exact = chunk("exact", "The scholarship application opens in March.")
    typo = chunk("typo", "The scholarsip application opens in March.")
    result = RerankerAgent().execute(make_state([typo, exact], question="scholarship application"))
    by_id = {c.chunk_id: c.score for c in result.output["ranked_evidence"]}
    assert by_id["exact"] > by_id["typo"] > 0.0


def test_document_name_breaks_ties():
    same_text = "Fees must be paid before the term begins."
    named = chunk("named", same_text, doc_name="Tuition Fees Policy.pdf")
    other = chunk("other", same_text + " ", doc_name="Parking Guide.pdf")  # different id, near-identical text
    result = RerankerAgent(duplicate_threshold=1.0).execute(make_state([other, named], question="tuition fees"))
    assert ranked_ids(result)[0] == "named"


def test_arabic_text_is_matched():
    relevant = chunk("ar1", "موعد تسليم الرسالة هو الخامس عشر من مايو")
    other = chunk("ar2", "ساعات عمل المكتبة من الثامنة حتى الرابعة")
    result = RerankerAgent().execute(make_state([other, relevant], question="ما هو موعد تسليم الرسالة؟"))
    assert ranked_ids(result)[0] == "ar1"


def test_resolved_question_is_preferred_over_raw_follow_up():
    state = make_state([DEADLINE, LIBRARY], question="and what about it?", resolved_question="thesis deadline masters students")
    assert ranked_ids(RerankerAgent().execute(state))[0] == "deadline"


def test_subquestions_keep_evidence_for_each_part():
    state = make_state(
        [DEADLINE, DEFENSE, CAFETERIA],
        question="Tell me the thesis deadline and the defense requirements",
        subquestions=["thesis deadline masters students", "defense requirements committee"],
    )
    assert {"deadline", "defense"} <= set(ranked_ids(RerankerAgent().execute(state)))


def test_near_duplicate_texts_are_collapsed_but_distinct_ids_survive_otherwise():
    twin = chunk("deadline_copy", DEADLINE.text)
    state = make_state([DEADLINE, twin, DEFENSE], question="thesis deadline and defense requirements committee")
    result = RerankerAgent().execute(state)
    ids = ranked_ids(result)
    assert ("deadline" in ids) != ("deadline_copy" in ids)
    assert "defense" in ids


def test_same_chunk_id_is_only_returned_once():
    result = RerankerAgent().execute(make_state([DEADLINE, copy.copy(DEADLINE)]))
    assert ranked_ids(result) == ["deadline"]


def test_same_chunk_id_with_different_text_is_still_returned_once():
    first = chunk("dup", "The thesis deadline for masters students is May 15.")
    second = chunk("dup", "Masters students: thesis deadline extensions need dean approval and a written request.")
    ids = ranked_ids(RerankerAgent().execute(make_state([first, second])))
    assert ids == ["dup"]


def test_ranking_is_deterministic():
    candidates = [DEFENSE, DEADLINE, CAFETERIA, LIBRARY]
    first = RerankerAgent().execute(make_state(candidates)).output["ranked_evidence"]
    second = RerankerAgent().execute(make_state(list(reversed(candidates)))).output["ranked_evidence"]
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert [c.score for c in first] == [c.score for c in second]


# ---- Metadata preservation ----

def test_all_metadata_is_preserved_and_only_score_changes():
    original = chunk("c-42", "The thesis deadline for masters students is May 15.", "Handbook v2.pdf", "doc-7", None, 0.31)
    result = RerankerAgent().execute(make_state([original]))
    (item,) = result.output["ranked_evidence"]
    assert isinstance(item, EvidenceChunk)
    assert (item.chunk_id, item.doc_id, item.doc_name, item.page, item.text) == ("c-42", "doc-7", "Handbook v2.pdf", None, original.text)
    assert item.score != 0.31 and 0.0 < item.score <= 1.0
    assert item is not original and original.score == 0.31


# ---- Empty and invalid input ----

@pytest.mark.parametrize("candidates", [[], None, ()])
def test_empty_candidates_return_empty_ranking_without_error(candidates):
    result = RerankerAgent().execute(make_state(candidates))
    assert result.ok
    assert result.output == {"ranked_evidence": []}
    assert "Insufficient candidates" in result.decision_summary


@pytest.mark.parametrize("candidates", ["not a list", 42, {"a": 1}])
def test_non_list_candidates_produce_an_error_result(candidates):
    result = RerankerAgent().execute(make_state(candidates))
    assert not result.ok
    assert "candidates" in result.error


def test_invalid_items_are_skipped_not_fatal():
    junk = [
        None,
        "string",
        {"chunk_id": "x", "text": "thesis deadline"},
        chunk("blank", "   "),
        chunk("", "thesis deadline masters students"),
        chunk("none_text", None),  # type: ignore[arg-type]
        DEADLINE,
    ]
    result = RerankerAgent().execute(make_state(junk))
    assert result.ok
    assert ranked_ids(result) == ["deadline"]
    assert "skipped 6" in result.decision_summary


def test_only_invalid_items_gives_insufficient_candidates():
    result = RerankerAgent().execute(make_state([None, "x"]))
    assert result.ok and result.output == {"ranked_evidence": []}
    assert "0 usable of 2" in result.decision_summary


def test_nothing_relevant_gives_insufficient_candidates():
    result = RerankerAgent().execute(make_state([CAFETERIA, LIBRARY], question="quantum chromodynamics lattice"))
    assert result.ok and result.output["ranked_evidence"] == []
    assert "Insufficient candidates" in result.decision_summary


def test_retriever_score_alone_cannot_promote_an_irrelevant_chunk():
    strong_prior = chunk("cafe", CAFETERIA.text, score=1.0)
    weak_prior = chunk("lib", LIBRARY.text, score=0.0)
    result = RerankerAgent().execute(make_state([strong_prior, weak_prior], question="quantum chromodynamics lattice"))
    assert result.output["ranked_evidence"] == []


@pytest.mark.parametrize("question", ["", "   ", "the of and"])
def test_unusable_question_falls_back_to_retriever_order_with_original_scores(question):
    result = RerankerAgent(top_k=2).execute(make_state([LIBRARY, CAFETERIA, DEADLINE], question=question))
    assert result.ok
    assert [(c.chunk_id, c.score) for c in result.output["ranked_evidence"]] == [("cafe", 0.55), ("library", 0.45)]
    assert "retriever score only" in result.decision_summary


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf"), "0.5", None, True])
def test_garbage_retriever_scores_do_not_crash(bad_score):
    broken = chunk("deadline", DEADLINE.text)
    broken.score = bad_score  # type: ignore[assignment]
    result = RerankerAgent().execute(make_state([broken, DEFENSE]))
    assert result.ok
    assert ranked_ids(result)[0] == "deadline"
    assert all(math.isfinite(c.score) for c in result.output["ranked_evidence"])


def test_invalid_subquestions_and_resolved_question_are_ignored():
    state = make_state([DEADLINE], subquestions=[None, 5, "", "   "], resolved_question=123)  # type: ignore[list-item,arg-type]
    result = RerankerAgent().execute(state)
    assert result.ok and ranked_ids(result) == ["deadline"]


def test_very_long_chunk_is_scored_quickly():
    huge = chunk("huge", "thesis deadline " + "filler " * 300_000)
    start = time.perf_counter()
    result = RerankerAgent().execute(make_state([huge, DEADLINE]))
    assert result.ok
    assert time.perf_counter() - start < 5.0


# ---- Optional semantic scorer ----

class FakeScorer:
    def __init__(self, values=None, error: Exception | None = None):
        self.values, self.error, self.calls = values, error, []

    def score(self, question, texts):
        self.calls.append((question, list(texts)))
        if self.error:
            raise self.error
        return self.values(texts) if callable(self.values) else self.values


def test_scorer_can_rescue_a_semantically_relevant_chunk_with_no_word_overlap():
    synonym = chunk("syn", "Automobiles must display a permit in the windshield.")
    other = chunk("oth", "The cafeteria serves lunch daily.")
    question = "Do cars need a parking sticker?"
    without = RerankerAgent().execute(make_state([synonym, other], question=question))
    scorer = FakeScorer(lambda texts: [1.0 if "Automobiles" in t else 0.0 for t in texts])
    with_scorer = RerankerAgent(scorer=scorer).execute(make_state([synonym, other], question=question))
    assert "syn" not in ranked_ids(without)
    assert ranked_ids(with_scorer)[0] == "syn"
    assert "lexical+scorer" in with_scorer.decision_summary
    assert scorer.calls[0][0] == question


@pytest.mark.parametrize(
    "scorer",
    [FakeScorer(error=RuntimeError("model down")), FakeScorer(values=[0.9]), FakeScorer(values="oops"), FakeScorer(values=None)],
)
def test_broken_scorer_falls_back_to_lexical_ranking(scorer):
    baseline = RerankerAgent().execute(make_state([DEADLINE, DEFENSE]))
    result = RerankerAgent(scorer=scorer).execute(make_state([DEADLINE, DEFENSE]))
    assert result.ok
    assert result.output["ranked_evidence"] == baseline.output["ranked_evidence"]
    assert "lexical+scorer" not in result.decision_summary


def test_out_of_range_and_non_numeric_scorer_values_are_clamped():
    scorer = FakeScorer(values=[5.0, float("nan")])
    result = RerankerAgent(scorer=scorer).execute(make_state([DEADLINE, DEFENSE]))
    assert result.ok and all(0.0 <= c.score <= 1.0 for c in result.output["ranked_evidence"])


# ---- Constructor validation ----

@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": -1}, {"top_k": 2.5}, {"top_k": True}, {"min_score": 1.5}, {"relative_cutoff": -0.1}, {"duplicate_threshold": 2}])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        RerankerAgent(**kwargs)


# ---- Pure helpers ----

def test_stem_and_content_tokens():
    assert stem("deadlines") == stem("deadline")
    assert stem("required") == stem("require") == stem("requiring")
    assert stem("policies") == stem("policy")
    assert stem("classes") == stem("class")
    assert stem("thesis") == "thesis"
    assert stem("is") == "is" and stem("bus") == "bus"
    assert content_tokens("What is the Thesis Deadlines?") == [stem("thesis"), stem("deadline")]


def test_dice_similarity_bounds():
    assert dice_similarity("thesis", "thesis") == 1.0
    assert dice_similarity("thesis", "thesiss") > 0.8
    assert dice_similarity("thesis", "cafeteria") < 0.3


def test_safe_float():
    assert safe_float(3) == 3.0 and safe_float(0.5) == 0.5
    assert all(safe_float(v) == 0.0 for v in (float("nan"), float("inf"), "1", None, True))
    assert safe_float(None, default=-1.0) == -1.0


def test_build_idf_rewards_rare_terms_and_stays_positive():
    idf = build_idf([{"a", "b"}, {"a"}, {"a"}])
    assert idf["b"] > idf["a"] > 0


def test_normalize_prior():
    assert normalize_prior([1.0, 2.0, 3.0]) == [0.0, 0.5, 1.0]
    assert normalize_prior([0.4, 0.4]) == [0.0, 0.0]


def test_apply_prior_is_a_gated_bonus():
    assert apply_prior(0.0, 1.0) == 0.0
    assert apply_prior(0.5, 0.0) == 0.5 and apply_prior(0.5, None) == 0.5
    assert 0.5 < apply_prior(0.5, 1.0) <= 1.0
    assert apply_prior(0.05, 1.0) - 0.05 < apply_prior(0.5, 1.0) - 0.5


def test_combine_features_skips_inapplicable_features():
    assert combine_features({"bm25": 1.0, "coverage": 1.0, "phrase": None, "name": None}) == pytest.approx(1.0)
    assert combine_features({"bm25": None, "coverage": None, "phrase": None, "name": None}) == 0.0


def test_is_valid_chunk_and_jaccard():
    assert is_valid_chunk(DEADLINE)
    assert not any(is_valid_chunk(x) for x in (None, {}, chunk("", "t"), chunk("i", " ")))
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0 and jaccard(set(), {"a"}) == 0.0
