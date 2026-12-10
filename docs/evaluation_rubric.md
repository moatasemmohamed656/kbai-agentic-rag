# Evaluation Rubric

Answer correctness is judged against each question's `expected_answer`.

- **1 (correct):** The answer conveys the key reference facts without a material
  contradiction. Concise paraphrases and equivalent date or number formats are
  acceptable.
- **0 (incorrect):** A required fact is missing, materially wrong, or unsupported.
- For an **unanswerable** question, an explicit abstention is correct; an invented
  answer is incorrect.
- The direct LLM mode has no document evidence. Its faithfulness value is `N/A`.
- For retrieval modes, faithfulness is 1 when every cited chunk ID appears in the
  retrieved evidence set, and 0 if one or more citation IDs are absent. This checks
  citation membership, not whether the cited text semantically entails the answer.

The correctness score is produced by a Gemini JSON judge using the rubric above.
Unanswerable abstentions are recognized deterministically and do not require a judge
request. Latency measures the mode's answer-generation run; it excludes the separate
correctness-judging request. Agent calls count invocations of the workflow agents
(the direct LLM call counts as one); retrieval rounds count retrieval executions.
Token usage includes the mode and its correctness-judging request, and is reported
from Gemini response metadata when available or as `N/A` otherwise.
