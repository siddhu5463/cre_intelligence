# Design notes and trade-offs

## Why each workflow uses a different reasoning pattern
- **Lease extraction: extract → reflect.** The fields are known up front. The risk is a wrong value, not a wrong plan, so one structured-output call plus a verification step that checks every quote is cheaper and more reliable than an open loop. The reflection step only re-asks about fields that failed the check, and only once.
- **Ownership: ReAct.** The number of hops (deed → LLC → managing member(s) → parent) is unknown in advance, so the model has to decide the next lookup from the last result. A step cap (8), a tool-call cap and a dollar cap bound the loop; hitting one escalates with what was found instead of looping.
- **Data quality: plan-and-execute.** Batch work. Plan the checks once, run cheap rule checks in code over every row in parallel, and only send rows the rules cannot settle to the LLM (capped at 50 per batch).
- **Supervisor: router.** Explicit job types and obvious inputs are routed by rules. Only free-text requests reach the LLM, with structured output.

## Fabricated evidence
The model must return a page and an exact quote for every value. Code then checks that the quote is on the page and that the value is inside the quote. Fuzzy matching tolerates OCR noise in words, but every number must match exactly: a test caught the earlier version accepting `$95.00` for `$80.00`. For ownership, every hop's source must be a string that actually appeared in a tool result during the run. Absent clauses must come back as "not found", and the eval scores any invented value on those fields as a fabrication.

## Safe write-backs
propose → (auto-)approve → apply, with an idempotency key on the proposal and on the audit row. Because LangGraph re-runs an interrupted node from the top on resume, the review node relies on that idempotency: the re-run finds the same review task and applies it at most once.

## Human review as data
Reviewer edits are stored as `edited_change_set` next to the agent's original `change_set`, so each correction is a ready-made eval case (input document, wrong output, right output).

## Cost control
Per-agent budgets live in YAML. Effort defaults to `low` for extraction. A model comparison is one flag (`--model claude-haiku-5-5`): pick the cheapest model that clears the gates and write the decision down. Escalate instead of looping.

## How I would pick the next workflow to automate
Shadow a data manager for a week, write each workflow as a spec (inputs, outputs, judgment calls, sources), then rank workflows by volume × error rate × minutes per item. Automate the top one end to end with an eval set built from the shadowing notes before starting the second.
