## Eval results

### lease_extractor (heuristic)

| metric | value | gate | |
|---|---|---|---|
| cases | 100 |  |  |
| field_accuracy | 0.843 | >= 0.82 | pass |
| field_accuracy_seen_formats | 1.000 |  |  |
| field_accuracy_held_out_formats | 0.439 |  |  |
| citation_validity | 1.000 | >= 0.98 | pass |
| fabricated_evidence_rate | 0.000 | <= 0.01 | pass |
| adversarial_fabrication_rate | 0.000 |  |  |
| address_match_accuracy | 0.860 | >= 0.84 | pass |
| escalation_rate | 0.250 |  |  |
| silent_error_rate | 0.000 | <= 0.02 | pass |
| cost_per_job_usd | 0.000 |  |  |
| p95_latency_s | 0.034 |  |  |
| accuracy_amended | 1.000 |  |  |
| accuracy_email | 1.000 |  |  |
| accuracy_formal | 1.000 |  |  |
| accuracy_loi | 0.021 |  |  |
| accuracy_monthly | 1.000 |  |  |
| accuracy_scanned | 0.857 |  |  |
| accuracy_term_sheet | 1.000 |  |  |

### ownership_researcher (heuristic)

| metric | value | gate | |
|---|---|---|---|
| cases | 60 |  |  |
| final_parent_accuracy | 1.000 | >= 0.95 | pass |
| ownership_chain_accuracy | 1.000 | >= 0.95 | pass |
| conflict_escalation_recall | 1.000 | >= 1.0 | pass |
| unsupported_hop_rate | 0.000 | <= 0.0 | pass |
| escalation_rate | 0.067 |  |  |
| cost_per_job_usd | 0.000 |  |  |
| p95_latency_s | 0.029 |  |  |

### data_quality (heuristic)

| metric | value | gate | |
|---|---|---|---|
| rows_scanned | 512 |  |  |
| injected_errors | 60 |  |  |
| findings | 60 |  |  |
| error_detection_precision | 1.000 | >= 0.9 | pass |
| error_detection_recall | 1.000 | >= 0.8 | pass |
| fixes_proposed | 48 |  |  |
| batch_latency_s | 0.169 |  |  |
| cost_per_job_usd | 0.000 |  |  |
| bbl_mismatch_precision | 1.000 |  |  |
| bbl_mismatch_recall | 1.000 |  |  |
| duplicate_precision | 1.000 |  |  |
| duplicate_recall | 1.000 |  |  |
| rent_10x_precision | 1.000 |  |  |
| rent_10x_recall | 1.000 |  |  |
| sf_exceeds_building_precision | 1.000 |  |  |
| sf_exceeds_building_recall | 1.000 |  |  |
| swapped_dates_precision | 1.000 |  |  |
| swapped_dates_recall | 1.000 |  |  |

### rag (heuristic)

| metric | value | gate | |
|---|---|---|---|
| questions | 50 |  |  |
| recall_at_5_keyword | 0.820 |  |  |
| mrr_keyword | 0.528 |  |  |
| recall_at_5_vector | 0.360 |  |  |
| mrr_vector | 0.296 |  |  |
| recall_at_5_hybrid | 0.520 |  |  |
| mrr_hybrid | 0.358 |  |  |
| recall_at_5_hybrid_rerank | 0.760 | >= 0.74 | pass |
| mrr_hybrid_rerank | 0.693 | >= 0.65 | pass |
