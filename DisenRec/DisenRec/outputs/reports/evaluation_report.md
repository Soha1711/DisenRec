# Evaluation Report (Phases 15, 17, 18)

> All numbers below are computed on the held-out TEST split (n=481), never used in any training triplet -- this doubles as the Phase 18 cold-start evaluation.


| Method | Precision@10 | Recall@10 | NDCG@10 | ILD | Genre Coverage | Genre Bias Ratio |
|---|---|---|---|---|---|---|
| exp_full | 0.5015 | 0.5015 | 0.8717 | 0.1675 | 0.7516 | 0.8420 |
| exp_no_grl | 0.4769 | 0.4769 | 0.8666 | 0.1117 | 0.6861 | 0.8765 |
| exp_no_bpr | 0.6060 | 0.6060 | 0.9305 | 0.1776 | 0.7568 | 0.8301 |
| exp_no_recon | 0.4595 | 0.4595 | 0.8456 | 0.1329 | 0.7089 | 0.8593 |
| exp_no_adv | 0.4832 | 0.4832 | 0.8678 | 0.1236 | 0.6881 | 0.8642 |
| exp_full_v2 | 0.3644 | 0.3644 | 0.7524 | 0.2571 | 0.8867 | 0.7430 |
| raw_feature_cosine | 0.7875 | 0.7875 | 0.9602 | 0.1912 | 0.7817 | 0.8304 |
| genre_only | 0.0310 | 0.0310 | 0.1162 | 0.0000 | 0.5000 | 1.0000 |
