# Project progress against the proposal

Assessment: 7 December 2026. Sources are the original [proposal](EECE568_Proposal.pdf), current notebook, completed history-study records, and the supplied **Rubric for Project - 2026**. The main research question has been evaluated. The full set of matched ablation evaluations is not yet complete; videos are omitted by scope choice. A single percentage would obscure that distinction.

**Latest status:** simulation videos are omitted by your decision. All 270 models in the controlled proposal design are trained. The compounding-error diagnostic is complete (270 cases / 27,000 steps), with [findings documented here](PushT_Compounding_Error_Findings.md). Extended matched simulator evaluations are still in progress and are not included as finished report results.

## Proposal commitments

| Proposal item | Status | Evidence or remaining work |
|---|---|---|
| Use public PushT demonstrations: 206 episodes, 25,650 frames, 10 Hz | Complete | Pinned `lerobot/pusht_keypoints` revision `ace8c161a68bc025c21a5f29f85b86a9a2c5e64b`; dataset validation in the notebook. |
| Confirm the 16 environment-state values | Complete | Eight ordered 2D block landmarks, plus two pusher-position inputs. Simulator/replay checks are documented in the expert audit. |
| Inspect data quality and terminal rows | Substantially complete | Validation and expert-replay audit performed. Final recorded actions are retained; only unrecorded future actions are masked. Some replay mismatches and exact historical conversion provenance remain unresolved. |
| Train-only normalization, episode-safe windows, repeat first frame | Complete | Shared dataset pipeline and validation checks; no split leakage from normalization. |
| Five episode folds, internal validation, three seeds | Complete for the current grid | Six model/history conditions, each with 15 checkpoints: 90 completed models. Folds have 147–148 training, 17 validation and 41–42 test episodes. |
| Compare MLP, LSTM and small Transformer below one million parameters | Complete | All three trained with the common repaired BC pipeline; 35,972–76,996 parameters. They are not exactly parameter matched. |
| Primary question: longer history versus current-state MLP | Complete for k=1 versus k=4 | Includes each architecture at both histories, including own-architecture controls. LSTM provides the most consistent positive success contrast. |
| Held-out action prediction error | Complete for the current H=8 grid | Chunk MSE and first-action MSE saved for all 90 models. First-action MSE from an H=8 model is **not** the same as training an H=1 control. |
| Simulator overlap and success on 50 random starts | Complete, exceeding the original count across checkpoints | All 90 models evaluated on the same starts 60000–60049: 4,500 unique model/fold/seed/start rows; no missing or duplicate rows. There are 50 unique initial states, not 4,500 independent initial states. |
| History ablation k=1,2,4,8 | Training complete; extended evaluation pending | All four histories trained; k=1/4 task results complete, k=2/8 matched task outcomes not yet incorporated into the report. |
| Prediction-horizon ablation H=1 versus H=8 | Training complete; controlled evaluation pending | The matched H=1 condition at k=4/dropout=0.1 is trained. Historical H=1 outcomes remain a confounded earlier comparison. |
| Dropout on versus off | Training complete; controlled evaluation pending | All dropout-off models at k=4/H=8 are trained; matched simulator outcomes are still being evaluated. |
| Compounding error against rollout horizon | Complete | 270 held-out diagnostic cases and 27,000 steps. TF/free command errors, keypoint path drift and replay calibration are incorporated into the report. Does not establish a quadratic law. |
| Simulation videos | Omitted by scope decision | Not scheduled, as requested on 7 December 2026. |
| Share code and reproducible outputs | Substantially complete locally | Notebook, local shortcuts, checkpoint hashes, protocols, caches and CSVs exist in the repository. Public delivery/submission and final author review remain to be done. |

## What changed from the proposal

The proposal specified deterministic regression with MSE and weight decay. The final common pipeline instead uses a four-component Gaussian mixture over eight-action chunks, masked negative log likelihood, relative block/action coordinates, and coherent training jitter. Point-action MSE is still reported on held-out demonstrations. These are methodological changes to explain explicitly, not completed regression ablations. All six current conditions share the changes, allowing a controlled history comparison within that pipeline. The earlier original-versus-repaired experiment changes multiple factors together and cannot assign improvement to one factor.

No reinforcement learning, TD update, learned dynamics model, or block-to-goal training loss has been implemented. Future-keypoint losses discussed in conversation belong in future work.

## Current main result

| Policy | k | Successes / 750 | Success mean ± seed SD | Mean final coverage |
|---|---:|---:|---:|---:|
| MLP | 1 | 7 | 0.93% ± 0.83 pp | 19.08% |
| MLP | 4 | 4 | 0.53% ± 0.23 pp | 27.59% |
| LSTM | 1 | 9 | 1.20% ± 0.40 pp | 17.64% |
| LSTM | 4 | 77 | 10.27% ± 3.21 pp | 55.54% |
| Transformer | 1 | 21 | 2.80% ± 3.02 pp | 27.63% |
| Transformer | 4 | 47 | 6.27% ± 3.63 pp | 41.96% |

Aggregate starts per checkpoint, then folds within training seed, then mean/sample SD across three seeds. Paired LSTM history gain is +9.07 ± 3.06 percentage points versus its own k=1, positive for all three seed averages. The Transformer's own-history gain is +3.47 ± 6.47 points, negative for one seed. These are descriptive results, not a significance test. Absolute task success remains low.

## Rubric mapping

The supplied rubric requires numbered sections 1–7, allows up to eight text pages plus two figure pages before references, and excludes the title page from that count. It also gives individual section limits. The generated report uses the exact seven headings and places references after the body.

| Rubric item | Weight | Draft coverage |
|---|---:|---|
| 1. Goal of Report | No separate weight stated | Four-sentence goal with explicit baseline and evaluation question. |
| 2. Previous work done | 10% | Cited BC distribution-shift, recurrent/GMM BC, action-chunking and attention background; within one page. |
| 3. Strategy | 15% | Dataset, common controls, splits, checkpoint selection and matched evaluation; within half a page. |
| 4a. Pseudo-code description | 10% | Seven numbered steps, from validation to seed-level aggregation. |
| 4b. Explanation of method and results | 30% | Implemented representation, architecture diagram, exact loss, quantitative outcomes, paired contrasts and figures. Section 4 is within 4.5 pages including figures. |
| 5. What did not work | 20% | Regression-to-control gap, pilot versus CV, execution ablation, terminal semantics, unsuccessful controls and remaining limitations; within 1.5 pages. |
| 6. Conclusions and Future work | 5% | Bounded conclusion and explicitly unfinished experiments; approximately half a page. |
| Clarity | 10% | Consistent metrics, units, sample sizes, reference list and separation of pilot/development/main evidence. Final author editing still required. |
| 7. References | No separate weight stated | Versioned literature and implementation/data references in editable BibTeX. |

The rubric grades the explanation and analysis; it does not specify a minimum simulator success rate. Low success can be reported honestly and analyzed. This is not a predicted grade.

## Recommended finish order

1. Review the report, author order and group number. Verify interpretations and citation details before submission.
2. Review the completed compounding-error findings and the updated report, including replay calibration and the limitations of clock-aligned drift.
3. Let **Evaluate proposal ablations - one cell** finish. Model training is complete; further training is unnecessary for this planned grid.
4. Incorporate completed new results into the report. The default one-factor-at-a-time design covers each proposed factor but does not estimate all factorial interactions.
5. Use development starts for further tuning. If changing the policy after inspecting the current final results, reserve new starts for the next final evaluation.

The report and its editable sources are in [report](report/README.md). No extra training is needed to use the current report draft.
