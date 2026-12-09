# Project progress against the proposal

Assessment: 7 December 2026. Sources are the original [proposal](EECE568_Proposal.pdf), current notebook, completed history-study records, and the supplied **Rubric for Project - 2026**. The main research question has been evaluated. The planned controlled ablation evaluations are complete; simulation videos were added on 9 December 2026. The study is not the full factorial of every factor combination. A single percentage would obscure that distinction.

**Latest status (8 December 2026):** the controlled proposal study is complete: **270 trained checkpoints and 13,500 matched simulator evaluations**, plus the completed **270-case / 27,000-step** compounding-error diagnostic. All results are incorporated into the editable report. Simulation videos are in [doc/videos](videos), rendered from saved trajectories. See [the final findings](PushT_Final_Evaluation_Findings.md).

## Proposal commitments

| Proposal item | Status | Evidence or remaining work |
|---|---|---|
| Use public PushT demonstrations: 206 episodes, 25,650 frames, 10 Hz | Complete | Pinned `lerobot/pusht_keypoints` revision `ace8c161a68bc025c21a5f29f85b86a9a2c5e64b`; dataset validation in the notebook. |
| Confirm the 16 environment-state values | Complete | Eight ordered 2D block landmarks, plus two pusher-position inputs. Simulator/replay checks are documented in the expert audit. |
| Inspect data quality and terminal rows | Substantially complete | Validation and expert-replay audit performed. Final recorded actions are retained; only unrecorded future actions are masked. Some replay mismatches and exact historical conversion provenance remain unresolved. |
| Train-only normalization, episode-safe windows, repeat first frame | Complete | Shared dataset pipeline and validation checks; no split leakage from normalization. |
| Five episode folds, internal validation, three seeds | Complete for the controlled design | 18 model/setting conditions, 15 checkpoints each: 270 trained models. |
| Compare MLP, LSTM and small Transformer below one million parameters | Complete | All three trained with the common repaired BC pipeline; 35,972–76,996 parameters. They are not exactly parameter matched. |
| Primary question: longer history versus current-state MLP | Complete for k=1,2,4,8 | LSTM has the strongest consistent gains; MLP and Transformer success is non-monotonic. |
| Held-out action prediction error | Complete | All 270 models have offline metrics; compare H settings by first-action MSE, not unlike chunk averages. |
| Simulator overlap and success on 50 random starts | Complete | 13,500 evaluations; exact expected grid verified with no missing/duplicate pairs. Fifty unique starts are shared across conditions. |
| History ablation k=1,2,4,8 | Complete | All three architectures evaluated at all four histories, with H=8/dropout=0.1 fixed. |
| Prediction-horizon ablation H=1 versus H=8 | Complete at k=4/dropout=0.1 | Matched H=1 control and H=8 reference evaluated with one action executed per replan. |
| Dropout on versus off | Complete at k=4/H=8 | Dropout=0 and dropout=0.1 evaluated; effects differ by architecture. |
| Compounding error against rollout horizon | Complete | 270 held-out diagnostic cases and 27,000 steps. TF/free command errors, keypoint path drift and replay calibration are incorporated into the report. Does not establish a quadratic law. |
| Simulation videos | Complete | Rendered from saved trajectories by `doc/report/build_videos.py`: a success, a stall and all twelve history settings from one start. See [doc/videos](videos). |
| Share code and reproducible outputs | Substantially complete locally | Notebook, local shortcuts, checkpoint hashes, protocols, caches and CSVs exist in the repository. Public delivery/submission and final author review remain to be done. |

## What changed from the proposal

The proposal specified deterministic regression with MSE and weight decay. The final common pipeline instead uses a four-component Gaussian mixture over eight-action chunks, masked negative log likelihood, relative block/action coordinates, and coherent training jitter. Point-action MSE is still reported on held-out demonstrations. These are methodological changes to explain explicitly, not completed regression ablations. All six current conditions share the changes, allowing a controlled history comparison within that pipeline. The earlier original-versus-repaired experiment changes multiple factors together and cannot assign improvement to one factor.

No reinforcement learning, TD update, learned dynamics model, or block-to-goal training loss has been implemented. Future-keypoint losses discussed in conversation belong in future work.

## Current main result

The [final evaluation findings](PushT_Final_Evaluation_Findings.md) contain all 18 model/setting outcomes. LSTM k=8 has the highest observed success mean, **11.87% ± 3.21 pp (89/750)**, versus MLP k=1 at **0.93% ± 0.83 pp (7/750)**. Its paired gain is **10.93 ± 3.06 pp** versus that baseline, positive in all three seed averages. The gain over LSTM k=4 is only **1.60 ± 5.56 pp**, with k=8 lower in two seeds. Do not describe k=8 as conclusively better than k=4.

The design varies history over 1/2/4/8 and tests H/dropout controls at k=4. It is not the full 720-model factorial and does not estimate all interactions. This implements the agreed controlled comparison scope; it does not claim exhaustive factor combinations. Absolute success remains low. No further training or evaluation is needed to produce the current report; new generalization tests are future work.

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

## Remaining submission work

1. Review the final report, interpretations, citations, AI-assistance statement, author order and group number.
2. Verify the PDF and Overleaf package are the versions containing all 13,500 simulator evaluations and the diagnostic.
3. Submit or share the code/report as required by the course. No further planned experiment is pending.

The report and its editable sources are in [report](report/README.md). No extra training is needed to use the current report draft.
