# VisionSearch AI Phase 2.1 report

Paths under `outputs/` refer to locally generated artifacts excluded from the public repository.

## What caused the errors

Grounding DINO searches with its requested text tokens. In Transformers 4.57.1, the legacy decoder uses the largest token score for a model query and decodes every token above the text cutoff. For a multi-category prompt, those tokens can come from different phrases. The Phase 2 Python code zipped scores, labels and boxes in the processor’s order, sorted the tuples together, and scaled boxes to the original image dimensions. The audit and regression tests found no index mismatch. The preview applies no horizontal flip. It did apply still-valid boxes to later camera frames, which explains how an old location could remain visible even after query-generation and stale-result checks passed. [Transformers Grounding DINO reference](https://huggingface.co/docs/transformers/v4.57.1/model_doc/grounding-dino)

The reported phone/bottle failure was reproduced on labeled photos with the Phase 2 decoder. A bottle-only query returned a **0.689** water bottle box over the front-facing iPhone. A phone-and-bottle query on the rear-facing phone returned the correct phone and an additional **0.467** water bottle box on its camera detail. These boxes and scores were returned together by the model on a still image. The original webcam incident had no saved frame available for examination.

Phrase-scoped decoding excludes articles and punctuation from the supporting evidence, requires support for every content word, and drops close ties between requested phrases. It retains the original decoded label, box score and model query index separately. Optional synonyms expand only exact category phrases and leave descriptions such as “black backpack” intact. Optional category-aware NMS uses 0.50 IoU when requested and keeps different overlapping categories eligible.

## Labeled accuracy

The evaluation uses ten Creative Commons Attribution Open Images validation photos with source boxes and image-level attribution recorded in the [manifest](../test_images/phase2_1_manifest.json). The selected scenes cover smartphone, water bottle, laptop, person, keyboard, computer mouse, pen and backpack. There are front and rear phone views, an equipment scene with multiple categories, a dimmed phone derivative, a controlled phone-plus-bottle composite with a partial occluder, and negative phone-only and empty scenes. Motion uses a separate controlled translation fixture. No physical webcam frames were used. [Open Images dataset and licensing](https://storage.googleapis.com/openimages/web/download_v6.html)

The 17 image/query cases contain 18 queried-object annotations. A true positive requires the correct category and a unique box match at IoU ≥ 0.50. Label accuracy is computed separately among boxes matched geometrically, even if their labels are wrong. Multiple queries on one photo count as separate cases.

| Configuration | TP | FP | FN | Labels correct among geometric matches | Mean TP IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 2, 640 × 1024 FP32, thresholds 0.40 / 0.30 | 15 | 3 | 3 | 15 / 16 | 0.967 |
| 640 × 1024 FP32, legacy decoding and synonyms, NMS 0.50 | 16 | 6 | 2 | 16 / 17 | 0.957 |
| 640 × 1024 FP32, scoped decoding, synonyms, thresholds 0.40 / 0.40, NMS 0.50 | 16 | 1 | 2 | 16 / 16 | 0.957 |
| 480 × 800 FP16, same scoped settings | 15 | 0 | 3 | 15 / 15 | 0.961 |

On the baseline, the three single-category cases had 3 TP and 0 FP. The 12 multiple-category cases had 12 TP, 2 FP and 3 FN. The two negative cases contributed one FP. This is a small, deliberately selected set, and the single-category examples are easier than the mixed scenes. Synonym expansion alone increased recall and false positives. Combining it with phrase support gave a better balance on this fixture. NMS did not change aggregate results on these photos. The overlapping-category and alias duplicate behavior was exercised in regression tests.

At legacy text threshold 0.30, sweeping box cutoffs 0.40, 0.45, 0.50, 0.55 and 0.60 gave TP/FP/FN counts of **15/3/3**, **14/2/4**, **12/1/6**, **12/1/6** and **12/1/6**. Changing the legacy text cutoff to 0.35 or 0.40 at box 0.40 gave the same counts on this set. The scoped synonym run at 640 with box 0.40 had two FPs at text 0.30 or 0.35 and one at text 0.40. `outputs/phase2_1_accuracy.json` · `outputs/phase2_1_accuracy_fast.json`

## Optional CLIP verification

Windows x64, Python 3.12.10, PyTorch 2.8.0+cu126, and Transformers 4.57.1 loaded the pinned OpenAI ViT-B/32 checkpoint using the existing packages. With approval, the official PyTorch weights were downloaded. That revision publishes a PyTorch weights file, loaded with `weights_only=True`. It uses the exact source-frame crop and scores requested labels against alternatives including background. The classifier rejects a candidate if an alternative wins by a sufficient margin and marks weak or closely scored results uncertain. It never changes the Grounding DINO label. The cosine scores are uncalibrated. [Pinned OpenAI checkpoint](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268)

On seven cases using scoped DINO at 640 FP32 with box 0.45 and text 0.30, verifying on either device retained all eight TPs and eliminated both FPs when counting only verified candidates. For the bottle-only iPhone query, the bottle crop had cosine similarity 0.202 and the competing smartphone prompt scored 0.283. That candidate was rejected, with the original Grounding DINO evidence still available in JSON.

| CLIP device, DINO on CUDA | Median verification | Median combined | Combined peak CUDA allocated / reserved |
| --- | ---: | ---: | ---: |
| CPU | 157 ms | 666 ms | 1,458 / 1,570 MiB |
| CUDA | 29 ms | 521 ms | 2,039 / 2,276 MiB |

Timings include crop preparation and exclude initial model loading. CLIP remains opt-in. The GPU run fit on the 4 GiB RTX 2050, but its peak allocation and the small evaluation subset justify preserving the single-model default. Verification processes one crop at a time, up to eight per AI result. Extra crops are marked uncertain.

## Motion and temporal consistency

Tracking starts at the exact AI frame in a bounded history of 45 grayscale frames with a maximum side of 320 pixels. It uses forward/backward Lucas–Kanade checks, robust displacement, and same-category IoU and motion association. An unrelated label cannot update a confirmed track. Lost tracks have no visible box and can be reacquired until expiry. Query, threshold and pause changes invalidate existing evidence. Tracking measures motion and preserves the AI label. It provides no additional classification evidence. A result older than the retained frame history cannot initialize tracking.

On a 30 FPS controlled translation of the cached photo, the tracker started from a real DINO box with a 0.60 s simulated publication delay. Over 16 measured frames, median box-center error fell from **64.8 px** with a held Phase 2 box to **1.8 px** with optical flow. Median geometric IoU against the translated anchor improved from **0.625 to 0.991**. Requiring two AI updates added **0.50 s** to confirmation in that fixture. Candidates scoring at least 0.65 may bypass the second update. These are controlled motion and confirmation measurements. They do not estimate handheld, fast non-rigid, or occluded tracking accuracy. `outputs/phase2_1_motion.json`

## RTX 2050 performance

The initial paced 1280 × 720 replay sweep measured five profiles at all four minimum start intervals. A tracking/render consumer ran alongside the inference worker with one-update confirmation to isolate scheduling. FPS values below count completed AI calls. Headless renders are recorded separately from native display FPS.

| Profile | 0 s | 0.10 s | 0.25 s | 0.50 s | Peak allocated at 0.10 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 480 × 800 FP32 | 2.20 | 2.39 | 2.60 | 2.00 | 1,136 MiB |
| 480 × 800 FP16 | 3.40 | 3.19 | 3.20 | 1.80 | 1,401 MiB |
| 640 × 1024 FP32 | 1.20 | 1.40 | 1.19 | 1.40 | 1,419 MiB |
| 640 × 1024 FP16 | 1.40 | 1.40 | 1.40 | 1.40 | 1,676 MiB |
| 800 × 1333 FP32 | 1.00 | 1.00 | 1.20 | 1.20 | 1,947 MiB |

For this machine, the responsive starting point is **480 × 800 FP16, 0.10 s, scoped phrase scoring, synonyms, box/text 0.40 / 0.40, NMS 0.50, and tracking**. The corresponding resolution, precision, and interval in the initial sweep measured **26.52 capture FPS**, **26.71 headless renders/s**, **296 ms median detector latency**, and **469 ms median age of displayed AI evidence**. The 0 s setting delivered slightly more AI completions with lower capture/render rates in these short runs. For difficult or distant objects, 640 × 1024 FP32 found one additional TP on the labeled set. `outputs/phase2_1_matrix.json`

A native OpenCV replay run compared the Phase 2 defaults and the complete recommended profile, including the final batched optical-flow updates and two-update confirmation.

| Native replay profile | Capture FPS | Display FPS | AI FPS | Flow FPS |
| --- | ---: | ---: | ---: | ---: |
| Phase 2, 640 FP32 at 0.50 s | 25.70 | 25.70 | 1.37 | — |
| Phase 2.1, 480 FP16 at 0.10 s with tracking | 25.20 | 22.46 | 2.00 | 22.46 |

Capture throughput stayed close to the baseline. Updating and drawing tracks cost about 3.2 display FPS in this replay. A separate OpenCV single-thread trial reduced display to 19.21 FPS, so the existing thread setting was kept. The native comparison process peaked at **1,863 MiB working set**. The synchronized sample saved displayed frame 251 and projected all three boxes to frame 251 from AI source frame 233. `outputs/phase2_1_preview_final/measurement.json` · `outputs/phase2_1_preview_final/screenshots/detection-7x063cm9/annotated.png` · `outputs/phase2_1_preview_final/screenshots/detection-7x063cm9/result.json`

## Validation and limits

All **34 tests** passed offline, including the 24 existing regressions and ten Phase 2.1 tests. New coverage includes score/box/token association, conservative synonyms, duplicate filtering, CLIP rejection and uncertainty, actual cached DINO + CLIP inference, motion and recovery, label stability, temporal confirmation, bounded history, and screenshot export. The native screenshot verified the tracked coordinate frame against its separately recorded AI source. `pip check` and Python compilation passed. `outputs/phase2_1_tests.log`

The evaluation measured a small local sample and a deliberately controlled motion sequence. Synonyms, thresholds, and verification should be tested on new subjects and backgrounds before treating these results as general accuracy. Optical flow can lose tracks under occlusion, strong perspective change, motion blur, or weak texture. A CPU inference result older than the grayscale history can still be used in the original untracked mode. CLIP’s extra model remains optional. For environments with tight VRAM, use CPU verification or omit CLIP.

The native preview comparison and screenshot used replay. Phase 2.1 did not access or record a physical camera. Follow the [VS Code instructions](../README.md#phase-21-accuracy-and-fast-tracking) to repeat the working-phone and water-bottle checks on your webcam. The original Phase 2 launch remains available without the optional flags.

Phase 3 awaits approval.
