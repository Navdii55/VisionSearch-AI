# VisionSearch AI Phase 4

**v0.4.0 · `phase-4-intelligent-search`**

Phase 4 adds rule-based intelligent search to the existing image CLI and asynchronous webcam pipeline. Grounding DINO detects target and reference categories. Optional SAM 2.1 masks supply foreground pixels and apparent areas. The inference worker estimates colours with OpenCV HSV when it publishes a result. The preview reuses those estimates and checks spatial conditions against the displayed tracked geometry. Screenshots retain the geometry sequence, colour evidence sequence and binary masks.

The existing `--clip-device cpu` and `--clip-device cuda` flags enable local CLIP. Intelligent queries verify up to eight low-score candidates in commonly confused categories on detector updates only. Examples include phone versus remote control, bottle versus cup or jar, and laptop versus monitor. The original simple-query path keeps its existing detection and optional verification behaviour.

## Supported queries

| Condition | Examples |
| --- | --- |
| Category | `Find a mobile phone` |
| Colour | `Find the black mobile phone`, `Find all blue water bottles`, `Find a black and white cat` |
| Direction and distance in the image | `Find the phone to the left of the bottle`, `Find the bottle beside the laptop`. Also supports `right of`, `above`, `below`, and `near`. |
| Two references and overlap | `Find the bottle between two laptops`, `Find the phone inside the case`, `Find the phone overlapping the case` |
| Count and exclusion | `How many blue bottles are visible?`, `Find all bottles except the red one` |
| Apparent size | `Find the largest bottle`, `Find the smallest visible phone`, `Find the phone smaller than the laptop`. Also supports `larger than`. |
| Combined | `Find the black phone beside the white laptop`. Colour and exclusion can be combined with one spatial comparison or a size selection. |

Supported colours are black, white, grey, red, blue, green, yellow, orange, brown, purple, and pink. Each evaluated object carries its ID, category, detector score, estimated colours, apparent area and evidence source. The JSON includes matched and uncertain conditions, reference IDs, and the confirmed match count. Main-feed overlays use green for matches and blue for references. Advanced webcam searches without a tracker use an inset aligned to the detector frame.

Known unsupported conditions such as `behind`, physical measurement units, and chained relationships are reported. A count with an uncertainty notice describes the confirmed subset. An ambiguous reference or near-tied size comparison can leave the search unresolved.

## Validation and performance

The operator successfully completed physical webcam testing for v0.4.0. The performance figures below come from controlled replay and CPU timing runs.

The full offline suite passed **53 tests in 112.8 seconds**. All 45 Phase 3.1 regressions passed. Eight additional tests cover parser compatibility, HSV colours and uncertainty, spatial relationships, missing and ambiguous references, counting, duplicate suppression, size, exclusions, query switching, unsupported conditions, and pixel-exact screenshot exports. The final parser wording fix passed all 11 targeted query and intelligent-search tests.

The prior Phase 3.1 three-object headless baseline used the same 640 × 480, nominal 24 FPS translated COCO fixture, the balanced three-object SAM profile, FP16 autocast, and eight-second measurement windows. Timing includes DINO, SAM, and CPU optical flow on the RTX 2050 with CLIP disabled.

| Profile | Capture FPS | Headless render FPS | DINO FPS | SAM FPS | Flow FPS | Peak CUDA allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 3.1 historical | 21.41 | 20.42 | 0.25 | 1.87 | 20.42 | 1,850 / 2,126 MiB |
| Phase 4 simple-query control | 21.38 | 20.00 | 0.25 | 2.13 | 20.00 | 1,850 / 2,126 MiB |
| Phase 4 spatial query, paired run | 21.25 | 20.25 | 0.25 | 2.13 | 20.25 | 1,849 / 2,126 MiB |
| Phase 4 spatial query, two matches and one reference | 21.00 | 19.25 | 0.25 | 2.00 | 19.25 | 1,850 / 2,126 MiB |

The paired `beside` replay tracked all three masks on 162 rendered frames, and its final export reported zero matches for that relationship. The exported geometry used camera frame 282 and SAM colour evidence from frame 265. A standalone repeat on the completed code measured 19.75 render and flow FPS, 0.25 DINO FPS and 2.13 SAM FPS with the same 2,126 MiB peak reservation. A separate offline static CUDA run of `Find the largest cat` returned one match, comparing two SAM masks of 57,191 and 49,213 pixels.

The `right of` replay rendered two matches and a reference. Its screenshot used frame 315 and SAM colour evidence from frame 297. The same static query without SAM returned two matches with box-based evidence. Both replay workers shut down cleanly.

CPU timings from 300 warm iterations per operation on three fixed regions of the same fixture were 0.104 ms median / 0.205 ms P95 for parsing, 2.497 / 3.440 ms for colour across three masks, and 0.170 / 0.303 ms for spatial filtering and result assembly in the standalone repeat. The regions are a timing fixture. The measured latencies are specific to this laptop and run.

## Files

- Query and filtering: `backend/services/query_processor.py`, `backend/services/intelligent_search.py`, `backend/models/clip/verifier.py`.
- Image and live integration: `backend/services/detection_service.py`, `backend/services/webcam_session.py`, `backend/services/segmentation.py`, `backend/utils/visualization.py`, `backend/utils/webcam_overlay.py`, `scripts/detect_image.py`, `scripts/detect_webcam.py`.
- Validation and release: `tests/test_intelligent_search.py`, `scripts/benchmark_phase3_live.py`, `README.md`, `CHANGELOG.md`, `VERSION`, `docs/PHASE_4_REPORT.md`.

## Limitations

All size, distance, containment and overlap estimates describe a two-dimensional image. Scene perspective, lighting, reflections, occlusion and missed detections affect results. Colour is heuristic, and a central box crop can still include background. With live segmentation enabled, the mask cap and reliable tracking bound the visible evidence. Complex language outside the documented grammar, wider accuracy evaluation and long sessions remain areas for validation.

## VS Code manual checks

Open a PowerShell terminal at the repository root. Choose the local camera index and substitute a local photo containing the desired objects for any image test beyond the cached fixture.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$python = '.\.venv\Scripts\python.exe'
$fixture = (Get-ChildItem checkpoints -Recurse -Filter coco_sample.png | Select-Object -First 1).FullName
& $python -m scripts.detect_image --image $fixture --query "Find the largest cat" --device cuda --segment --offline
& $python -m scripts.detect_image --image $fixture --query "Find the cat right of the remote control" --device cuda --offline
& $python -m scripts.detect_webcam --camera 0 --query "Find the black phone beside the white laptop" --device cuda --preset balanced --segment --segment-profile balanced --tracking --offline
& $python -m scripts.detect_webcam --camera 0 --query "How many blue bottles are visible?" --device cpu --offline
```

Close each webcam session before starting the next. Move the phone across the laptop, remove the reference, and switch to `Find the bottle between two laptops` or `Find all bottles except the red one`. Save a screenshot during motion and compare `capture_sequence`, `intelligent_search.geometry_frame_sequence`, `estimated_color.source_frame_sequence`, and the binary mask. Try `Find the phone behind the laptop` to check the unsupported-condition notice.

| Key | Action |
| --- | --- |
| N, Enter, Esc | Edit, apply, or cancel a query |
| Space, R, S | Pause or resume, clear query, save synchronized screenshot |
| [ / ], - / = | Lower or raise box and text thresholds |
| M, T, X | Toggle segmentation, toggle temporal SAM tracking, reset tracking |
| I, V, , / . | Toggle SAM inset, cycle mask views, change opacity |
| Q, Esc, close window | Exit when query editing is inactive |

Offline checks and replay commands:

```powershell
& $python -m unittest discover -v
& $python -m scripts.benchmark_phase3_live --image $fixture --objects 3 --seconds 8 --output-dir outputs/phase4_replay_control
& $python -m scripts.benchmark_phase3_live --image $fixture --objects 3 --seconds 8 --query "Find the cat beside the remote control" --output-dir outputs/phase4_replay_search
& $python -m scripts.benchmark_phase3_live --image $fixture --objects 3 --seconds 8 --query "Find the cat right of the remote control" --output-dir outputs/phase4_replay_positive
```
