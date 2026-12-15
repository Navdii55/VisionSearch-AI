# VisionSearch AI Phase 3.1

Phase 3.1 keeps the Windows webcam capture worker, bounded frame history and single GPU inference worker. The main preview now projects the latest reliable SAM mask to the frame it displays. `I` or `--mask-inset` shows the original SAM result on its source frame. Screenshots save the aligned frame and its masks when available, or the exact SAM source frame when alignment is unavailable. JSON records both the SAM and exported frame sequences.

Flow uses the existing batched forward/backward Lucas–Kanade checks. It carries the original bitmap with accumulated subpixel motion and clips it at the frame edge. An expired SAM result, a broken flow path or excessive clipping hides the affected overlay until fresh evidence is available. Previous object IDs still require a compatible category and unambiguous spatial evidence at reacquisition. DINO refreshes when the SAM window expires or reaches its time limit, or on the next worker step after SAM reports a missing mask. A refresh uses one SAM seed pass. Empty detections retry at most once per second under the default profile.

## Precision and memory

Measured on the RTX 2050 with 4,096 MiB VRAM using the existing Python 3.12.10, PyTorch 2.8.0+cu126 and pinned Grounding DINO Tiny and SAM 2.1 Tiny caches. Each run detected two or three objects in the cached 640 × 480 COCO fixture and ran one SAM seed plus seven temporal steps on translated frames. DINO used 640/1024 resize limits. DINO stayed resident during SAM timing. CLIP was disabled.

| Objects | Precision | Median warmed DINO end-to-end | SAM median / P95 | Peak CUDA allocated / reserved |
| --- | --- | ---: | ---: | ---: |
| 2 | FP32 | 603 ms | 786 / 1,075 ms | 1,367 / 1,588 MiB |
| 2 | FP16 autocast | 613 ms | 375 / 472 ms | 1,626 / 1,734 MiB |
| 3 | FP32 | 621 ms | 1,189 / 1,660 ms | 1,367 / 1,588 MiB |
| 3 | FP16 autocast | 584 ms | 529 / 675 ms | 1,626 / 1,734 MiB |

Matched DINO labels agreed in both runs. Minimum DINO box IoU was **0.9991** and minimum SAM mask IoU was **0.9895** against FP32. This measures agreement on one fixture. DINO end-to-end latency varied between runs, so the experiment establishes a SAM speedup only. The cold two-object FP16 DINO call took 60.38 seconds in that run and is excluded from warmed timings. The other cold DINO calls in the precision matrix took 2.16–3.51 seconds.

CUDA webcam launches with `--segment` select FP16 autocast for both models unless precision is supplied explicitly. Warmup runs on the inference worker while camera capture and preview continue. Warmup consumes startup time and keeps cold model calls out of the published inference loop. CPU fallback keeps FP32, and detection-only launches keep their previous DINO precision defaults. The memory figures come from the PyTorch allocator for this process. No new weights or dependencies were required.

## Live replay methodology

The replay uses the same COCO fixture encoded at 640 × 480 and 24 FPS with horizontal motion. Each profile was measured for eight seconds after the workers recorded two DINO completions and a SAM propagation. DINO inference, SAM updates, and unique camera frames with successful optical flow are counted separately. Headless render FPS measures completed preview canvases. The operator separately completed a successful physical webcam test for v0.3.0. The table reports replay timing.

Mask publication age measures the time from capture of the SAM source frame to publication. The rendered frame age measures the freshness of the camera frame that receives the mask. The visible SAM evidence age measures how old the model’s source frame was when that mask appeared in a rendered frame. Flow updates the overlay geometry while that underlying evidence continues aging.

| Active objects | Capture / headless render FPS | DINO / SAM / flow FPS | SAM publication age, median / P95 | Aligned frame age, median / P95 | Visible SAM evidence age, median / P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 21.33 / 20.84 | 0.37 / 1.87 / 20.84 | 359 / 859 ms | 31 / 62 ms | 719 / 1,188 ms |
| 3 | 21.41 / 20.42 | 0.25 / 1.87 / 20.42 | 469 / 860 ms | 32 / 63 ms | 813 / 1,297 ms |

All 167 measured two-object renders and all 164 three-object renders showed the expected number of masks. The same IDs remained visible through each sampled window. Both configurations peaked at approximately **1,850 MiB allocated and 2,126 MiB reserved**. The detection-only control rendered at 19.88 FPS and completed 1.50 DINO calls/s in both runs. Both modes released their workers without errors.

In the two- and three-object runs, the SAM warmup took 2.66 s and 0.94 s, and the DINO warm pass took 0.70 s and 0.67 s. The detection-only control had already exercised DINO before each warm pass. The aligned exports used camera frame 305 with SAM source 294 and camera frame 291 with SAM source 271. The local logs and exports are in `outputs/phase3_1_final_2` and `outputs/phase3_1_final_3`.

The public fixture translates the whole scene horizontally. Segmentation accuracy across fast independent motion, scale changes, crossings and heavy occlusion still needs broader evaluation. Long-session stability remains unverified.

## Reproduction

From the project root with the existing virtual environment and model cache:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$python = '.\.venv\Scripts\python.exe'
$fixture = (Get-ChildItem checkpoints -Recurse -Filter coco_sample.png | Select-Object -First 1).FullName
foreach ($n in 2,3) {
    $fp32 = "outputs/phase3_1_sam_${n}.json"
    & $python -m scripts.benchmark_sam2 --image $fixture --output $fp32 --dino --video --objects $n --frames 8 --history 8
    & $python -m scripts.benchmark_sam2 --image $fixture --output $fp32 --dino --video --objects $n --frames 8 --history 8 --precision amp-fp16 --dino-precision amp-fp16 --compare-fp32
    & $python -m scripts.benchmark_phase3_live --image $fixture --output-dir "outputs/phase3_1_final_$n" --objects $n --seconds 8
}
& $python -m unittest discover -v
```

The full offline regression suite passed **45 tests** in **99.7 seconds**. Targeted checks cover real LK translation on a textured fixture, suppression after occlusion or expiry, stable identity across a reseed, a single SAM pass per worker frame, and pixel-exact masks in aligned screenshots. The existing CPU, CUDA, query-generation, fallback and worker-cleanup tests also passed.

## Manual VS Code webcam check

Open a VS Code PowerShell terminal at the project root. Run the commands one at a time and close each window with `Q` before the next launch. Use the appropriate camera index. Keep two matching objects in the first scene and introduce a third for the balanced profile.

```powershell
.\.venv\Scripts\python.exe -m scripts.detect_webcam --camera 0 --width 1280 --height 720 --camera-fps 30 --query "Find a mobile phone, a water bottle and a laptop" --device cuda --preset balanced --segment --tracking --offline
.\.venv\Scripts\python.exe -m scripts.detect_webcam --camera 0 --width 1280 --height 720 --camera-fps 30 --query "Find a mobile phone, a water bottle and a laptop" --device cuda --preset balanced --segment --segment-profile balanced --tracking --offline
.\.venv\Scripts\python.exe -m scripts.detect_webcam --camera 0 --width 1280 --height 720 --camera-fps 30 --query "Find a mobile phone, a water bottle and a laptop" --device cuda --preset balanced --segment --segment-profile balanced --tracking --precision fp32 --sam-precision fp32 --offline
.\.venv\Scripts\python.exe -m scripts.detect_webcam --camera 0 --query "Find a mobile phone" --device cuda --preset balanced --offline
```

Move and briefly occlude an object. Check that its main-feed mask follows supported motion and disappears when alignment is lost. Toggle the inset with `I`, change the query with `N` and Enter, and save a screenshot with `S`. Compare its `capture_sequence`, `segmentation.sam_frame_sequence`, `segmentation.flow_projected` and binary masks. After `Q`, check the session report for peak memory and worker shutdown status. Use the same scene for both precision runs.
