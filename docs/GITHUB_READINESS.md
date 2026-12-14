# GitHub readiness for v0.2.1

The Phase 2.1 source is prepared for review. The workspace has no Git metadata. Git evaluated the ignore rules and candidate file list using temporary metadata outside the working directory.

## Proposed first commit

- `backend/`, `scripts/`, and `tests/`, including model adapters, setup, benchmark tools, and the offline test suite.
- `README.md`, `CHANGELOG.md`, `VERSION`, `requirements.txt`, `.env.example`, and `.gitignore`.
- The four phase reports, third-party notices, this readiness report, and the attributed `test_images/phase2_1_manifest.json` metadata.
- Directory placeholders in `frontend/`, `checkpoints/`, and `outputs/`.

## Local-only files

The ignore rules cover virtual environments, tool caches, model weights and Hugging Face caches, private images, recordings, screenshots, generated outputs, local databases, credentials, and private configuration. The local test image and existing benchmark and webcam outputs were preserved. Cleanup removed 35 project bytecode files and seven empty source cache directories.

## Verification

- The candidate text scan found zero matches for common provider tokens, private key blocks, authorization material, credential assignments, credential-bearing URLs, or personal filesystem paths. Excluded output logs and JSON retained local paths. This was a pattern-based source scan. The workspace has no Git history to examine.
- Git matched every ignore probe and retained the public configuration and evaluation templates. The candidate files occupy about **0.22 MiB** before Git compression. The complete workspace is about **7.86 GiB**, including local dependencies and model caches.
- All **34 tests passed offline**, including the cached CLIP integration test. All **27 dependency pins** matched the installed environment and `pip check` passed.
- Windows CUDA setup passed from outside the project directory with the existing environment. The checkpoint command verified the cached Grounding DINO snapshot, smoke-test photo, and optional CLIP checkpoint offline. Previous phase reports document the original downloads. This review did not reinstall a separate clean CPU-only environment.

## Before publication

The project owner still needs to select a source license if the release should grant open-source reuse rights. [Third-party notices](THIRD_PARTY_NOTICES.md) document upstream terms. Repository initialization, the initial commit, a remote, and the release tag await the owner’s approval.

Suggested commit message

```text
chore: prepare VisionSearch AI v0.2.1 for public release
```
