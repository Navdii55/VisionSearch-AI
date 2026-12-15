# Third-party notices

## Models

- **SAM 2.1 Hiera Tiny** by Meta AI. The pinned checkpoint and upstream project declare Apache License 2.0. Users download the official Safetensors conversion separately. Preserve the applicable upstream notices if redistributing code or weights. [Meta SAM 2](https://github.com/facebookresearch/sam2) · [Pinned checkpoint](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) · [Grounded SAM 2 pipeline reference](https://github.com/IDEA-Research/Grounded-SAM-2)

- **Grounding DINO Tiny** by IDEA-Research. The pinned checkpoint declares Apache License 2.0. If redistributing the checkpoint or upstream code, follow the upstream license and preserve applicable copyright, license, and notice material. [Pinned model card](https://huggingface.co/IDEA-Research/grounding-dino-tiny/blob/a2bb814dd30d776dcf7e30523b00659f4f141c71/README.md) · [Reference repository](https://github.com/IDEA-Research/GroundingDINO)
- **CLIP ViT-B/32** by OpenAI. The reference repository has an MIT license, with copyright © 2021 OpenAI. The pinned Hub checkpoint card provides research-use guidance and lists deployments, surveillance, and facial recognition as out of scope. Consult the checkpoint card before use or redistribution. The reference-code license alone does not establish separate checkpoint terms. [Reference-code license](https://github.com/openai/CLIP/blob/main/LICENSE) · [Pinned checkpoint card](https://huggingface.co/openai/clip-vit-base-patch32/blob/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/README.md)

The public source release candidate delegates downloads to the upstream publishers. The local checkpoint and dependency caches are excluded.

## Evaluation inputs

- The smoke test fetches a pinned COCO example photo from the Hugging Face documentation-image dataset. Consult the original photo’s terms before redistributing it. [Pinned fixture](https://huggingface.co/datasets/huggingface/documentation-images/blob/6c9281a0d8895d8236d4f47ea85cedade950b29e/coco_sample.png) · [COCO terms](https://cocodataset.org/#termsofuse)
- The Phase 2.1 evaluation manifest contains selected Open Images bounding-box annotations, licensed by Google LLC under CC BY 4.0. The manifest selects annotations, maps category names into the local evaluation taxonomy, and records each associated photo’s source, author, and listed license. Only the metadata is included. Verify individual photo terms before reuse. [Open Images attribution and license guidance](https://storage.googleapis.com/openimages/web/factsfigures.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Evaluation manifest](../test_images/phase2_1_manifest.json)

## Dependencies

Python packages are installed separately from upstream indexes. Their own license notices apply. See [the pinned requirements](../requirements.txt). These notices are separate from any license selected for the VisionSearch AI source.
