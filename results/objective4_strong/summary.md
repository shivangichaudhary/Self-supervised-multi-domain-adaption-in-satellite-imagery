# Objective 4, round 5: a stronger source segmenter

Pre-registered in `PREREGISTRATION.md`. mIoU in %, 300 held-out patches per sensor; nothing was selected on held-out scores.

## Stage A: source-only development (seed 100, 1020 training / 180 validation Sentinel-2 patches)

| Candidate | Parameters (M) | Training time (s) | Validation mIoU | Validation accuracy |
|---|---|---|---|---|
| unet32_40ep (reference) | 5.3 | 731 | 21.19 | 66.47 |
| resnet34_scratch_40ep | 24.4 | 556 | 16.97 | 65.38 |
| resnet34_imagenet_40ep | 24.4 | 566 | 18.41 | 65.69 |
| resnet34_imagenet_100ep | 24.4 | 1393 | 19.45 | 67.27 |
| unet32_100ep | 5.3 | 1748 | 19.47 | 67.00 |
| unet64_40ep | 19.2 | 1621 | 21.02 | 67.36 |

Rule: the best candidate must beat the reference by 1.0 mIoU points. Best other candidate: `unet64_40ep`. No candidate qualifies, so stage B is not run.

