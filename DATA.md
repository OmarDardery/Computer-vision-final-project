# Data

No dataset photos are stored in this repository, except inside notebook outputs and `results/`.

| Dataset | Used for | Size | Licence |
|---|---|---|---|
| [OpenPhoto Restore](https://huggingface.co/datasets/joshuachin/openphoto-restore-dataset) | Colorization and sharpening (clean photos only) | 4,500 train, 500 test pairs | CC BY 4.0, as stated by the Kaggle subset |
| [Filtered inpainting subset](https://www.kaggle.com/datasets/dwctien/openphoto-restore-filtered-inpainting-subset) of the same photos | Damage mask, fill, all our testing | 3,000 train, 334 test sets of damaged, clean and mask, 512x512 | CC BY 4.0 source |
| [MIDV-500 sample](https://huggingface.co/datasets/Noaman/midv500) | Checking corner detection on real phone pictures | 60 video frames of one sample ID card in 10 clips. 36 of them were used to choose the 640 px width | See the dataset page |

## Splits

| Model | Train | Validation | Test |
|---|---|---|---|
| Damage mask, first version | 2,400 | 600 | first 200 of the subset's test split |
| Damage mask, fine-tuned | the same 2,400, about half of them clean photos with scratches painted on | the same 600 | same 200 |
| Colorization | 4,005 | 495 | 500 |
| Sharpening | 4,500 (random 128x128 crops) | none | clean photos of the same 200 |

## How the masks were made

The subset's README says the masks are not drawn by hand. Each one is the grey difference between the damaged and the clean photo, stretched to full contrast, cut at 35, grown by 5 pixels, and kept only if it covers 0.5% to 40% of the photo.

This matters. When a photo was also faded or tinted, the difference is large on trees, sky or dark areas too, and the "true" mask marks them as damage. A model that is right about the scratches can still score badly against these masks. That is why we also test on tears we paint ourselves (`testing/scenes.py`), where the true mask is exact.

## Preparation

- Mask model: resize to 512x512, divide by 255. ImageNet mean and std are applied inside the model.
- Colorization: resize to 256x256, convert to Lab, use L as input and a, b as the target.
- Sharpening: blur, shrink 4x, enlarge 4x with bicubic. The model learns to undo it.
