# Contributions

Student IDs are in the report, because this repository is public. The rows are the members' own descriptions, with three details in Chris's corrected to match the notebook.

| Member (as in git) | Full name | Files committed | Work |
|---|---|---|---|
| Omar Dardery | Omar Ahmed Dardir | `flatten.py`, `app/`, `Dockerfile`, `compose.yaml`, testing scripts, documentation | Image flattening and preprocessing, the website and the deployment. Everyone had a stage, and because this one is the smallest, Omar also handled the rest. Chose the flattening method after trying a threshold and Sobel before Canny, tested on Omar's own photos, asked for all processing to run in Python, raised the problem with documents, and deployed the site |
| Mohamed Tarek | Mohamed Tarek Soliman Elwakil | starter notebooks, `masking.ipynb`, `masking_finetune.ipynb`, `best_attention_unet.pt`, `finetuned_attention_unet.pt` | Implementing Attention U-Nets using ResNet-18 layers for the encoder and bottleneck, attention gates for the skip connections, and a decoder trained from scratch on our dataset. |
| Hamza Negm | Hamza Mahmoud Ibrahim Negm | `restoration.ipynb` | I researched various methods of filling in scratches in old images, narrowed down the list to the few methods I tested, tuned their parameters & fine-tuned if there was a network, then measured their performance with eval metrics & human evals. Models were also compressed to save space. |
| Moaaz Saleh | Moaaz Ahmed Mohamed Saleh | `colorization.ipynb`, `best_colorization_model.pth` | I trained the last layer of eccv16 with a regression based loss function by using the pristine images to avoid any noise from the damages, then prepared the image by resizing it and changing into Lab color space and use the a b values as the ground truth on which the model will train on. |
| FastMetr0 | Chris Akram Melad Sedra | `Possibly_good(edited).ipynb`, `my_simple_srcnn.pth` | I checked the Simple SRCNN against normal nearest neighbor interpolation, bicubic interpolation and Bicubic + Unsharp Mask, and the best outcome in dB was the SRCNN as it had the highest value, indicating that it was the most accurate. The SRCNN was trained on 4500 images. We take a random patch that is 128x128 from each, which is blurred a little, scaled down by 4 and then upscaled again by four with bicubic, and train our model on it, thus at the end we have a model that can upscale images. |

# AI Usage Statement

The rows for Mohamed, Moaaz, Hamza and Chris are as Omar passed them on.

| Part | Tool | What it did | What the team did |
|---|---|---|---|
| `flatten.py` | Claude | Suggested the rule that picks the four corners, wrote the code and the comments | Omar chose the method: a median filter so the blur adds no new values, Harris on the biggest contour because the photo itself can contain box-like corners, then a homography. Omar tried different parameters and chose them from the output on example photos |
| First flattening notebook (`preprocessing.ipynb`, in the git history, not used by the demo) | Claude | Wrote the code and ran the tests | No separate check |
| Web demo (`app/`), `Dockerfile`, `compose.yaml`, hosting | Claude Code | Wrote the code that connects the team's stages, the page (including the code cells, the wording of the explanations and moving the mask), and the server setup | Omar decided what the site does and shows (moving the mask was Omar's idea), ran the deployment, tried the site and reported a problem with the masks, which was then fixed |
| Mask step for wide tears (`find_scratches` in `app/pipeline.py`) | Claude Code | Wrote and tested the second look at half size | No separate check |
| Growing the mask before the fill (`restore` in `app/pipeline.py`) | Claude Code | Found why rips were left behind, wrote the fix and tested it | Omar tried the site, found that scratches stayed after the fill, and narrowed it down: the mask sat on them correctly |
| Harris first (`testing/corners.py`), tried and not used | Claude Code | Wrote the test and ran it | Omar proposed it: run Harris on the whole picture first, then keep the four corners with the biggest area, so one broken edge can't ruin the contour |
| `testing/` (`evaluate.py`, `examples.py`, `documents.py`, `masks.py`, `colors.py`, `scenes.py`, `curves.py`), `results/` | Claude Code | Wrote the tests and ran them | No separate check |
| `README.md`, `DATA.md`, `MODELS.md`, this file, and the first drafts of the report and slides | Claude Code | Wrote the drafts from the code, the notebooks and the measured results | Omar checked the report and the slides |
| `masking.ipynb` and `masking_finetune.ipynb` (Mohamed) | Gemini | Explained the attention unit and the training cell, helped debug code | Mohamed trained and fine-tuned the model |
| `colorization.ipynb` (Moaaz) | ChatGPT | Helped research the papers and the problem, explained the architectures | Moaaz fine-tuned the model |
| `restoration.ipynb` (Hamza) | Claude | Helped research which models could be fine-tuned. Hamza gave it the code | Hamza ran the comparisons and the tuning in the notebook |
| `Possibly_good(edited).ipynb` (Chris) | ChatGPT | Helped brainstorm ideas and write up the syntax, using the labs | Chris trained the model and compared it with the other methods |

Claude Code did not train any model for the demo or the tests. The weights come from the team's notebooks.

# Outside code and models

- `app/colorizers/`: from [richzhang/colorization](https://github.com/richzhang/colorization), licence in that folder.
- Big LaMa: [advimman/lama](https://github.com/advimman/lama), through [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting).
- ResNet-18 ImageNet weights: torchvision.
- `restoration.ipynb` marks the functions taken from Stack Overflow and the course labs in its comments.
