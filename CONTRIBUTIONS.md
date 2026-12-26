# Contributions

Omar's row is Omar's own description. The other rows were written from the git history and the notebooks.

| Member (as in git) | Full name and ID | Files committed | Work |
|---|---|---|---|
| Omar Dardery | _to fill_ | `flatten.py`, `app/`, `Dockerfile`, `compose.yaml`, testing scripts, documentation | Image flattening and preprocessing, the website and the deployment. Everyone had a stage, and because this one is the smallest, Omar also handled the rest |
| Mohamed Tarek | _to fill_ | starter notebooks, `masking.ipynb`, `best_attention_unet.pt`, `finetuned_attention_unet.pt` | Damage mask: trained the Attention U-Net, then fine-tuned it. Set up the repository's starter code |
| Hamza Negm | _to fill_ | `restoration.ipynb` | Restoration: compared Telea, Navier-Stokes, Big LaMa and a fine-tuned Big LaMa, tuned their settings, and explained the results |
| Moaaz Saleh | _to fill_ | `colorization.ipynb`, `best_colorization_model.pth` | Colorization: fine-tuned the ECCV16 model |
| FastMetr0 | _to fill_ | `Possibly_good(edited).ipynb`, `my_simple_srcnn.pth` | Sharpening: trained the SimpleSRCNN model |

# AI Usage Statement

The rows for Mohamed, Moaaz and Hamza are as Omar passed them on.

| Part | Tool | What it did | What the team did |
|---|---|---|---|
| `flatten.py` | Claude | Suggested the rule that picks the four corners, wrote the code and the comments | Omar chose the method: a median filter so the blur adds no new values, Harris on the biggest contour because the photo itself can contain box-like corners, then a homography |
| First flattening notebook (`preprocessing.ipynb`, in the git history, not used by the demo) | Claude | Wrote the code and ran the tests | _to fill_ |
| Web demo (`app/`), `Dockerfile`, `compose.yaml`, hosting | Claude Code | Wrote the code that connects the team's stages, the page, and the server setup | Omar decided what the site does and shows, ran the deployment, tried the site and reported a problem with the masks, which was then fixed |
| Mask step for wide tears (`find_scratches` in `app/pipeline.py`) | Claude Code | Wrote and tested the second look at half size | _to fill_ |
| `evaluate.py`, `examples.py`, `documents.py`, `scenes.py`, `curves.py`, `results/` | Claude Code | Wrote the tests and ran them | _to fill_ |
| `README.md`, `DATA.md`, `MODELS.md`, this file, and the first drafts of the report and slides | Claude Code | Wrote the drafts from the code, the notebooks and the measured results | _to fill_ |
| `masking.ipynb` and the fine-tuning (Mohamed) | AI assistant, _name to fill_ | Explained the attention unit and the training cell, helped debug code | Mohamed trained and fine-tuned the model |
| `colorization.ipynb` (Moaaz) | AI assistant, _name to fill_ | Helped research the papers and the problem, explained the architectures | Moaaz fine-tuned the model |
| `restoration.ipynb` (Hamza) | Claude | _to fill_ | _to fill_ |
| `Possibly_good(edited).ipynb` (FastMetr0) | _to fill_ | _to fill_ | _to fill_ |

Claude Code did not train any model for the demo or the tests. The weights come from the team's notebooks.

# Outside code and models

- `app/colorizers/`: from [richzhang/colorization](https://github.com/richzhang/colorization), licence in that folder.
- Big LaMa: [advimman/lama](https://github.com/advimman/lama), through [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting).
- ResNet-18 ImageNet weights: torchvision.
- `restoration.ipynb` marks the functions taken from Stack Overflow and the course labs in its comments.
