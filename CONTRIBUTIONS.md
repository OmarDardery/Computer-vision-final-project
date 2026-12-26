# Contributions

The work column comes from the git history and only says which files each author committed. **Every member must check and complete their own row before submission.**

| Member (as in git) | Full name and ID | Files committed | Own description |
|---|---|---|---|
| Omar Dardery | _to fill_ | `preprocessing.ipynb`, `flatten.py`, `docs/`, `app/`, testing scripts | _to fill_ |
| Mohamed Tarek | _to fill_ | starter notebook, `masking.ipynb`, both Attention U-Net weight files | _to fill_ |
| Hamza Negm | _to fill_ | `restoration.ipynb` | _to fill_ |
| Moaaz Saleh | _to fill_ | `colorization.ipynb` and its weights | _to fill_ |
| FastMetr0 | _to fill_ | `Possibly_good(edited).ipynb`, `my_simple_srcnn.pth` | _to fill_ |

# AI Usage Statement

**Draft. Each member must add their own use, or write "none".**

| Part | Tool | What it did | Checked by the team |
|---|---|---|---|
| Web demo (`app/`), `Dockerfile`, `compose.yaml`, hosting | Claude Code | Wrote the code that connects the team's stages, the page, and the server setup | _to fill_ |
| Mask step for wide tears (`find_scratches` in `app/pipeline.py`) | Claude Code | Wrote and tested the second look at half size | _to fill_ |
| `evaluate.py`, `examples.py`, `documents.py`, `scenes.py`, `curves.py`, `results/` | Claude Code | Wrote the tests and ran them | _to fill_ |
| `README.md`, `DATA.md`, `MODELS.md`, this file, and the first drafts of the report and slides | Claude Code | Wrote the drafts from the code, the notebooks and the measured results | _to fill_ |
| `preprocessing.ipynb`, `docs/index.html` | Claude | Three commits from 20 December 2026 are authored "Claude" in the git history | _Omar to describe_ |
| `flatten.py` | _Omar to fill_ | | |
| `masking.ipynb` and the fine-tuning | _Mohamed to fill_ | | |
| `restoration.ipynb` | _Hamza to fill_ | | |
| `colorization.ipynb` | _Moaaz to fill_ | | |
| `Possibly_good(edited).ipynb` | _to fill_ | | |

Claude Code did not train any model for the demo or the tests. The weights come from the team's notebooks.

# Outside code and models

- `app/colorizers/`: from [richzhang/colorization](https://github.com/richzhang/colorization), licence in that folder.
- Big LaMa: [advimman/lama](https://github.com/advimman/lama), through [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting).
- ResNet-18 ImageNet weights: torchvision.
- `restoration.ipynb` marks the functions taken from Stack Overflow and the course labs in its comments.
