# Old Photo Restoration

CSE 353 Computer Vision, final project. Take a picture of an old, damaged print, or upload a scan, and get back a flat, repaired and colorized photo.

| Stage | Method | Code | Notebook |
|---|---|---|---|
| 1. Flatten | Canny, contours, Harris corners, homography | `flatten.py` | none |
| 2. Find damage | Attention U-Net with a ResNet-18 encoder | `app/models.py` | [`masking.ipynb`](notebooks/masking.ipynb), fine-tuned in [`masking_finetune.ipynb`](notebooks/masking_finetune.ipynb) |
| 3. Fill damage | Big LaMa (pretrained) | `app/pipeline.py` | [`restoration.ipynb`](notebooks/restoration.ipynb) |
| 4. Colorize | ECCV16, last layer fine-tuned | `app/colorizers/` | [`colorization.ipynb`](notebooks/colorization.ipynb) |
| 5. Sharpen (optional) | SimpleSRCNN | `app/models.py` | [`Possibly_good(edited).ipynb`](<notebooks/Possibly_good(edited).ipynb>) |

Live demo: <https://cv.dardery.work>

It is made for pictures, not documents: letters under a tear are filled with shapes that only look like letters.

## Run the demo

With Docker (downloads about 700 MB the first time):

```
docker compose up --build
```

Then open <http://localhost:8200>.

Without Docker, with Python 3.12 or newer:

```
pip install -r app/requirements.txt
curl -L -o ~/big-lama-half.pt "https://drive.usercontent.google.com/download?id=1PTrxoZULjrjj5YBn-JJdLML5TzYOIl7D&confirm=t"
cd app
uvicorn main:app --port 8200
```

No graphics card is needed.

- **Upload a photo** uses the whole picture. If it is a photo of a print on a table, press **Find the print**.
- **Use camera** looks for the print by itself.
- The page only shows the photo and collects the corners. The original file goes to Python, which does all the processing.
- Drag any corner that is wrong, then press **Restore photo**. Each stage shows its result next to the code that made it.

## Reproduce the results

```
pip install -r requirements.txt
LAMA_MODEL=~/big-lama-half.pt python testing/evaluate.py    # numbers, confusion matrices, curve
LAMA_MODEL=~/big-lama-half.pt python testing/examples.py    # example and comparison pictures
LAMA_MODEL=~/big-lama-half.pt python testing/documents.py   # photos against pages of text
LAMA_MODEL=~/big-lama-half.pt python testing/corners.py     # ways to find the corners, compared
LAMA_MODEL=~/big-lama-half.pt python testing/masks.py       # both mask models on the same photos
LAMA_MODEL=~/big-lama-half.pt python testing/colors.py      # which colours come out wrong
python testing/curves.py                                    # training curves, from the notebook outputs
```

The first six download the dataset with `kagglehub` (several GB). To use a copy you already have, set `DATASET` to a folder that holds `damaged/`, `masks/` and `pristine/`. Run them from the main folder. Everything is saved in `results/`. `evaluate.py` uses fixed random seeds and takes about 10 to 15 minutes on 4 CPU cores.

Training is in the notebooks. They were run on Kaggle or Colab with a graphics card and keep their recorded outputs, except `masking_finetune.ipynb`. That one holds the code that fine-tuned the mask model, but it was saved without outputs, so there is no training curve for the fine-tuned model.

## Files

| Path | What it is |
|---|---|
| `app/` | Demo: `pipeline.py` (one function per stage), `main.py` (FastAPI), `index.html` (page) |
| `flatten.py` | Corner detection and homography |
| `notebooks/` | Training and experiments for each stage. `res.ipynb` is the starter |
| `testing/` | `evaluate.py`, `examples.py`, `documents.py`, `corners.py`, `masks.py`, `colors.py`, `curves.py`, and the test pictures they share (`scenes.py`) |
| `results/` | Numbers and figures from the last run |
| `weights/` | Trained weights, see [MODELS.md](MODELS.md) |
| [DATA.md](DATA.md) | Datasets, how the masks were made, their limits |
| [CONTRIBUTIONS.md](CONTRIBUTIONS.md) | Who did what, and the AI Usage Statement |
