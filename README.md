# Bryozoan Detection on Kelp from Multispectral Drone Imagery

A Python image-processing pipeline that detects and quantifies bryozoan
(*Membranipora membranacea*) cover on kelp from DJI Mavic 3M multispectral
drone imagery. It produces per-image coverage estimates and first-pass
labels for training a neural network.

📄 **[Read the full paper](PAPER.md)** for the methods, results, and discussion.

## Quick start

**Requirements:** Python 3, OpenCV, NumPy, Matplotlib, rasterio, scikit-learn

```bash
pip3 install opencv-python numpy matplotlib rasterio scikit-learn
```

**Run on the included sample data:**

```bash
git clone https://github.com/fmpothier/Aerial_Imagery_Analysis.git
cd Aerial_Imagery_Analysis/code
python3 program.py
```

**Options:**

```bash
python3 program.py                      # process ../Data, write CSV only
python3 program.py path/to/images       # process your own folder
python3 program.py --save-masks         # also save each bryozoan mask to code/masks/
```

**Input:** Each image set shares a prefix (e.g. `DJI_20240807124101_0006`)
and must contain five files: green (`_MS_G.TIF`), red (`_MS_R.TIF`),
red-edge (`_MS_RE.TIF`), NIR (`_MS_NIR.TIF`), and the aligned RGB image
(`_Aligned.JPG`). Incomplete sets are skipped, and non-image files
(such as QGIS `.aux.xml` sidecars) are ignored.

**Output:** `kelp_bryozoan_labels.csv`, with one row per image set
containing kelp, water, and bryozoan pixel counts and percent cover.

## Checking accuracy

`check_model.py` compares an algorithm-generated mask against a
hand-labelled ground-truth raster and reports the confusion matrix,
accuracy, precision, recall, and F1 score.

```bash
python3 program.py --save-masks
python3 check_model.py
```

By default it checks `DJI_20240807124909_0250` (test site 5 in Table 2).
To check another site, change `model_raster` and `truth_raster` at the
bottom of `check_model.py`.

Ground-truth rasters were created by hand-digitizing bryozoan polygons
(the shapefiles in `Test_Files/`) and rasterizing them in QGIS to the
drone image grid.

## Results

Accuracy assessment across five test sites is reported in
[Table 2 of the paper](PAPER.md#40-results).

## Repository layout

| Path | Contents |
|---|---|
| `PAPER.md` | Full write-up: methods, results, and discussion |
| `code/` | `program.py` (main pipeline), `check_model.py` (accuracy assessment), `processing_images.py` (early prototype) |
| `Data/` | Sample multispectral drone image sets from Cumshewa Inlet, Haida Gwaii |
| `Test_Files/` | Hand-labelled ground truth: digitized shapefiles and rasterized `_truth.tif` masks |
| `Images/` | Figures and tables used in the paper |