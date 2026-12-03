# Weather from my photos (CS156 Assignment 2)

Predict **clear vs. not clear** weather from my own outdoor photos. Labels come from historical hourly weather (Open-Meteo) matched to each photo's EXIF time and GPS. I compare raw pixels, PCA, hand-built colour features, frozen ResNet-18 features (logistic regression and an RBF SVM), a fine-tuned ResNet-18, and CLIP (zero-shot and linear probe) under random, day-, trip- and place-grouped splits. I then check where the models look (Grad-CAM and sky segmentation).

![pipeline](figures/pipeline_diagram.png)

## Run (Google Colab)

The photos contain exact GPS locations, so they are not in this repo. They are in a Google Drive file (a zip) shared with the instructor (Prof. Watson) only: **https://drive.google.com/file/d/1JYn37gTuuukVK8gI_Cea-rnaHtqn7zVa/view?usp=sharing**

1. Put that zip in your own Google Drive, in `My Drive`, named `cs156-1-001.zip`.
2. Open `weather_from_photos_(2).ipynb` in Colab with a **GPU runtime**.
3. Run it top to bottom. Outputs are saved to `MyDrive/cs156_weather/`.

The notebook is stored with its outputs, so the results can be read without re-running it. `labels.csv` (location rounded to about 11 km) is not included; the notebook rebuilds it from the photos.

| Part | What it does |
|---|---|
| A | photo audit, EXIF to UTC, weather labels, baselines |
| B | frozen and fine-tuned ResNet-18, Grad-CAM maps |
| C | sky masks, sky-attention ratio, sky-only vs sky-removed |
| D | CLIP zero-shot and linear probe, sky test replication |

Local install: `pip install -r requirements.txt`.
