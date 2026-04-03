# Bio Snap

Three-page Flask web app for white blood cell classification:

- Home page
- Upload image page
- Prediction result page

## Run Website

```bash
pip install -r requirements.txt
python app.py
```

The app will reuse `model.h5` from this folder if present, or from the neighboring `bio snape` folder.

## Train With More Images

Current source dataset is about 9,957 images total.

To prepare about 30,000 training images using augmentation:

```bash
python augment_dataset.py --target-per-class 7500
```

That creates:

- 7,500 EOSINOPHIL
- 7,500 LYMPHOCYTE
- 7,500 MONOCYTE
- 7,500 NEUTROPHIL

Total: 30,000 images

Then train a new model:

```bash
python train_large.py --epochs 20 --batch-size 32
```

This saves a new `model.h5` inside `bio snap`.

