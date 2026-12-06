# Train the galaxy model on Colab (free GPU)

Runtime > Change runtime type > GPU. Then run these cells:

```python
!git clone <your-repo-url> astroverse   # or upload the astroverse/ folder
%cd astroverse
!pip install -q galaxy-datasets pandas pyarrow pillow scikit-learn
!python -m astroverse.ml.train_galaxy --root /content/gz --out /content/astroverse_galaxy --n-train 40000 --epochs 6
from google.colab import files
files.download('/content/astroverse_galaxy.zip')
```

The first run downloads the whole GZD-5 dataset to Colab disk (several GB, unverified). Nothing large comes to your laptop.
Unzip locally and place: `models/model.pt` and `models/meta.json` into `models/galaxy/`, and `samples/galaxies/*` into `data/samples/galaxies/`.
If the script reports missing label columns, paste its message back to me.
