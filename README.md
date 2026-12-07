# Tissue Lens

What happens when a CNN trained on color histology patches sees the same patches in grayscale? Tissue Lens runs that comparison on PathMNIST, a nine-class benchmark for colorectal tissue patches.

![Tissue Lens browser demo showing the original color patch and its predicted and dataset labels](docs/showcase.png)

## Try it offline

Open `docs/index.html` in your browser. The first patch is correctly classified in color. Switch to **Grayscale** to see where the prediction goes. Toggle **Grad-CAM overlay** to see which regions contribute to the current top prediction, or use **Incorrect in selected mode** to browse mistakes. The demo shows 25 selected test patches and uses precomputed results.

## Results

Both passes used the same checkpoint and all 7,180 patches in the official test split.

| Test input | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Original color | 80.03% | 0.736 |
| Grayscale | 18.29% | 0.101 |

Accuracy fell by 61.74 percentage points. The top prediction changed on **5,646 of 7,180 patches (78.6%)**. In grayscale, the model predicted Background for 5,455 patches. Macro F1 gives each of the nine classes equal weight. Both confusion matrices are available under **Held-out evaluation** in the demo, with rows showing dataset labels and columns showing predictions.

## Model and experiment

The model has 24,393 trainable parameters. Three convolutional layers learn spatial features from 28 × 28 RGB patches. Group normalization and ReLU follow each convolution. Max pooling after the first two blocks reduces the spatial resolution to 7 × 7. Global average pooling and a linear layer turn those feature maps into nine class scores.

Training started from random weights and used a seed-42 sample of 24,000 patches from the official training split. After each epoch, the script scored the model on all 10,004 official validation patches. Epoch 12 had the highest validation accuracy at 82.43%. The script loaded that checkpoint before opening the test split.

The grayscale pass converts RGB to luminance and copies it into all three input channels. Both passes use the same patch order and preprocessing scale. Grad-CAM uses the gradients of the predicted class score at the final convolutional block. Each overlay is scaled independently.

## Run on macOS

With Python 3.11 or newer installed, run these commands from the project folder. The first verification downloads the official PathMNIST archive (about 197 MiB) and checks its checksum.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --verify
open docs/index.html
```

Verification loads `tissue_cnn.pt` and checks both test confusion matrices, accuracy, macro F1, the changed-prediction count, the selected validation score, and the bundled patch scores. The command prints both matrices. Pass `--data /path/to/pathmnist.npz` to use a local copy of the archive.

Run `python train.py` to train from scratch on CPU. It replaces the checkpoint and regenerates the demo assets. Pass `--train-size 89996` to use the entire official training split. PyTorch versions and CPU architectures can produce slightly different training results.

## GitHub Pages

Once the files are on GitHub, open **Settings → Pages**. Under **Build and deployment**, choose **Deploy from a branch**, select your default branch and **/docs**, then click **Save**. [GitHub Pages instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

## Limits

Grayscale tests how this particular RGB-trained model responds to a change in its inputs. Training directly on grayscale could yield different results. The experiment uses one model and one benchmark. It is for learning about model behavior and does not establish clinical performance. Softmax scores are uncalibrated, and Grad-CAM gives a coarse view of features associated with a prediction.

## Data credits

PathMNIST comes from MedMNIST by Yang et al. and is derived from Kather et al.’s NCT-CRC-HE-100K and CRC-VAL-HE-7K colorectal histology datasets. The demo displays enlarged patches, grayscale conversions, and Grad-CAM overlays. Patch IDs are zero-based indices into the official test split. [Dataset download](https://doi.org/10.5281/zenodo.10519652) · [MedMNIST paper](https://doi.org/10.1038/s41597-022-01721-8) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
