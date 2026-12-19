# Part B | Shared face encoder

This is AI-assisted reference code. The current self-evaluation sheet still includes a declaration about AI-generated code. Confirm that the instructor's updated permission applies to submitted code and ask how to document it before signing.

## Add the files

From the repository root run `unzip -n ~/Downloads/Part_B_Code.zip`. The archive adds only Part B files. It leaves your package initializers, README, Part A code, and manifest untouched. If an entry already exists, compare the versions manually. Keep the personal guide outside the repository.

## Run on Colab

Open notebooks/Part_B_Colab.ipynb in a fresh GPU runtime. The same notebook is also available as a separate download. Its cells contain a snapshot of Part A's loader and downloader plus Part B source. No Git token or Drive access is required. The notebook verifies the exact seed-42 manifest against the Part A results archive. Any later edits in the repo must also be applied to the notebook if you want them to run there.

Run the cells in order. If the LFW server fails use the upload option with the original lfw-funneled.tgz archive. For persistence across runtime deletion enable USE_DRIVE before training. Only use a new RUN_NAME for a new experiment. If the runtime survives an interruption after an epoch, rerun the training cell. For a replacement runtime restore the same settings and use the same Drive folder. An interruption during checkpoint replacement can leave a mismatched pair. Restore both from a consistent backup or start a new run.

## Run locally

Use Python 3.12 with a recent PyTorch (2.4+), NumPy, Pillow, scikit-learn and matplotlib. The dependencies match requirements-part-a.txt. Keep an existing working CUDA install. From the repository root run the following.

```bash
python -m unittest discover -s tests -p 'test_part_b.py' -v
python -m src.training.part_b --epochs 1 --steps 3 --identities 8 --out outputs/checkpoints/b_smoke
python -m src.training.part_b --workers 2
```

The second command is a short real-data check only. It requires data/raw/lfw/lfw_funneled and data/splits/lfw_manifest.json. The last command uses the full configuration. Use --resume with identical settings to continue a saved run. A new configuration needs a separate --out directory. On a small GPU lower --identities to 16 and record the change. Other switches include --cpu, --no-amp, --dim, --margin, --manifest and --root.

## Keep the trained files

The Colab export contains six files at ZIP root. On the laptop use a fresh directory to avoid mixing runs.

```bash
mkdir -p outputs/checkpoints/part_b
unzip -n ~/Downloads/Part_B_results.zip -d outputs/checkpoints/part_b
python -c "from src.models.embedding import load_encoder; m,s=load_encoder('outputs/checkpoints/part_b/best.pt'); print(s['epoch'], s['val_auc'], s['threshold'])"
```

Only load trusted checkpoints. best.pt is for Part C and the API. last.pt includes optimizer, schedule, scaler and training history for resumption. Keep both privately backed up. The laptop can load a CUDA-trained best.pt on CPU. Do not resume on a different runtime configuration. For reporting copy the files from the same run.

```bash
mkdir -p outputs/figures/part_b outputs/metrics/part_b
cp -n outputs/checkpoints/part_b/curves.png outputs/figures/part_b/
cp -n outputs/checkpoints/part_b/{history.csv,settings.json,summary.json} outputs/metrics/part_b/
git status --short
```

Use a fresh destination for a second run. Review tracked paths before staging. Keep the raw dataset, photo grids, private ZIPs and last.pt out of Git. Include a retrievable best.pt or document access to the trained weights as required by the project. Record the exact command, best epoch, validation ROC-AUC, threshold and limitations in your README after training. Do not describe validation as test performance.

## Read the output

Epoch 0 is the untrained reference. train_loss and val_loss are means over fixed random triplets in evaluation mode. mined_loss is the online training objective averaged over selected anchors. coverage is the selected fraction. The best trained epoch maximizes validation ROC-AUC with earlier ties retained. The threshold maximizes validation pair accuracy on balanced comparisons, preferring the smaller candidate on ties. summary.json reports a fresh reload of best.pt and whether it beat epoch 0. A failed improvement deserves investigation. This is a custom identity split, not an official LFW benchmark.

The self-contained inference import is src.models.embedding.load_encoder. Feed float RGB tensors [N,3,112,112] scaled to [0,1] as in src.data.part_a.read_face. The network performs centering itself. Compare using ordinary Euclidean distance and the saved <= threshold. Test and unknown identities stay outside all training and calibration.
