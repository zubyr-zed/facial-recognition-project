# Part A | LFW

Run commands from facial-recognition-project. Merge this ZIP at the repo root using unzip -n to avoid overwriting files. No changes to existing README, package initializers or requirements. Use a recent Python 3.12 environment. Colab users can instead upload the standalone notebook, which contains a snapshot of the same source.

1. With your environment active, verify imports. If packages are missing install only those listed in requirements-part-a.txt that you need. Retain your existing CUDA build of PyTorch.
2. Run the isolated synthetic tests. They never touch your real dataset.
3. If data/raw/lfw/lfw_funneled already contains one subfolder per person, skip the downloader. Otherwise use python src/data/get_lfw.py (also accepts data/raw/lfw/lfw-funneled.tgz). Archive metadata comes from sklearn.datasets._lfw. A network failure requires a local archive or extracted folder.
4. Run the two scripts below. Confirm 5749 / 13233 before interpreting the results.

```bash
python -c "import torch, numpy, PIL, matplotlib, sklearn; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -p test_part_a.py
python src/data/part_a.py
python src/data/compare_mining.py
```

Both commands accept --root and --out. Keep them consistent. For a quick execution check use --epochs 1 --steps 2 --batch 8 on compare_mining.py. Run the full default comparison afterward. Each run replaces results in the same output folder. Archive results before changing settings. After a failed run ignore previous reports. The comparison writes metrics after every epoch. It does not save a production model. Part B will train the selected architecture.

Inspect outputs/part_a/results.pdf locally. Keep data/raw/, outputs/part_a/ and any exported face images or archives out of Git. Include only non-image data summaries, mining.csv, run.json and appropriate plots such as exploration.png and mining.png after review. Record the seed and command in your README. Do not commit dataset photographs. Use the manifest's relative paths for later parts and keep the test split sealed.

Source map
* part_a.py handles inspection, identity partition, triplets and loading.
* compare_mining.py contains the selection rule, small shared CNN, validation and comparison.
* tests/test_part_a.py checks boundaries, missing candidates, gradients, reproducibility and the full workflow.

Change the seed with --seed on part_a.py. Change the margin with --margin on compare_mining.py. If you change the image size in the Dataset, update the assertion and run metadata too. After local source edits run the Python scripts directly or copy the updated modules to Colab before running. The standalone notebook does not synchronize with Git.
