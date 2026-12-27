# facial-recognition-project
My semester project for ANN&amp;DL(Artificial Neural Network and Deep Learning) course at Institute Of Space Technology, Islamabad.


<!-- zed-v1-demo -->
## zed | Running Model V1

### How the interface reaches the model

The launcher starts src.api.main:app. FastAPI serves frontend/index.html at / and mounts the existing Part D API. Starting src.api.demo_v1:app directly opens the earlier diagnostic page. The browser uses ordinary JavaScript and same-origin requests. Fonts are bundled under frontend/fonts with their licences.

| Interface action | Local API |
|---|---|
| Verify model, epoch and device | GET /health |
| Analyse a photo | POST /recognize/image |
| Analyse a clip | POST /recognize/video |
| Stream webcam frames | WebSocket /ws/webcam?stride=3 |
| Save three reference photos as one centroid | POST /enrol |
| List or remove entries | GET /gallery or DELETE /gallery?name=... |

At startup the backend loads the Part B checkpoint and checks it against the calibration file. OpenCV detects and crops faces. The trained PyTorch encoder produces a 128-dimensional vector per face. The backend compares each vector to the gallery and returns coordinates, a predicted name or Unknown, and a distance when available. The browser draws mint corners for a predicted match and amber corners for Unknown. Distance is not a confidence percentage. Tracked frames reuse the last prediction between inference frames.

At http://127.0.0.1:8000/health expect ready=true, epoch=13 and method=centroid3. The selected device is cuda when available, otherwise cpu. An empty gallery will show Unknown for all detected faces. Use three distinct photos with one face each and test a fourth image.

### Start with the existing Linux environment

Stop any other server on port 8000. Run from the project root.

```bash
source ~/mldl/.mldl/bin/activate
bash run.sh test
bash run.sh
```

Open http://127.0.0.1:8000/ and check /health. Ctrl+C stops the server. The launcher uses the installed OpenCV 4 override in ~/.local/part-d-cv if present. Use one worker. The same user account shares the earlier Part D gallery.

### Fresh CPU installation on Linux

Use Python 3.11 or newer. The following installs into a new environment. On a machine with a working CUDA setup, use the existing environment above instead.

```bash
python3 -m venv ~/.venvs/zed-v1
source ~/.venvs/zed-v1/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-part-d.txt
bash run.sh test
bash run.sh
```

The standalone package includes outputs/checkpoints/part_b/best.pt and configs/gallery_v1_centroid3.json. If distributing via Git, include the matching checkpoint or document how to obtain it. The SHA-256 in the calibration must match the checkpoint. Keep LFW, private photos and galleries out of Git.

### Structure and reproduction

| Location | Purpose |
|---|---|
| src/data, data/splits | LFW and identity split in the full training repository |
| src/training, src/models | Triplet training and inference encoder |
| src/evaluation | Independent evaluation in the full repository |
| src/api/main.py | Public page, assets and backend lifespan |
| src/api/demo_v1.py | HTTP routes and webcam WebSocket |
| src/api/gallery_v1.py, stream_v1.py | Cropping, centroid matching and frame tracking |
| frontend | Static page, styles and browser controls |
| tests | Backend and integration checks |
| outputs | Checkpoints, figures and experiment results |

To reproduce research in the full A–C repository, first install its Part A requirements. Extract LFW-funneled to data/raw/lfw/lfw_funneled and retain the original identity split. Follow PART_A.md and PART_B.md for the mining experiment, split and training options. Train a separate run to protect the deployed weights. The standalone package omits the dataset and training pipeline.

```bash
python -m pip install -r requirements-part-a.txt
python -m src.data.part_a
python -m src.training.part_b --workers 2 --out outputs/checkpoints/new_experiment
python -m src.evaluation.part_c --help
bash run.sh all
```

Use the Part C script options to select the intended checkpoint, manifest and an unused output directory before evaluating. Do not overwrite the original evaluation. New weights require separate validation calibration before deployment.

### Measured results and limitations

The selected epoch was 13. The Part C held-out verification experiment yielded 79.96% accuracy, ROC-AUC 0.89577, FAR 15.08% and FRR 25.00%. The 126-person identification experiment had 24.60% closed rank-1 and rejected all probes at the original cutoff. The separate five-person validation experiment with three-photo centroids averaged 35% correct acceptance and 5.3% stranger acceptance. These figures describe different protocols and do not predict webcam accuracy.

The local gallery stores one normalised mean of three embeddings per name. The closest Euclidean distance must be strictly below the size-specific cutoff. A reference photo can be rejected and the wrong person can be accepted. Never use this demo for authentication. Only enrol people with permission. The unencrypted gallery resides at ~/.local/share/lfw-course-v1/gallery.json. Remove test entries after the session. Images and short videos are processed locally. The API has no login and must remain on loopback.

### Demo checklist

1. Check the device, epoch and gallery count. Verify image boxes and a blank photo.
2. Add a name and three distinct photos, or capture three front-facing views. Test a fourth image and record the actual result.
3. Analyse a short H.264 MP4. Play, pause and seek. Compare strides 2 and 4. Source FPS describes playback. Processing FPS measures the server loop.
4. Allow camera access, start live recognition and demonstrate how tracked frames reuse the last distance. Stop the camera, restart the server and check persistence.
5. Show the Git log, results and tests. Check the submission ZIP excludes the dataset and private material. Bring the completed evaluation sheet and clarify the AI declaration with the instructor before signing.
