# Part D | Local face recognition API

This package includes your original Part B encoder and epoch 13 best.pt, plus the Part C calibration. It works without the LFW data or Colab. The browser page is a small test client for checking the backend. Use a single process on your own computer. Only enrol willing participants.

## Run the downloaded copy first

From a terminal in the extracted Part_D folder, use Python 3.11 or newer and your existing Part B environment.

```bash
source ~/mldl/.mldl/bin/activate
python setup_part_d.py
python -m unittest discover -s tests -p 'test_part_d.py' -v
python -m uvicorn src.api.demo_v1:app --host 127.0.0.1 --port 8000
```

The setup helper runs pip in your active environment. It preserves an installed, compatible OpenCV distribution. The tested detector uses the cascade data in OpenCV 4.x. Avoid installing multiple OpenCV wheels in one environment. If you have incompatible OpenCV wheels or want an isolated CPU environment on Linux, run these commands instead.

```bash
python -m venv ~/.venvs/lfw-part-d
source ~/.venvs/lfw-part-d/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-part-d.txt
python -m unittest discover -s tests -p 'test_part_d.py' -v
python -m uvicorn src.api.demo_v1:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ in Firefox. Use the same origin throughout. The main page works offline after installation. /docs provides Swagger when its browser assets are available. /health should report ready, epoch 13 and cpu or cuda. Stop the server with Ctrl+C. WebSockets need the websockets dependency.

## Check the demo

1. Upload an image with an empty gallery. A detected face should say Unknown. A blank wall should usually give an empty list.
2. In Webcam, start the camera, allow access and capture three slightly different clear, near-frontal views. Enter a name and choose Enrol. You can also upload three separate JPEG/PNG files. One face is required per photo. Exact duplicate decoded frames are refused. The program cannot verify that all three show the same person.
3. Move and try a new view. Then test with a fourth independent photo. Record distance, cutoff, decision and latency. Try a different consenting person who is absent from the gallery. Do not assume either result is correct.
4. Choose Video and a short browser-playable H.264 MP4. Wait for local analysis, then press Play. Inspect boxes, labels, source FPS, processing FPS and frame numbers. Change stride to reanalyse. The client plays the local file, not an annotated re-encoded download.
5. Change webcam stride from 3 to 2 or 4. Start and stop. Restart the server, check gallery persistence, remove the test person and reload. Removing entries changes the cutoff. Keep captures and gallery data out of Git.

## Integrate into the existing repository

Stop the standalone server. From the downloaded Part_D folder run the following, replacing the destination if necessary.

```bash
python setup_part_d.py --into ~/zed/ann-pro/facial-recognition-project
cd ~/zed/ann-pro/facial-recognition-project
python -m unittest discover -s tests -p 'test_part_d.py' -v
python -m unittest discover -s tests -v
git status --short
```

The copier checks for conflicts before writing. It leaves the project's encoder and package initialisers alone. If it finds a different Part D draft or a different calibration/checkpoint at a destination path, compare the versions before merging. It does not commit or push. Document the run commands in the root README, review your changes and follow your instructor's AI disclosure instructions. The local gallery is shared by standalone and integrated copies under one OS account.

## API contract

| Method | Path | Input and response |
|---|---|---|
| GET | /health | Model readiness, device, epoch, method and count |
| GET | /gallery | Names, count, version and exclusive cutoff. No vectors. |
| POST | /enrol | Multipart name and three repeated photos fields. Returns gallery state. |
| DELETE | /gallery?name=Demo | Remove exact display name. Returns gallery state. |
| POST | /recognize/image | Multipart file. Returns size, faces, cutoff, version and latency_ms. |
| POST | /recognize/video?stride=3 | Multipart file. Returns source_fps, processing_fps, stride and frames with time_ms. |
| WS | /ws/webcam?stride=3 | Each binary JPEG/PNG gets one JSON result or a detail message. |

Boxes are [x1,y1,x2,y2] in displayed source pixels after image orientation correction, from the top left. Each face has name and Euclidean distance. A missing distance means there was no gallery comparison. Inferred means a fresh detection pass. If no face is detected, there is no encoder call. On intervening frames source_frame points to the last pass, and only the box position is updated. The webcam client waits for each reply before capturing again. Stride counts frames received by the server.

The demo accepts JPEG/PNG up to 10 MiB per image, 32 to 8192 pixels per side, up to 16 million pixels. MP4 is limited to 100 MiB and 3600 frames with at most 3840 x 2160 pixels per frame. File limits apply during application processing. Video files may be temporarily spooled. This unauthenticated classroom server is for trusted local inputs only. Do not expose it on a network. The unencrypted name and centroid file is ~/.local/share/lfw-course-v1/gallery.json. The server does not keep source photos. Delete entries through the UI when finished.

## Evidence and limitations

The checkpoint must match the SHA-256 in configs/gallery_v1_centroid3.json. The gallery has one unit-length centroid per person, at most ten people. The nearest distance must be strictly below the active cutoff. Cutoffs were fitted on validation data. The target 5% stranger acceptance is not a measured camera guarantee. LFW crops and live detections differ. Template tracking can drift during turns or crossings. No liveness or authentication is provided.

Tests use temporary storage and no private photos. Some use mocked detector outputs for deterministic edge cases. Others load the real encoder, cascade and video decoder. Verify the physical camera, face accuracy and performance on the demo laptop separately.
