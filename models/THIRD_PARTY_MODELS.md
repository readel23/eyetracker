# Third-party model notices

Model binaries are downloaded on demand and are excluded from source control.

## MediaPipe Face Landmarker

- Source: Google MediaPipe model storage
- Project: https://github.com/google-ai-edge/mediapipe
- License: Apache License 2.0
- Pinned artifact: `face_landmarker/float16/1`
- SHA-256: `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`

## ETH-XGaze ResNet-18

- Model: https://huggingface.co/hysts/ptgaze-eth-xgaze-resnet18
- Reference implementation: https://github.com/hysts/pytorch_mpiigaze_demo
- Training dataset/paper: ETH-XGaze, ECCV 2020
- Published model license: MIT
- Pinned repository commit: `a0b30c142c2f15eb4ca7a3d222e686b7280cfd0d`
- SHA-256: `d1c91b2aa6a0c73856c16890d337afdecdb05563ed52182dfdb77742f1c856bc`

The model card states that these weights were independently trained on raw ETH-XGaze data,
whose access agreement restricts the dataset and models supplied by the dataset authors. The
publisher licenses the rights they hold in these weights under MIT, but explicitly notes that the
commercial legal status of weights trained from restrictively licensed data is unsettled. OpenGaze
does not redistribute the binary; the downloader fetches it only after the user runs the command.
Review the upstream model card and obtain legal advice before commercial distribution or use.

The OpenGaze adapter reproduces the model architecture, RGB normalization,
head-pose normalization and camera-space vector convention of the reference
implementation. The upstream copyright notice remains applicable.
