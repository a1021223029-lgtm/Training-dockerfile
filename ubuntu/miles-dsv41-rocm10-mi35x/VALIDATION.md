# Validation — 2026-12-02

- Simplified from 464 to 141 lines: pinned base + git clone + build-time patches + verify.
- Removed custom model/Ray/training/GPU-smoke wrappers, package installation and optional libionic override stage.
- PASS: embedded installer and verifier are byte-for-byte identical to the previously reviewed blocks; both parse as Python.
- PASS: no COPY/ADD dependency on local files and no runtime patch/install scripts.
- Earlier isolated execution of this unchanged installer against 20 original upstream inputs reproduced all 23 reviewed source outputs. Those inputs are reconstructed snapshots, not a full extraction of the base image.
- Earlier model-wrapper tests are no longer shipped, since the wrappers were removed from this Dockerfile.
- NOT RUN: actual Docker build, imports inside the built GPU image, GPU/RDMA traffic, model loading and 4-node training.
- libionic is inherited from the base; the original external 2410 artifact remains unidentified and is not silently replaced.

The build-time verify block was written for this packaging task. The retained `imp_test.py` under `/opt/dsv41/src/miles/dsv41/tests/` is Liz's original import probe, fetched unchanged from the pinned repository.
