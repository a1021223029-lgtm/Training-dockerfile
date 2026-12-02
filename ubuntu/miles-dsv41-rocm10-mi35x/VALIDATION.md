# Validation — 2026-12-02

- Short Dockerfile with local patches, scripts and the original Liz import probe copied into the image.
- PASS: all 21 vendored upstream files match their original pinned Git blobs; SHA256 and upstream paths are recorded in patches/UPSTREAM.json.
- Packaging-file whitespace checks exclude unchanged upstream files: unified diff context lines and the helper's original trailing blank line are preserved byte-for-byte rather than rewritten.
- PASS: all 20 packaged Python files parse; every Dockerfile COPY source exists in the declared directory build context.
- PASS: installer logic is unchanged from the preceding version except its patch-directory expression and docstring. The verifier now additionally loads both RDMA userspace provider libraries.
- Earlier isolated execution of that installer against 20 original upstream input files reproduced all 23 reviewed final source hashes. This was not a Docker build against the full actual base image.
- USER-REPORTED PASS: Docker build, patch application and 23-source verify; image ID f78cbbc8f7179d8e7b157f2a045229f8f5570a67947fbdce145d9a0aae773b13.
- USER-REPORTED PASS: Liz import probe and 8 MI350X GPUs performing small matrix calculations and FP8/FP4 helper calls.
- PASS: executed the updated verifier in that existing image using a temporary CPU-only container with no GPU/RDMA devices mapped. All 23 source files and both provider loads passed. The image has not been rebuilt to persist the updated verifier yet.
- Observed ionic provider: libionic.so.1.0.54.0-149.g3304be71, package libionic1 54.0-149.g3304be71; mlx5 provider: libmlx5.so.1.24.50.0 from ibverbs-providers 50.0-2ubuntu0.2. Both rdmav34 provider plugins load successfully alongside libibverbs.so.1.
- NOT RUN: ionic host/device attachment, actual RDMA traffic, model loading and 4-node training. Library coexistence/linkage does not establish host-driver/firmware compatibility or network functionality.
- Runtime libionic remains inherited from the base; no replacement or invented download source has been added.

The packaging installer and verify script were written for this task. Files under patches/liz/ and tests/liz/ are copied unchanged from Liz's repository.
