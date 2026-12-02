# Validation — 2026-12-02

- 21-line Dockerfile with local patches, scripts and the original Liz import probe copied into the image.
- PASS: all 21 vendored upstream files match their original pinned Git blobs; SHA256 and upstream paths are recorded in patches/UPSTREAM.json.
- Packaging-file whitespace checks exclude unchanged upstream files: unified diff context lines and the helper's original trailing blank line are preserved byte-for-byte rather than rewritten.
- PASS: all 20 packaged Python files parse; every Dockerfile COPY source exists in the declared directory build context.
- PASS: installer logic is unchanged from the preceding version except its patch-directory expression and docstring; verifier is unchanged.
- Earlier isolated execution of that installer against 20 original upstream input files reproduced all 23 reviewed final source hashes. This was not a Docker build against the full actual base image.
- NOT RUN: actual Docker build, GPU imports/operations, RDMA traffic, model loading and 4-node training.
- Source baseline caveat remains: SGLang/aiter inputs were reconstructed from upstream history near image build time; the actual build must confirm final-source compatibility.
- Runtime libionic remains inherited from the base; no replacement or invented download source has been added.

The packaging installer and verify script were written for this task. Files under patches/liz/ and tests/liz/ are copied unchanged from Liz's repository.
