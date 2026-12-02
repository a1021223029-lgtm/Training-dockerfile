ARG BASE_IMAGE=rocm/sgl-dev:miles-rocm10-mi35x-20261117@sha256:643fcb97378ab456e6a06a34e02d850dccbfdc22ef2aa72d3c8098c53aa8afb1
FROM ${BASE_IMAGE}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Liz's original patches and the packaging entry points.
COPY patches/ /opt/dsv41/patches/
COPY scripts/ /opt/dsv41/scripts/
COPY tests/liz/ /opt/dsv41/tests/liz/

RUN python3 /opt/dsv41/scripts/apply_patches.py
# Verify patched sources and load both ionic/mlx5 userspace providers (no NIC required).
RUN python3 /opt/dsv41/scripts/verify.py

ENV DSV41_QUANT_MAP=/data/dsv41/v41_quant_map.json \
    PYTORCH_ALLOC_CONF=expandable_segments:False \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False

WORKDIR /root/miles
ENTRYPOINT []
CMD ["/bin/bash"]
