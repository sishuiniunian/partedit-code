# Official image resolved and pinned during stage 3.
ARG BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee
FROM ${BASE_IMAGE}
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PART_EDIT_RESOURCES=/resources
WORKDIR /workspace/Part_Edit_Experiments
COPY requirements.lock.txt /opt/part-edit/requirements.lock.txt
RUN python -m pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    -r /opt/part-edit/requirements.lock.txt \
    && python -m pip check
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COPY . .
RUN python scripts/check_runtime.py --output /opt/part-edit/build-validation.json
CMD ["python", "scripts/check_runtime.py"]
