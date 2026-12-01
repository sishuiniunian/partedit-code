FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    NCCL_P2P_DISABLE=1 \
    NCCL_IB_DISABLE=1 \
    TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    PYTHONPATH=/workspace/partedit:/workspace/partedit/vendor/DiffSynth-Studio \
    PART_EDIT_RESOURCES=/resources

WORKDIR /workspace/partedit

COPY requirements.txt .
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    -r requirements.txt

COPY . .
RUN chmod +x run_all.sh && python -m unittest discover -s tests -v

CMD ["bash", "run_all.sh"]
