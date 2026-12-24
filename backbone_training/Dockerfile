# Build with the repository root as context. Keep the original FLUX.1-Fill image independent.
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee AS common
ENV PARTEDIT_CONTAINER=1 ROOT=/resources DATA=/resources/data HF_HOME=/resources/hf \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID \
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
WORKDIR /workspace/partedit/backbone_training
RUN command -v flock && python -c 'import hashlib; assert hasattr(hashlib, "file_digest")'
ENTRYPOINT ["bash", "container.sh"]
CMD ["launch"]

FROM common AS local
ENV PROFILE=local
COPY backbone_training/requirements-sd.txt ./
RUN python -m pip install --no-cache-dir -r requirements-sd.txt
COPY backbone_training/*.py backbone_training/*.sh backbone_training/blender150.txt ./
RUN python -c 'from diffusers import AutoencoderKL, UNet2DConditionModel; from transformers import CLIPTextModel; import evaluate' \
    && bash container.sh plan && python test_runtime.py && bash test_docker.sh

FROM common AS remote
ENV PROFILE=remote PYTHONPATH=/workspace/partedit/vendor/DiffSynth-Studio
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu124 \
    -r requirements.txt bitsandbytes==0.48.2
COPY vendor/DiffSynth-Studio/diffsynth /workspace/partedit/vendor/DiffSynth-Studio/diffsynth
COPY vendor/DiffSynth-Studio/LICENSE /workspace/partedit/vendor/DiffSynth-Studio/LICENSE
COPY backbone_training/*.py backbone_training/*.sh backbone_training/blender150.txt ./
RUN python -c 'import evaluate, bitsandbytes; from diffsynth.pipelines import qwen_image, qwen_image_21, flux_image' \
    && bash container.sh plan && python test_runtime.py && bash test_docker.sh
