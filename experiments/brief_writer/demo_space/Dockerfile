# The vLLM build every measured Inkling-2-Mini result of this project was served on.
FROM vllm/vllm-openai@sha256:eaa63fd6ee3aac77f3158e80ed79ec425db3a53f7cd666bf1954e96abfaf19a7

# Gradio is installed against the image's frozen packages, so vLLM's own dependencies (loguru included) stay as
# built.
RUN python3 -m pip freeze > /tmp/frozen.txt \
    && python3 -m pip install --no-cache-dir -c /tmp/frozen.txt gradio==6.33.0 \
    && python3 -c "import gradio, loguru, vllm; print(gradio.__version__, vllm.__version__)"

# Spaces run the container as user 1000; every cache goes under a writable home, the compile and JIT caches under
# ~/.cache so one bundle carries them to the next boot.
ENV HOME=/tmp/home \
    HF_HOME=/tmp/home/hf \
    DEMO_STORE=/tmp/demo \
    TRITON_CACHE_DIR=/tmp/home/.cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/tmp/home/.cache/inductor \
    HF_XET_HIGH_PERFORMANCE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY --chown=1000 . /app
ENTRYPOINT []
CMD ["python3", "app.py"]
