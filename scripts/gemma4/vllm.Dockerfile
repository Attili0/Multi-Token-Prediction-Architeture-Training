# Official vLLM image plus bitsandbytes (not shipped in it), installed from a wheel downloaded beforehand into the
# build context:  docker build -f scripts/gemma4/vllm.Dockerfile -t gemma4-mtp-vllm:0.35.0-bnb <dir with the wheel>
FROM vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
COPY bitsandbytes-0.50.2-py3-none-manylinux_2_24_x86_64.whl /tmp/
RUN python3 -m pip install --no-deps --no-index /tmp/bitsandbytes-0.50.2-py3-none-manylinux_2_24_x86_64.whl \
    || uv pip install --system --no-deps --offline /tmp/bitsandbytes-0.50.2-py3-none-manylinux_2_24_x86_64.whl
