FROM python:3.11-slim

ENV TASK_TYPE=cbct
ENV EXECUTE_IN_DOCKER=1
ENV PYTHONUNBUFFERED=1

# Grand Challenge requires non-root execution.
RUN groupadd -r algorithm && useradd -m --no-log-init -r -g algorithm algorithm \
 && mkdir -p /opt/algorithm /input /output \
 && chown algorithm:algorithm /opt/algorithm /input /output

WORKDIR /opt/algorithm

COPY requirements.txt /opt/algorithm/

# GPU-enabled PyTorch 2.4.0 (CUDA 12.1, compatible with T4 drivers) installed in one pass so timm never upgrades torch to cu13.
RUN (pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu121 \
        torch==2.4.0+cu121 torchvision==0.19.0+cu121 -r requirements.txt \
     || pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
        --extra-index-url https://download.pytorch.org/whl/cu121 \
        torch==2.4.0+cu121 torchvision==0.19.0+cu121 -r requirements.txt)

COPY --chown=algorithm:algorithm .env /opt/algorithm/
COPY --chown=algorithm:algorithm base_algorithm.py /opt/algorithm/
COPY --chown=algorithm:algorithm algorithm.py /opt/algorithm/
COPY --chown=algorithm:algorithm process.py /opt/algorithm/
COPY --chown=algorithm:algorithm models /opt/algorithm/models

RUN chmod -R a+rX /opt/algorithm

USER algorithm

ENTRYPOINT ["python", "-m", "process"]
