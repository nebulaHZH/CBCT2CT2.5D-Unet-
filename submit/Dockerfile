FROM python:3.11-slim

ENV TASK_TYPE=cbct
ENV EXECUTE_IN_DOCKER=1
ENV PYTHONUNBUFFERED=1

# Grand Challenge rejects images that run as root (config.User must be a non-root user).
RUN groupadd -r algorithm && useradd -m --no-log-init -r -g algorithm algorithm \
 && mkdir -p /opt/algorithm /input /output \
 && chown algorithm:algorithm /opt/algorithm /input /output

WORKDIR /opt/algorithm

COPY requirements.txt /opt/algorithm/

# CPU-only torch: ~90 slices at 256x256 takes about 30 s per case, far inside the
# 15 min budget, and it keeps the image small.
RUN pip install --no-cache-dir \
        torch==2.4.0+cpu torchvision==0.19.0+cpu \
        --index-url https://download.pytorch.org/whl/cpu \
 && (pip install --no-cache-dir -r requirements.txt \
     || pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt)

COPY --chown=algorithm:algorithm .env /opt/algorithm/
COPY --chown=algorithm:algorithm base_algorithm.py /opt/algorithm/
COPY --chown=algorithm:algorithm algorithm.py /opt/algorithm/
COPY --chown=algorithm:algorithm process.py /opt/algorithm/
COPY --chown=algorithm:algorithm models /opt/algorithm/models

RUN chmod -R a+rX /opt/algorithm

USER algorithm

ENTRYPOINT ["python", "-m", "process"]
