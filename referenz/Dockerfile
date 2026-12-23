FROM python:3.14-slim AS audio
RUN apt-get update && apt-get install -y --no-install-recommends g++
RUN python -m pip wheel --no-cache-dir --wheel-dir /wheels pymicro-vad==1.0.1 pyspeex-noise==1.0.2

FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
RUN python -m pip install --no-cache-dir --prefer-binary homeassistant==2026.12.3 wyoming==1.11.0
RUN python -m venv /opt/vivian && /opt/vivian/bin/python -m pip install --no-cache-dir --only-binary=:all: "numpy>=2,<3" espeakng-loader==0.2.4 wyoming==1.12.0
COPY --from=audio /wheels /wheels
RUN python -m pip install --no-cache-dir gazetteer-matcher==1.1.0 hassil==3.13.1 home-assistant-intents==2026.12.1 /wheels/*.whl
RUN python -m pip install --no-cache-dir mutagen==1.48.1 ha-ffmpeg==3.2.2 aiohasupervisor==0.11.0
RUN python -c "from homeassistant.components.wyoming.tts import WyomingTtsProvider"
USER 65534:65534
WORKDIR /tmp
