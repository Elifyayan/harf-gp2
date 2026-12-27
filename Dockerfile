FROM python:3.11-slim
RUN useradd -m -u 1000 user
ENV MALLOC_ARENA_MAX=2 HF_HUB_DISABLE_XET=1 HOME=/home/user PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /home/user/app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && pip install --no-cache-dir starlette uvicorn huggingface_hub numpy opencv-python-headless Pillow fonttools
COPY --chown=user:user app.py engine.py index.html manifest.webmanifest sw.js apple-touch-icon.png icon-192.png icon-512.png ./
USER user
EXPOSE 10000
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","10000","--workers","1","--no-access-log","--limit-concurrency","12"]
