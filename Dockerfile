# The release builder, for a weekly run:
#   docker build -t radio2text-builder .
#   docker run --rm -e R2T_BUILD_TOKEN -e R2T_URL radio2text-builder [--dry-run …]
FROM python:3.12-slim
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock
COPY build_release.py .
RUN useradd --system builder
USER builder
ENTRYPOINT ["python", "build_release.py"]
