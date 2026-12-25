FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e . && useradd --create-home app \
    && mkdir data && chown app data
USER app
EXPOSE 8321
CMD ["uvicorn", "ivm.server:app", "--host", "0.0.0.0", "--port", "8321"]
