FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt pyproject.toml README.md LICENSE ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .
COPY app.py ./
COPY views/ views/
COPY data/ data/
COPY static/ static/
COPY .streamlit/ .streamlit/
RUN useradd --create-home lab
USER lab
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
