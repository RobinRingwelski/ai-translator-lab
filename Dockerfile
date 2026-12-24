# The interface, on the processor only: small, and it leaves the graphics card free.
FROM python:3.14-slim
WORKDIR /app
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN grep -v pytest requirements.txt > needed.txt && pip install --no-cache-dir -r needed.txt
COPY experiments experiments
COPY interface interface
# In a container the page must listen on all its addresses. compose.yaml only opens it to this computer.
ENV LISTEN=0.0.0.0 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --no-create-home lab
USER lab
EXPOSE 8123
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --start-interval=3s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8123/', timeout=4)"]
CMD ["python", "interface/server.py"]
