FROM python:3.10-slim

WORKDIR /app

# Install dependency sistem minimal untuk OpenCV/komputasi gambar jika dibutuhkan
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Salin dan install library Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin seluruh kode, folder src/, dan folder models/
COPY . .

# Buka port 8081 sesuai ketentuan tugas
EXPOSE 8081

# Jalankan app.py menggunakan Streamlit pada port 8081
CMD ["streamlit", "run", "app.py", "--server.port=8081", "--server.address=0.0.0.0"]