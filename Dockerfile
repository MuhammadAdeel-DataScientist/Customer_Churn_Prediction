# ==============================
# #  Customer Churn Prediction App
# # ==============================

# # Use official Python image
# FROM python:3.11-slim

# # Set working directory
# WORKDIR /app

# # Copy project files
# COPY . /app

# # Install dependencies
# RUN pip install --no-cache-dir -r requirements.txt

# # Expose Streamlit (8501) and FastAPI (8000) ports
# EXPOSE 8501
# EXPOSE 8000

# # Set environment variables
# ENV PYTHONUNBUFFERED=1
# ENV STREAMLIT_SERVER_PORT=8501
# ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0

# # Start both Streamlit and FastAPI
# CMD ["bash", "-c", "uvicorn api.main:app --host 0.0.0.0 --port 8000 & streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0"]

# ==============================
#  Customer Churn Prediction App
# ==============================

FROM python:3.11-slim

WORKDIR /app

# Copy files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Expose ports
EXPOSE 8501
EXPOSE 8000

# Railway uses PORT environment variable
ENV PORT=8000

# Start both services
CMD bash -c "uvicorn api.main:app --host 0.0.0.0 --port 8000 & streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true"