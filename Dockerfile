FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app

# Expose the Streamlit and OpenEnv ports
EXPOSE 8501 8000

# Make start script executable
RUN chmod +x start.sh

# Command to run both servers
CMD ["./start.sh"]