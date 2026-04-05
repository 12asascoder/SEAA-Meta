FROM python:3.10-slim

WORKDIR /app

# Ensure lightweight containers by only installing necessary packages
COPY requirements.txt .
RUN pip install --no-cache-dir uvicorn fastapi pydantic requests openai

COPY . .

EXPOSE 7860

# Ensure the server boots < 30s by invoking uvicorn directly
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
