FROM python:3.12-slim

workdir /app

copy requirements.txt .

run pip install --no-cache-dir -r requirements.txt

copy . .

EXPOSE 8000

CMD ["python", "app.py"]