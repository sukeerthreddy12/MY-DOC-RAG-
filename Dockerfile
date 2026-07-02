FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
COPY main.py data_loader.py vector_db.py custom_types.py streamlit_app.py ./

RUN pip install --no-cache-dir .

RUN mkdir -p /app/uploads

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
