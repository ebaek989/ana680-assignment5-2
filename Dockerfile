FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        sagemaker-training \
        scikit-learn==1.3.2 \
        pandas \
        numpy \
        joblib

COPY train.py /opt/ml/code/train.py
ENV SAGEMAKER_PROGRAM train.py