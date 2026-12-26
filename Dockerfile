FROM python:3.12-slim
WORKDIR /project

# Big LaMa at half size, the file Hamza made in restoration.ipynb
ADD --checksum=sha256:fdc611b4135772b07e7c37b0f6adc80d00971f08fdae3536b0ec6645e8d70a22 --chmod=644 \
    https://drive.usercontent.google.com/download?id=1PTrxoZULjrjj5YBn-JJdLML5TzYOIl7D&confirm=t big-lama-half.pt
ENV LAMA_MODEL=/project/big-lama-half.pt PYTHONUNBUFFERED=1

COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir torch==2.16.0 torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r app/requirements.txt

COPY flatten.py finetuned_attention_unet.pt best_colorization_model.pth my_simple_srcnn.pth ./
COPY app app

USER nobody
WORKDIR /project/app
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--limit-concurrency", "20"]
