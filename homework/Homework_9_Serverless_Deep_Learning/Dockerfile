FROM public.ecr.aws/lambda/python:3.13
COPY requirements-lambda.txt .
RUN pip install --no-cache-dir -r requirements-lambda.txt
COPY hair_classifier_v1.onnx hair_classifier_v1.onnx.data lambda_function.py ./
CMD ["lambda_function.lambda_handler"]
