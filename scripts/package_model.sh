#!/bin/bash
# Package model artifacts for SageMaker deployment

set -e

echo "================================"
echo "Packaging Model for SageMaker"
echo "================================"

# Check if model_artifacts directory exists
if [ ! -d "model_artifacts" ]; then
    echo "Error: model_artifacts directory not found!"
    echo "Please train the model first: python src/training/train.py"
    exit 1
fi

echo ""
echo "Step 1: Creating code directory structure..."
mkdir -p model_artifacts/code
cp src/inference/inference.py model_artifacts/code/
cp src/inference/requirements.txt model_artifacts/code/

echo "Step 2: Creating model.tar.gz..."
cd model_artifacts
tar -czf model.tar.gz code/ *.json *.txt *.safetensors 2>/dev/null || tar -czf model.tar.gz code/ *.json *.txt *.bin
cd ..

echo ""
echo "✓ Model packaged successfully!"
echo "  Location: model_artifacts/model.tar.gz"
echo ""
echo "Next steps:"
echo "  1. Upload to S3: aws s3 cp model_artifacts/model.tar.gz s3://YOUR-BUCKET/model.tar.gz"
echo "  2. Deploy with CDK: cd cdk && cdk deploy -c model_data_url=s3://YOUR-BUCKET/model.tar.gz"

