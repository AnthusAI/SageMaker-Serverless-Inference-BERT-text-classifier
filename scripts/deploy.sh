#!/bin/bash
# Deploy model to SageMaker Serverless Inference

set -e

# Configuration
REGION="${AWS_REGION:-us-east-1}"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
BUCKET_NAME="sagemaker-bert-slang-${ACCOUNT_ID}-${REGION}"

echo "========================================"
echo "Deploy to SageMaker Serverless"
echo "========================================"
echo ""
echo "Configuration:"
echo "  Region: $REGION"
echo "  Account: $ACCOUNT_ID"
echo "  Bucket: $BUCKET_NAME"
echo ""

# Check if model.tar.gz exists
if [ ! -f "model_artifacts/model.tar.gz" ]; then
    echo "Error: model_artifacts/model.tar.gz not found!"
    echo "Please package the model first: ./scripts/package_model.sh"
    exit 1
fi

# Create S3 bucket if it doesn't exist
echo "Step 1: Creating S3 bucket (if needed)..."
if aws s3 ls "s3://${BUCKET_NAME}" 2>&1 | grep -q 'NoSuchBucket'; then
    aws s3 mb "s3://${BUCKET_NAME}" --region "${REGION}"
    echo "  ✓ Bucket created"
else
    echo "  ✓ Bucket already exists"
fi

# Upload model to S3
echo ""
echo "Step 2: Uploading model to S3..."
aws s3 cp model_artifacts/model.tar.gz "s3://${BUCKET_NAME}/model.tar.gz"
echo "  ✓ Model uploaded"

# Deploy with CDK
echo ""
echo "Step 3: Deploying with CDK..."
cd cdk
cdk deploy -c model_data_url="s3://${BUCKET_NAME}/model.tar.gz" --require-approval never
cd ..

echo ""
echo "========================================"
echo "✓ Deployment complete!"
echo "========================================"
echo ""
echo "Test your endpoint:"
echo "  python tests/test_endpoint.py --endpoint-name bert-slang-serverless --region ${REGION}"

