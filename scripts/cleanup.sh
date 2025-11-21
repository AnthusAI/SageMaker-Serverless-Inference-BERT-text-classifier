#!/bin/bash
# Cleanup SageMaker resources and S3 bucket

set -e

# Configuration
REGION="${AWS_REGION:-us-east-1}"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
BUCKET_NAME="sagemaker-bert-slang-${ACCOUNT_ID}-${REGION}"

echo "========================================"
echo "Cleanup SageMaker Resources"
echo "========================================"
echo ""
echo "This will delete:"
echo "  - SageMaker endpoint"
echo "  - S3 bucket: ${BUCKET_NAME}"
echo ""
read -p "Are you sure? (yes/no): " -r
echo

if [[ ! $REPLY =~ ^[Yy]es$ ]]; then
    echo "Cleanup cancelled."
    exit 0
fi

# Destroy CDK stack
echo "Step 1: Destroying CDK stack..."
cd cdk
cdk destroy --force
cd ..

# Delete S3 bucket
echo ""
echo "Step 2: Deleting S3 bucket..."
if aws s3 ls "s3://${BUCKET_NAME}" 2>&1 | grep -q 'NoSuchBucket'; then
    echo "  Bucket doesn't exist, skipping"
else
    aws s3 rm "s3://${BUCKET_NAME}" --recursive
    aws s3 rb "s3://${BUCKET_NAME}"
    echo "  ✓ Bucket deleted"
fi

echo ""
echo "========================================"
echo "✓ Cleanup complete!"
echo "========================================"

