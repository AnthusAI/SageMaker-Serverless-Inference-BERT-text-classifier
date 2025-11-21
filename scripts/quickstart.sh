#!/bin/bash
# Quick start script - runs the entire workflow

set -e

echo "========================================"
echo "SageMaker BERT Slang Classifier"
echo "Quick Start Guide"
echo "========================================"
echo ""
echo "This script will guide you through:"
echo "  1. Setting up the environment"
echo "  2. Training the model"
echo "  3. Testing locally"
echo "  4. Packaging for SageMaker"
echo "  5. Deploying to AWS"
echo ""
read -p "Press Enter to continue or Ctrl+C to cancel..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo ""
    echo "Step 1: Creating virtual environment..."
    python3 -m venv venv
    echo "  ✓ Virtual environment created"
fi

echo ""
echo "Step 2: Activating virtual environment..."
source venv/bin/activate
echo "  ✓ Virtual environment activated"

echo ""
echo "Step 3: Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "  ✓ Dependencies installed"

echo ""
echo "Step 4: Training the model..."
echo "  (This may take 30-60 minutes on CPU, 10-15 minutes on GPU)"
echo ""
read -p "Start training? (yes/no): " -r
if [[ $REPLY =~ ^[Yy]es$ ]]; then
    python src/training/train.py
    echo ""
    echo "  ✓ Training complete!"
else
    echo "  Skipping training. Make sure you have trained model in model_artifacts/"
fi

echo ""
echo "Step 5: Testing model locally..."
read -p "Run local tests? (yes/no): " -r
if [[ $REPLY =~ ^[Yy]es$ ]]; then
    python tests/test_local.py --test-handler
    echo ""
    echo "  ✓ Local tests passed!"
else
    echo "  Skipping local tests"
fi

echo ""
echo "Step 6: Packaging model for SageMaker..."
./scripts/package_model.sh

echo ""
echo "Step 7: Deploying to AWS..."
echo "  This will:"
echo "    - Create an S3 bucket"
echo "    - Upload the model"
echo "    - Deploy SageMaker Serverless endpoint"
echo ""
read -p "Deploy to AWS? (yes/no): " -r
if [[ $REPLY =~ ^[Yy]es$ ]]; then
    ./scripts/deploy.sh
    echo ""
    echo "  ✓ Deployment complete!"
    
    echo ""
    echo "Step 8: Testing the endpoint..."
    read -p "Test the deployed endpoint? (yes/no): " -r
    if [[ $REPLY =~ ^[Yy]es$ ]]; then
        REGION="${AWS_REGION:-us-east-1}"
        python tests/test_endpoint.py --endpoint-name bert-slang-serverless --region "${REGION}"
    fi
else
    echo "  Skipping deployment"
fi

echo ""
echo "========================================"
echo "✓ Quick start complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo "  - Test endpoint: python tests/test_endpoint.py"
echo "  - View logs: aws logs tail /aws/sagemaker/Endpoints/bert-slang-serverless --follow"
echo "  - Cleanup: ./scripts/cleanup.sh"
echo ""
echo "For more information, see README.md"

