# Getting Started

Welcome to the SageMaker BERT Gen Z Slang Tone Classifier! This guide will help you get up and running quickly.

## What This Project Does

This project demonstrates how to:
1. Train a BERT model to classify Gen Z slang by tone
2. Deploy it to AWS SageMaker Serverless Inference
3. Make predictions via a REST API

**Example:**
- Input: `"Bro, this vibe is straight mid 😩"`
- Output: `frustrated` (with 87% confidence)

## Three Ways to Get Started

### Option 1: Quick Start (Recommended for First-Time Users)

Run the interactive quick start script:

```bash
./scripts/quickstart.sh
```

This will guide you through the entire process step-by-step.

### Option 2: Manual Step-by-Step

Follow the detailed tutorial in [README.md](README.md) for full control over each step.

### Option 3: Individual Scripts

Use helper scripts for specific tasks:

```bash
# Package the model
./scripts/package_model.sh

# Deploy to AWS
./scripts/deploy.sh

# Clean up resources
./scripts/cleanup.sh
```

## Prerequisites Checklist

Before you begin, make sure you have:

- [ ] Python 3.9 or higher installed
- [ ] AWS account with appropriate permissions
- [ ] AWS CLI installed and configured (`aws configure`)
- [ ] Node.js 14+ (for AWS CDK)
- [ ] 8GB+ RAM (for training)
- [ ] ~1 hour for training (or 15 minutes with GPU)

## Quick Commands Reference

```bash
# Setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Train
python src/training/train.py

# Test locally
python tests/test_local.py --test-handler

# Package
./scripts/package_model.sh

# Deploy
./scripts/deploy.sh

# Test endpoint
python tests/test_endpoint.py --endpoint-name bert-slang-serverless

# Cleanup
./scripts/cleanup.sh
```

## Project Structure Overview

```
.
├── README.md              # Comprehensive tutorial
├── AGENTS.md              # Guide for AI agents
├── GETTING_STARTED.md     # This file
├── src/
│   ├── training/          # Model training code
│   └── inference/         # SageMaker inference handler
├── cdk/                   # AWS infrastructure code
├── tests/                 # Testing scripts
└── scripts/               # Helper automation scripts
```

## What Gets Created in AWS

When you deploy, these resources are created:

1. **S3 Bucket**: Stores your model artifacts
2. **SageMaker Model**: References your trained model
3. **SageMaker Endpoint Config**: Serverless configuration
4. **SageMaker Endpoint**: The actual inference API
5. **IAM Roles**: Permissions for SageMaker

## Expected Costs

**Training**: Free (runs locally on your machine)

**SageMaker Serverless Inference** (us-east-1):
- ~$0.05 per 1,000 requests
- No charges when idle
- Perfect for intermittent or unpredictable traffic

**S3 Storage**: ~$0.023 per GB/month (model is ~500MB)

**Total for testing**: Usually < $1 if you clean up after testing

## Troubleshooting Quick Fixes

**Training fails with "Out of memory"**
- Reduce `batch_size` in `src/training/config.py` from 16 to 8

**CDK deploy fails**
- Run `cdk bootstrap` first
- Check AWS credentials: `aws sts get-caller-identity`

**Endpoint returns errors**
- Check logs: `aws logs tail /aws/sagemaker/Endpoints/bert-slang-serverless --follow`
- Verify model.tar.gz includes inference.py

**High latency**
- First request after idle has ~10-30s cold start (normal)
- Increase memory in `cdk/stacks/sagemaker_stack.py`

## Next Steps

After getting the basic example working:

1. **Experiment with predictions**: Try different Gen Z slang phrases
2. **Monitor performance**: Check CloudWatch metrics
3. **Customize the model**: Use your own dataset (see AGENTS.md)
4. **Optimize costs**: Adjust memory and concurrency settings
5. **Add features**: Implement batch processing, A/B testing, etc.

## Getting Help

- **Documentation**: See [README.md](README.md) for detailed instructions
- **AI Agents**: See [AGENTS.md](AGENTS.md) for modification guide
- **AWS Docs**: [SageMaker Serverless Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html)
- **Dataset**: [Gen Z Slang Dataset](https://huggingface.co/datasets/acader/genz-alpha-slangs)

## Important Reminders

1. **Clean up when done**: Run `./scripts/cleanup.sh` to avoid ongoing charges
2. **Monitor costs**: Check AWS Cost Explorer regularly
3. **Test locally first**: Always test with `test_local.py` before deploying
4. **Cold starts are normal**: First request after idle takes 10-30 seconds

---

**Ready to start?** Run `./scripts/quickstart.sh` and follow the prompts!

