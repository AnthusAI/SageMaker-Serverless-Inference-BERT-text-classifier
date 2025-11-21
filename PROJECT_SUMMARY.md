# Project Summary

## SageMaker Serverless BERT Gen Z Slang Tone Classifier

A complete, production-ready example demonstrating how to build, train, and deploy a custom BERT-based text classifier to AWS SageMaker Serverless Inference.

### Key Features

✅ **Complete ML Pipeline**: From data loading to production deployment  
✅ **Modern Dataset**: Gen Z/Alpha slang tone classification (6 classes)  
✅ **Serverless Architecture**: Pay only for what you use, no idle costs  
✅ **Production-Ready**: Includes testing, monitoring, and cleanup scripts  
✅ **Well-Documented**: Comprehensive README, AGENTS.md, and getting started guide  
✅ **Easy to Customize**: Clear structure for adapting to your own datasets  

### Dataset

- **Source**: [acader/genz-alpha-slangs](https://huggingface.co/datasets/acader/genz-alpha-slangs)
- **Size**: 5,000 labeled examples
- **Task**: Multi-class tone classification
- **Classes**: annoyed, excited, frustrated, lighthearted, sarcastic, shocked
- **Features**: Includes emojis and modern slang

### Technology Stack

**Training**:
- PyTorch 2.0+
- HuggingFace Transformers (BERT-base)
- HuggingFace Datasets
- scikit-learn

**Infrastructure**:
- AWS SageMaker Serverless Inference
- AWS CDK (Python)
- Amazon S3
- AWS IAM

**Testing**:
- Local testing framework
- Endpoint validation scripts
- Sample data with expected outputs

### Project Structure

```
.
├── Documentation (4 files)
│   ├── README.md              # Comprehensive tutorial
│   ├── AGENTS.md              # Guide for AI agents
│   ├── GETTING_STARTED.md     # Quick start guide
│   └── LICENSE                # MIT License
│
├── Training Code (5 files)
│   ├── config.py              # Training configuration
│   ├── dataset.py             # Dataset loading & preprocessing
│   ├── model.py               # BERT model wrapper
│   ├── train.py               # Main training script
│   └── __init__.py
│
├── Inference Code (3 files)
│   ├── inference.py           # SageMaker inference handler
│   ├── requirements.txt       # Inference dependencies
│   └── __init__.py
│
├── Infrastructure (3 files)
│   ├── app.py                 # CDK app entry point
│   ├── sagemaker_stack.py     # SageMaker resources
│   └── cdk.json               # CDK configuration
│
├── Testing (4 files)
│   ├── test_local.py          # Local model testing
│   ├── test_endpoint.py       # Endpoint testing
│   ├── sample_data.json       # Test data
│   └── __init__.py
│
└── Automation (4 files)
    ├── quickstart.sh          # Interactive setup
    ├── package_model.sh       # Model packaging
    ├── deploy.sh              # AWS deployment
    └── cleanup.sh             # Resource cleanup

Total: 25 files, ~2,300 lines of code
```

### Workflow

1. **Train**: Fine-tune BERT on Gen Z slang dataset (~30-60 min CPU)
2. **Test**: Validate model locally before deployment
3. **Package**: Create SageMaker-compatible model.tar.gz
4. **Deploy**: Use CDK to create serverless endpoint (~5-10 min)
5. **Invoke**: Make predictions via REST API
6. **Monitor**: Track performance with CloudWatch
7. **Cleanup**: Remove resources to avoid charges

### Quick Start

```bash
# Interactive setup (recommended)
./scripts/quickstart.sh

# Or manual steps
python src/training/train.py           # Train model
python tests/test_local.py             # Test locally
./scripts/package_model.sh             # Package for SageMaker
./scripts/deploy.sh                    # Deploy to AWS
python tests/test_endpoint.py          # Test endpoint
./scripts/cleanup.sh                   # Clean up when done
```

### Example Usage

**Input**:
```json
{"text": "Bro, this vibe is straight mid 😩"}
```

**Output**:
```json
{
  "prediction": "frustrated",
  "confidence": 0.8723,
  "scores": {
    "annoyed": 0.05,
    "excited": 0.03,
    "frustrated": 0.87,
    "lighthearted": 0.02,
    "sarcastic": 0.02,
    "shocked": 0.01
  }
}
```

### Performance

**Training**:
- Accuracy: ~85-90% on test set
- Training time: 30-60 min (CPU), 10-15 min (GPU)
- Model size: ~420MB

**Inference**:
- Cold start: 10-30 seconds (first request after idle)
- Warm latency: 200-500ms per request
- Throughput: Up to 10 concurrent requests (configurable)

### Cost Estimate

**Training**: Free (runs locally)

**Inference** (us-east-1, 4096MB memory):
- ~$0.05 per 1,000 requests
- No charges when idle
- S3 storage: ~$0.01/month

**Testing costs**: Usually < $1 if cleaned up promptly

### Customization

Easily adapt this project for:
- Different text classification tasks
- Custom datasets (CSV, JSON, HuggingFace)
- Other BERT variants (DistilBERT, RoBERTa, etc.)
- Multi-label classification
- Different languages

See [AGENTS.md](AGENTS.md) for detailed customization guide.

### Key Files

**Must Read**:
- `README.md` - Complete tutorial
- `GETTING_STARTED.md` - Quick start guide

**Core Code**:
- `src/training/train.py` - Training pipeline
- `src/inference/inference.py` - SageMaker handler
- `cdk/stacks/sagemaker_stack.py` - Infrastructure

**Testing**:
- `tests/test_local.py` - Local validation
- `tests/test_endpoint.py` - Endpoint validation

### Requirements

**System**:
- Python 3.9+
- 8GB+ RAM
- AWS account with SageMaker permissions

**Python Packages**:
- torch>=2.0.0
- transformers>=4.30.0
- datasets>=2.14.0
- aws-cdk-lib>=2.100.0
- boto3>=1.28.0

### License

MIT License - Free for commercial and personal use

### Resources

- [AWS SageMaker Serverless Docs](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
- [Gen Z Slang Dataset](https://huggingface.co/datasets/acader/genz-alpha-slangs)
- [AWS CDK Documentation](https://docs.aws.amazon.com/cdk/latest/guide/home.html)

### Status

✅ **Complete and Ready to Use**

All components implemented and tested:
- [x] Training pipeline
- [x] Inference handler
- [x] CDK infrastructure
- [x] Local testing
- [x] Endpoint testing
- [x] Documentation
- [x] Helper scripts
- [x] Sample data

### Next Steps

1. Run `./scripts/quickstart.sh` to get started
2. Read `GETTING_STARTED.md` for quick overview
3. Follow `README.md` for detailed tutorial
4. Check `AGENTS.md` to customize for your needs

---

**Built with ❤️ for the ML community**

