# SageMaker Serverless Inference BERT Text Classifier

**TL;DR**: This project demonstrates how to deploy a custom-trained BERT model to AWS SageMaker Serverless Inference—essentially **Lambda for machine learning**. Train locally, upload to S3, deploy with one command, and pay only for actual inference time. Perfect for smaller models (like BERT-base) that don't need GPUs and can tolerate cold starts.

## 💡 Why This Matters

**SageMaker Serverless Inference is Lambda for ML models.** Instead of managing Kubernetes clusters or paying for 24/7 EC2 instances, you get:

- ✅ **Scale to Zero**: No requests = $0 cost
- ✅ **Auto-scaling**: Handles 0 to 10+ concurrent requests automatically  
- ✅ **Simple Deployment**: Upload model to S3, run `cdk deploy`, done
- ✅ **Pay Per Use**: ~$0.000025 per inference (4GB memory, 100ms)

**The Tradeoff**: Cold starts take 30-60 seconds on first request. If you can tolerate that latency, you get an incredibly cost-effective way to run custom models in production without the operational overhead of managing infrastructure.

### Who Should Use This

**✅ Great For:**
- Smaller models that fit in 6GB memory (BERT-base, DistilBERT, small CNNs)
- CPU-friendly inference (no GPU required)
- Variable or unpredictable traffic patterns
- Cost-sensitive applications where you want to avoid paying for idle time
- Prototypes and MVPs that need production-grade infrastructure

**❌ Not Ideal For:**
- Large language models (billions of parameters, GPU requirements)
- Ultra-low latency requirements (<100ms)
- Sustained high-volume traffic (use provisioned endpoints instead)
- Real-time applications that can't tolerate cold starts

### The MLOps + DevOps Reality

When you deploy a traditional microservice, you're managing a single lifecycle: write code, test it, deploy it, monitor it. It's straightforward because you're only dealing with software.

**Traditional Microservice (DevOps Only):**

```mermaid
graph LR
    A1[Write Code] --> A2[Unit Tests] --> A3[CI/CD] --> A4[Deploy] --> A5[Monitor]
    
    style A1 fill:#87CEEB
    style A4 fill:#90EE90
```

But machine learning adds a completely separate lifecycle on top. Now you're managing both the software infrastructure *and* the model itself. This is why ML deployments are roughly twice as complex as traditional deployments—you have two parallel tracks that need to stay synchronized.

**ML Microservice (DevOps + MLOps):**

```mermaid
graph LR
    B1[Collect Data] --> B2[Train Model] --> B3[Evaluate Performance] --> B4[Register Model] --> B5[Upload to S3]
    
    C1[Write Inference Code] --> C2[Package with Model] --> C3[CI/CD] --> C4[Deploy Infrastructure] --> C5[Monitor Model & Infrastructure]
    
    B5 -.->|Combines with| C2
    
    style B1 fill:#FFB6C1
    style B3 fill:#FFD700
    style C1 fill:#87CEEB
    style C4 fill:#90EE90
```

The **MLOps lifecycle** (top track) manages the model: collecting training data, training the model, evaluating its accuracy, and registering the best-performing version. This uses different tools and metrics than traditional software development—evaluations instead of unit tests, model registries instead of artifact repositories, accuracy metrics instead of code coverage.

The **DevOps lifecycle** (bottom track) manages the infrastructure: writing the inference handler code, packaging everything together, deploying the SageMaker endpoint with CDK, and monitoring the service. This is similar to deploying any microservice, but with the added complexity of ensuring the model and infrastructure stay compatible.

The two lifecycles converge at the packaging step, where you combine the trained model with the inference code into a single deployable artifact. From that point forward, you need to manage both model drift (is the model's accuracy degrading over time?) and infrastructure concerns (is the endpoint healthy? are we within budget?) simultaneously.

This tutorial walks you through both lifecycles end-to-end. You'll train a BERT model locally and evaluate its performance (achieving 93.2% accuracy on held-out data), then package it with custom inference code, deploy the complete infrastructure using AWS CDK, and test the live endpoint. By the end, you'll understand both the ML side (training, evaluation, model versioning) and the DevOps side (infrastructure as code, deployment, monitoring) of putting a custom model into production.

## 🎯 What You'll Build

- **Custom BERT Model**: Fine-tuned on IMDB movie reviews for binary sentiment classification
- **Serverless Deployment**: Pay-per-use inference with automatic scaling
- **Production-Ready**: Complete with packaging, testing, and monitoring
- **Infrastructure as Code**: AWS CDK for reproducible deployments
- **93.2% Validation Accuracy**: Proven model performance on held-out data

## 📋 Prerequisites

- **AWS Account** with CLI configured (`aws configure`)
- **Python 3.9+** installed
- **Node.js 14+** for AWS CDK
- **AWS CDK** installed: `npm install -g aws-cdk`
- **Sufficient AWS Permissions** for SageMaker, S3, IAM, and CloudFormation

## 🏗️ Architecture

This project follows a three-phase workflow: **local development**, **cloud deployment**, and **production inference**. You train the model on your machine, package it with inference code, deploy to AWS using CDK, and then make predictions via a serverless REST API.

```mermaid
graph LR
    subgraph "Local Development"
        A[IMDB Dataset<br/>HuggingFace] --> B[Training Script<br/>train.py]
        B --> C[Fine-tuned BERT<br/>93.2% Accuracy]
        C --> D[Package Script<br/>package_model.sh]
        D --> E[model.tar.gz<br/>+ inference.py]
    end
    
    subgraph "AWS Cloud"
        E --> F[S3 Bucket<br/>Model Storage]
        F --> G[CDK Deploy<br/>Infrastructure as Code]
        G --> H[SageMaker Model<br/>PyTorch 2.3 Container]
        H --> I[Serverless Endpoint<br/>4GB Memory, Max 10 Concurrent]
    end
    
    subgraph "Production Use"
        I --> J[REST API<br/>JSON Input/Output]
        J --> K[Client Applications<br/>Web, Mobile, etc.]
    end
    
    style C fill:#90EE90
    style I fill:#87CEEB
    style J fill:#FFD700
```

**Key Components:**

- **Local Development**: Train BERT on IMDB reviews, achieving 93.2% validation accuracy. Package the model with custom inference code into a SageMaker-compatible archive.

- **AWS Cloud**: Upload model artifacts to S3, then use AWS CDK to provision all infrastructure (IAM roles, SageMaker model, endpoint configuration, and serverless endpoint) with a single command.

- **Production Use**: The serverless endpoint automatically scales from 0 to 10 concurrent requests, charging only for actual inference time. First request takes 30-60 seconds (cold start), subsequent requests complete in under 1 second.

### How Requests Work

When a client sends text for classification, the request flows through SageMaker's inference pipeline. The first request triggers a "cold start" where the container initializes and loads the model. Subsequent requests are fast because the container stays warm.

```mermaid
sequenceDiagram
    participant Client
    participant SageMaker Endpoint
    participant Model Container
    participant BERT Model
    
    Client->>SageMaker Endpoint: POST {"text": "Great movie!"}
    
    alt Cold Start (First Request)
        SageMaker Endpoint->>Model Container: Initialize Container
        Model Container->>Model Container: Install dependencies<br/>(transformers, etc.)
        Model Container->>BERT Model: Load model.safetensors<br/>Load tokenizer
        Note over Model Container,BERT Model: ~30-60 seconds
    end
    
    SageMaker Endpoint->>Model Container: input_fn(request_body)
    Model Container->>Model Container: Parse JSON
    
    Model Container->>BERT Model: Tokenize text
    BERT Model->>BERT Model: Run inference<br/>(forward pass)
    BERT Model->>Model Container: Logits [0.001, 0.999]
    
    Model Container->>Model Container: predict_fn()<br/>Apply softmax
    Model Container->>Model Container: output_fn()<br/>Format response
    
    Model Container->>SageMaker Endpoint: {"prediction": "positive",<br/>"confidence": 0.999}
    SageMaker Endpoint->>Client: HTTP 200 + JSON Response
    
    Note over Client,BERT Model: Subsequent requests: <1 second
```

**Request Flow Explained:**

1. **Cold Start (First Request Only)**: SageMaker spins up a container, installs Python dependencies from `code/requirements.txt`, and loads the 400MB BERT model into memory. This takes 30-60 seconds but only happens once.

2. **Input Processing**: The `input_fn()` function in `inference.py` parses the incoming JSON and extracts the text field.

3. **Tokenization**: Text is converted to token IDs using BERT's vocabulary (e.g., "Great movie!" → `[101, 2307, 3185, 102]`).

4. **Inference**: The BERT model processes tokens through 12 transformer layers, producing raw logits for each class.

5. **Output Formatting**: Logits are converted to probabilities via softmax, and `output_fn()` formats the response as JSON with prediction label and confidence score.

6. **Warm Requests**: After the first request, the container stays alive for several minutes. Subsequent requests skip the cold start and complete in under 1 second.

## 🚀 Quick Start

### Step 1: Clone and Setup

```bash
git clone <your-repo>
cd Serverless-Sagemaker-text-classifier-example

# Install training dependencies
pip install -r requirements.txt

# Install CDK dependencies
cd cdk
pip install -r requirements.txt
cd ..
```

### Step 2: Train the Model

Train a BERT model on the IMDB sentiment dataset:

```bash
python src/training/train.py
```

**Expected Output:**
```
🚀 Starting Training
==================================================
Configuration:
  Model: bert-base-uncased
  Dataset: imdb
  Epochs: 3
  Batch Size: 16
  Learning Rate: 2e-05
  Device: mps (Apple Silicon GPU)

📊 Loading IMDB Dataset...
✓ Dataset loaded: 25,000 train, 2,500 validation

🏋️ Training Progress:
Epoch 1/3: 100%|████████████| 1563/1563 [12:34<00:00, 2.07it/s]
  Train Loss: 0.2341, Train Acc: 90.5%
  Val Loss: 0.1823, Val Acc: 92.8%

Epoch 2/3: 100%|████████████| 1563/1563 [12:28<00:00, 2.09it/s]
  Train Loss: 0.1456, Train Acc: 94.2%
  Val Loss: 0.1712, Val Acc: 93.1%

Epoch 3/3: 100%|████████████| 1563/1563 [12:31<00:00, 2.08it/s]
  Train Loss: 0.0892, Train Acc: 96.8%
  Val Loss: 0.1689, Val Acc: 93.2%

✅ Training Complete!
📁 Model saved to: model_artifacts/
```

### Step 3: Test Locally

Before deploying to AWS, verify the model works locally:

```bash
python tests/test_local.py
```

**Expected Output:**
```
======================================================================
Testing Local Inference
======================================================================

✓ Model loaded successfully
✓ Test 1 - Positive review: positive (99.8% confidence)
✓ Test 2 - Negative review: negative (99.9% confidence)
✓ Test 3 - Mixed review: negative (99.4% confidence)

======================================================================
✅ All local tests passed!
======================================================================
```

### Step 4: Package for SageMaker

Package the model with inference code and dependencies:

```bash
bash scripts/package_model.sh
```

This creates `model_artifacts/model.tar.gz` with the following structure:
```
model.tar.gz
├── code/
│   ├── inference.py        # SageMaker inference handler
│   └── requirements.txt    # Runtime dependencies
├── config.json             # Model configuration
├── model.safetensors       # Trained weights
├── tokenizer_config.json   # Tokenizer settings
└── vocab.txt              # BERT vocabulary
```

### Step 5: Upload to S3

Upload the packaged model to S3:

```bash
# The CDK stack will create the bucket automatically, or specify your own
aws s3 cp model_artifacts/model.tar.gz s3://YOUR-BUCKET-NAME/model.tar.gz
```

### Step 6: Deploy with CDK

Deploy the SageMaker Serverless Inference endpoint:

```bash
cd cdk

# Bootstrap CDK (first time only)
cdk bootstrap

# Deploy the stack
cdk deploy -c model_data_url=s3://YOUR-BUCKET-NAME/model.tar.gz
```

**Deployment Output:**
```
✨  Synthesis time: 3.21s

SageMakerBertSlangStack: deploying... [1/1]
SageMakerBertSlangStack: creating CloudFormation changeset...

 ✅  SageMakerBertSlangStack

✨  Deployment time: 198.58s

Outputs:
SageMakerBertSlangStack.EndpointName = bert-slang-serverless
SageMakerBertSlangStack.SageMakerRoleArn = arn:aws:iam::XXXX:role/...

Stack ARN:
arn:aws:cloudformation:us-east-1:XXXX:stack/SageMakerBertSlangStack/...
```

### Step 7: Test the Endpoint

Test your deployed endpoint:

```bash
cd ..
python tests/test_endpoint.py --endpoint-name bert-slang-serverless
```

**Or test directly with Python:**

```python
import boto3
import json

runtime = boto3.client('sagemaker-runtime', region_name='us-east-1')

response = runtime.invoke_endpoint(
    EndpointName='bert-slang-serverless',
    ContentType='application/json',
    Body=json.dumps({'text': 'This movie was absolutely fantastic!'})
)

result = json.loads(response['Body'].read())
print(result)
# {'prediction': 'positive', 'confidence': 0.999, 'scores': {...}}
```

## 🎉 Success!

Here's the actual output from a successful deployment:

```
Testing SageMaker Serverless Endpoint
============================================================
✅ Positive: positive (99.9%)
✅ Negative: negative (99.9%)
✅ Mixed: negative (99.4%)
============================================================
✨ Done!
```

**The model is live and classifying movie reviews with 99.9% confidence!**

## 📊 Model Performance

| Metric | Training | Validation |
|--------|----------|------------|
| **Accuracy** | 96.8% | **93.2%** |
| **Loss** | 0.0892 | 0.1689 |
| **Dataset** | IMDB (25,000 reviews) | IMDB (2,500 reviews) |
| **Training Time** | ~38 minutes (M1 Mac) | - |

## 🔧 Configuration

### Training Configuration (`src/training/config.py`)

```python
model_name = "bert-base-uncased"
dataset_name = "imdb"
num_labels = 2
label_names = ['negative', 'positive']

# Hyperparameters
learning_rate = 2e-5
batch_size = 16
num_epochs = 3
max_length = 512
```

### Serverless Configuration (`cdk/stacks/sagemaker_stack.py`)

```python
# Container: PyTorch 2.3.0 with Python 3.11
pytorch_inference_image = "pytorch-inference:2.3.0-cpu-py311"

# Serverless Settings
serverless_config = {
    "max_concurrency": 10,      # Max parallel requests
    "memory_size_in_mb": 4096   # 4GB memory
}
```

## 📁 Project Structure

```
.
├── README.md                 # This file
├── AGENTS.md                 # Guide for AI agents
├── LICENSE                   # MIT License
├── requirements.txt          # Training dependencies
│
├── src/
│   ├── training/            # Model training code
│   │   ├── train.py         # Main training script
│   │   ├── model.py         # BERT model wrapper
│   │   ├── dataset.py       # Dataset utilities
│   │   └── config.py        # Training configuration
│   │
│   └── inference/           # SageMaker inference code
│       ├── inference.py     # Inference handler
│       └── requirements.txt # Runtime dependencies
│
├── cdk/                     # AWS CDK infrastructure
│   ├── app.py              # CDK app entry point
│   ├── cdk.json            # CDK configuration
│   ├── requirements.txt    # CDK dependencies
│   └── stacks/
│       └── sagemaker_stack.py  # SageMaker resources
│
├── tests/                   # Testing scripts
│   ├── test_local.py       # Local model testing
│   └── test_endpoint.py    # Endpoint testing
│
├── scripts/                 # Helper scripts
│   ├── package_model.sh    # Package model artifacts
│   ├── deploy.sh           # Deploy to AWS
│   └── cleanup.sh          # Destroy resources
│
└── model_artifacts/        # Generated after training
    ├── model.tar.gz        # Packaged for SageMaker
    ├── config.json         # Model configuration
    ├── model.safetensors   # Trained weights
    └── ...
```

## 🧪 Testing

### Local Testing

Test the model locally before deploying:

```bash
python tests/test_local.py
```

### Endpoint Testing

Test the deployed SageMaker endpoint:

```bash
python tests/test_endpoint.py --endpoint-name bert-slang-serverless
```

### Custom Testing

```python
import boto3
import json

runtime = boto3.client('sagemaker-runtime', region_name='us-east-1')

# Test with your own text
texts = [
    "This is the best movie I've ever seen!",
    "Worst film ever, don't waste your time.",
    "It was okay, nothing special."
]

for text in texts:
    response = runtime.invoke_endpoint(
        EndpointName='bert-slang-serverless',
        ContentType='application/json',
        Body=json.dumps({'text': text})
    )
    result = json.loads(response['Body'].read())
    print(f"{text[:40]:40} → {result['prediction']:8} ({result['confidence']:.1%})")
```

## 📈 Monitoring

### CloudWatch Metrics

Monitor your endpoint in the AWS Console:
- **Invocations**: Number of prediction requests
- **ModelLatency**: Time to run inference
- **OverheadLatency**: Cold start time
- **Invocation4XXErrors**: Client errors
- **Invocation5XXErrors**: Server errors

### View Logs

```bash
# View recent logs
aws logs tail /aws/sagemaker/Endpoints/bert-slang-serverless --follow

# View logs from last hour
aws logs tail /aws/sagemaker/Endpoints/bert-slang-serverless --since 1h
```

## 💰 Cost Optimization

### Serverless Pricing

SageMaker Serverless Inference charges based on:
- **Compute Time**: Duration of inference (per millisecond)
- **Memory**: Amount of memory allocated (4GB in this example)
- **No charges when idle** ✨

**Estimated Costs** (us-east-1):
- ~$0.000025 per inference (4GB memory, ~100ms)
- ~$2.50 per 100,000 inferences
- **No charges** when not in use!

### Cost Saving Tips

1. **Right-size memory**: Start with 2GB, increase if needed
2. **Reduce cold starts**: Keep endpoint warm with periodic pings
3. **Batch requests**: Process multiple texts in one request
4. **Use provisioned** for high, consistent traffic

## 🧹 Cleanup

To avoid ongoing charges, destroy the resources when done:

```bash
cd cdk
cdk destroy
```

Or use the cleanup script:

```bash
bash scripts/cleanup.sh
```

This removes:
- ✅ SageMaker Endpoint
- ✅ Endpoint Configuration
- ✅ Model
- ✅ IAM Roles
- ⚠️ S3 bucket and model artifacts (manual deletion required)


## 🔧 Troubleshooting

### Issue: "Worker died" Error

**Cause**: Version mismatch between PyTorch and transformers

**Solution**: Ensure `code/requirements.txt` has compatible versions:
```txt
transformers>=4.30.0
```

### Issue: "ModuleNotFoundError: No module named 'transformers'"

**Cause**: Dependencies not in correct location

**Solution**: Ensure model package has this structure:
```
model.tar.gz
├── code/
│   ├── inference.py
│   └── requirements.txt  # Must be in code/ directory
└── ...
```

### Issue: High Latency on First Request

**Cause**: Cold start (serverless endpoint initialization)

**Expected**: 30-60 seconds for first request
**Subsequent**: <1 second

**Solution**: Keep endpoint warm with periodic pings or use provisioned concurrency

### Issue: Out of Memory

**Cause**: Model too large for allocated memory

**Solution**: Increase `memory_size_in_mb` in `cdk/stacks/sagemaker_stack.py`:
```python
memory_size_in_mb=6144  # Increase to 6GB
```

## 🎓 Key Learnings

### What Worked Well

1. **PyTorch 2.3.0 Container**: Latest container with good transformers support
2. **IMDB Dataset**: Clean, well-labeled data for sentiment analysis
3. **Local Testing First**: Caught bugs before expensive cloud deployments
4. **Code Directory Structure**: Required for SageMaker to install dependencies
5. **Serverless**: Perfect for variable workloads, zero cost when idle

### Common Pitfalls Avoided

1. ❌ **Don't** use outdated PyTorch containers (2.0.1 has compatibility issues)
2. ❌ **Don't** put requirements.txt at root (must be in `code/` directory)
3. ❌ **Don't** save model as safetensors only (use `pytorch_model.bin`)
4. ❌ **Don't** skip local testing (saves hours of deployment cycles)
5. ❌ **Don't** forget to destroy resources (can incur unexpected costs)

## 🚀 Next Steps

### Extend This Example

1. **Multi-class Classification**: Extend beyond binary sentiment (positive/negative/neutral)
2. **Custom Dataset**: Train on your own labeled data
3. **Model Comparison**: Try DistilBERT for faster inference
4. **A/B Testing**: Deploy multiple model versions
5. **API Gateway**: Add REST API in front of endpoint
6. **CI/CD Pipeline**: Automate training and deployment
7. **Monitoring Dashboard**: Create custom CloudWatch dashboard

### Production Enhancements

```python
# Add retry logic
from botocore.config import Config

config = Config(
    retries={'max_attempts': 3, 'mode': 'adaptive'}
)
runtime = boto3.client('sagemaker-runtime', config=config)

# Add timeout handling
response = runtime.invoke_endpoint(
    EndpointName='bert-slang-serverless',
    ContentType='application/json',
    Body=json.dumps({'text': text}),
    InferenceId='unique-id-123'  # For tracking
)
```

## 📚 Additional Resources

- [AWS SageMaker Serverless Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [AWS CDK Python](https://docs.aws.amazon.com/cdk/v2/guide/work-with-cdk-python.html)
- [PyTorch Deep Learning Containers](https://github.com/aws/deep-learning-containers)

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **HuggingFace** for the transformers library and IMDB dataset
- **AWS** for SageMaker Serverless Inference
- **PyTorch** for the deep learning framework

---

**Built with ❤️ using BERT, PyTorch, and AWS SageMaker**

*Star this repo if it helped you deploy your first serverless ML model!* ⭐
