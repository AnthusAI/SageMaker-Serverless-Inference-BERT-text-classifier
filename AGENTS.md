# AGENTS.md - Guide for AI Agents

## Project Overview

This project demonstrates how to build, train, and deploy a custom BERT-based PyTorch text classifier to AWS SageMaker Serverless Inference. The example uses Gen Z/Alpha slang tone classification (6 classes: annoyed, excited, frustrated, lighthearted, sarcastic, shocked) on the [acader/genz-alpha-slangs dataset](https://huggingface.co/datasets/acader/genz-alpha-slangs).

## Project Structure

```
.
├── README.md                 # Complete tutorial for users
├── AGENTS.md                 # This file - guide for AI agents
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies for training
├── src/
│   ├── training/            # Model training code
│   │   ├── train.py         # Main training script
│   │   ├── model.py         # Model definition
│   │   ├── dataset.py       # Dataset utilities
│   │   └── config.py        # Training configuration
│   └── inference/           # SageMaker inference code
│       ├── inference.py     # SageMaker inference handler
│       └── requirements.txt # Inference dependencies
├── cdk/                     # AWS CDK infrastructure
│   ├── app.py              # CDK app entry point
│   ├── cdk.json            # CDK configuration
│   ├── requirements.txt    # CDK dependencies
│   └── stacks/
│       └── sagemaker_stack.py  # SageMaker resources
├── tests/                   # Testing scripts
│   ├── test_local.py       # Local model testing
│   ├── test_endpoint.py    # Endpoint testing
│   └── sample_data.json    # Test data
└── notebooks/              # Optional exploration notebooks
```

## Key Components

### Training Pipeline (`src/training/`)

**Purpose**: Fine-tune BERT-base on sentiment classification task

**Key Files**:
- `train.py`: Orchestrates the entire training process
  - Loads dataset (Gen Z slang via HuggingFace datasets)
  - Initializes BERT with 6-class classification head
  - Trains model with proper validation
  - Saves model artifacts in SageMaker format
  
- `model.py`: Wraps `transformers.BertForSequenceClassification`
  
- `dataset.py`: Handles data loading and preprocessing
  
- `config.py`: Centralized training hyperparameters

**Training Output**: Creates `model_artifacts/` directory with:
- PyTorch model files
- Tokenizer configuration
- Model configuration

### Inference Handler (`src/inference/`)

**Purpose**: Serve predictions via SageMaker endpoint

**Key File**: `inference.py` implements SageMaker's inference protocol:
- `model_fn(model_dir)`: Load model and tokenizer from S3
- `input_fn(request_body, content_type)`: Parse JSON input
- `predict_fn(input_data, model)`: Run inference
- `output_fn(prediction, accept)`: Format response

**Input Format**: JSON with text field(s)
```json
{"text": "Bro, this vibe is straight mid 😩"}
```

**Output Format**: JSON with predictions and confidence
```json
{
  "prediction": "frustrated",
  "confidence": 0.87,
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

### CDK Infrastructure (`cdk/`)

**Purpose**: Deploy SageMaker Serverless Inference endpoint

**Key Components**:
- `SageMaker Model`: References model artifacts in S3
- `Endpoint Configuration`: Serverless settings (memory, concurrency)
- `Endpoint`: The actual inference endpoint
- `IAM Roles`: Permissions for SageMaker to access S3

**Serverless Configuration**:
- Memory: 4096 MB (adjust based on model size)
- Max Concurrency: 10 (adjust based on traffic)

### Testing (`tests/`)

**Purpose**: Validate model and endpoint functionality

- `test_local.py`: Test model locally before deployment
- `test_endpoint.py`: Test deployed endpoint with boto3
- `sample_data.json`: Curated test cases

## Common Modifications

### Change the Dataset

1. Modify `src/training/dataset.py`:
   - Update `load_dataset()` call to use different dataset
   - Adjust preprocessing for your data format (currently uses 'Sentence' and 'Tone' fields)
   - Update label mapping if needed
   
2. Update `src/training/config.py`:
   - Change `num_labels` to match your classification task
   - Adjust `label_names` list to match your classes
   - Update `dataset_name` to your HuggingFace dataset

### Use a Different BERT Model

1. In `src/training/config.py`:
   - Change `model_name` (e.g., "distilbert-base-uncased", "bert-large-uncased")
   
2. Adjust CDK memory settings in `cdk/stacks/sagemaker_stack.py` if using larger model

### Modify Training Hyperparameters

Edit `src/training/config.py`:
- `learning_rate`: Learning rate for optimizer
- `batch_size`: Batch size for training
- `num_epochs`: Number of training epochs
- `max_length`: Maximum sequence length for tokenization

### Adjust Serverless Configuration

Edit `cdk/stacks/sagemaker_stack.py`:
- `MemorySizeInMB`: Increase for larger models (2048, 4096, 6144)
- `MaxConcurrency`: Increase for higher traffic

## Deployment Workflow

1. **Train Model Locally**:
   ```bash
   python src/training/train.py
   ```
   Output: `model_artifacts/` directory

2. **Package for SageMaker**:
   ```bash
   cd model_artifacts
   tar -czf model.tar.gz *
   ```

3. **Upload to S3**:
   ```bash
   aws s3 cp model.tar.gz s3://your-bucket/model.tar.gz
   ```

4. **Deploy with CDK**:
   ```bash
   cd cdk
   cdk deploy
   ```

5. **Test Endpoint**:
   ```bash
   python tests/test_endpoint.py
   ```

6. **Cleanup**:
   ```bash
   cd cdk
   cdk destroy
   ```

## Testing Procedures

### Local Testing
Before deploying, test the model locally:
```bash
python tests/test_local.py
```

This verifies:
- Model loads correctly
- Inference works
- Predictions are reasonable

### Endpoint Testing
After deployment, test the endpoint:
```bash
python tests/test_endpoint.py --endpoint-name <endpoint-name>
```

This verifies:
- Endpoint is accessible
- Request/response format is correct
- Latency is acceptable

## Troubleshooting Tips

### Model Won't Load
- Check that all required files are in model.tar.gz
- Verify inference.py is included
- Ensure requirements.txt has all dependencies

### Endpoint Fails to Deploy
- Check IAM role permissions
- Verify S3 bucket access
- Check CloudWatch logs for errors

### High Latency
- Increase MemorySizeInMB in endpoint config
- Consider using DistilBERT for faster inference
- Reduce max_length in tokenization

### Out of Memory
- Reduce batch size in inference handler
- Increase MemorySizeInMB
- Use smaller BERT variant

## Cost Optimization

- Serverless inference charges only for inference time
- No charges when endpoint is idle
- Set appropriate MaxConcurrency to avoid over-provisioning
- Delete endpoint when not in use

## Extension Ideas

1. **Multi-class Classification**: Extend to more than 2 classes
2. **Multi-label Classification**: Predict multiple labels per text
3. **Custom Dataset**: Use your own labeled data
4. **Model Comparison**: Try different BERT variants
5. **A/B Testing**: Deploy multiple model versions
6. **Monitoring**: Add custom CloudWatch metrics
7. **CI/CD**: Automate training and deployment
8. **Data Augmentation**: Improve training with augmented data

## Important Notes for Agents

- Always test locally before deploying to SageMaker
- Model artifacts must be in tar.gz format for SageMaker
- Inference handler must follow SageMaker's function signatures
- Serverless endpoints have cold start latency (~10-30s)
- Monitor costs - serverless can be expensive for high traffic
- Use appropriate Python versions (3.9+ recommended)
- Keep dependencies minimal in inference requirements.txt

