#!/usr/bin/env python3
"""
CDK App for deploying BERT Gen Z slang tone classifier to SageMaker Serverless Inference.

Usage:
    # Deploy with default settings (creates S3 bucket)
    cdk deploy
    
    # Deploy with existing model in S3
    cdk deploy -c model_data_url=s3://your-bucket/model.tar.gz
"""

import os
import aws_cdk as cdk
from stacks.sagemaker_stack import SageMakerBertStack


app = cdk.App()

# Get model data URL from context (optional)
model_data_url = app.node.try_get_context("model_data_url")

# Create the stack
SageMakerBertStack(
    app,
    "SageMakerBertSlangStack",
    model_data_url=model_data_url,
    description="Deploy BERT Gen Z slang tone classifier to SageMaker Serverless Inference",
)

app.synth()

