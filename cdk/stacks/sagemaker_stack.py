"""
CDK Stack for deploying BERT Gen Z slang tone classifier to SageMaker Serverless Inference.
"""

from aws_cdk import (
    Stack,
    CfnOutput,
    aws_s3 as s3,
    aws_iam as iam,
    aws_sagemaker as sagemaker,
)
from constructs import Construct


class SageMakerBertStack(Stack):
    """CDK Stack for SageMaker Serverless Inference endpoint."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        model_data_url: str = None,
        **kwargs
    ) -> None:
        """
        Initialize the SageMaker stack.
        
        Args:
            scope: CDK scope
            construct_id: Stack ID
            model_data_url: S3 URL to model.tar.gz (e.g., s3://bucket/model.tar.gz)
            **kwargs: Additional stack arguments
        """
        super().__init__(scope, construct_id, **kwargs)

        # Create S3 bucket for model artifacts if model_data_url not provided
        if not model_data_url:
            model_bucket = s3.Bucket(
                self,
                "ModelArtifactsBucket",
                bucket_name=f"sagemaker-bert-slang-{self.account}-{self.region}",
                encryption=s3.BucketEncryption.S3_MANAGED,
                block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
                versioned=True,
            )
            
            CfnOutput(
                self,
                "ModelBucketName",
                value=model_bucket.bucket_name,
                description="S3 bucket for model artifacts"
            )
            
            # Placeholder for model data URL
            model_data_url = f"s3://{model_bucket.bucket_name}/model.tar.gz"
            
            CfnOutput(
                self,
                "ModelDataURL",
                value=model_data_url,
                description="Upload your model.tar.gz to this S3 location"
            )

        # IAM role for SageMaker
        sagemaker_role = iam.Role(
            self,
            "SageMakerExecutionRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonSageMakerFullAccess"
                )
            ],
        )

        # Add S3 access permissions
        sagemaker_role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "s3:GetObject",
                    "s3:ListBucket",
                ],
                resources=[
                    f"arn:aws:s3:::sagemaker-bert-slang-{self.account}-{self.region}",
                    f"arn:aws:s3:::sagemaker-bert-slang-{self.account}-{self.region}/*",
                ],
            )
        )

        # SageMaker Model
        # Using PyTorch inference container
        # See: https://github.com/aws/deep-learning-containers/blob/master/available_images.md
        # Using PyTorch 2.3 for better transformers compatibility
        pytorch_inference_image = (
            f"763104351884.dkr.ecr.{self.region}.amazonaws.com/"
            f"pytorch-inference:2.3.0-cpu-py311"
        )

        model = sagemaker.CfnModel(
            self,
            "BertSlangModel",
            execution_role_arn=sagemaker_role.role_arn,
            primary_container=sagemaker.CfnModel.ContainerDefinitionProperty(
                image=pytorch_inference_image,
                model_data_url=model_data_url,
                environment={
                    "SAGEMAKER_PROGRAM": "inference.py",
                    "SAGEMAKER_SUBMIT_DIRECTORY": model_data_url,
                    "SAGEMAKER_REGION": self.region,
                },
            ),
            model_name="bert-slang-classifier",
        )

        # Serverless Endpoint Configuration
        endpoint_config = sagemaker.CfnEndpointConfig(
            self,
            "BertSlangEndpointConfig",
            endpoint_config_name="bert-slang-serverless-config",
            production_variants=[
                sagemaker.CfnEndpointConfig.ProductionVariantProperty(
                    model_name=model.model_name,
                    variant_name="AllTraffic",
                    serverless_config=sagemaker.CfnEndpointConfig.ServerlessConfigProperty(
                        max_concurrency=10,
                        memory_size_in_mb=4096,
                    ),
                )
            ],
        )
        endpoint_config.add_dependency(model)

        # SageMaker Endpoint
        endpoint = sagemaker.CfnEndpoint(
            self,
            "BertSlangEndpoint",
            endpoint_name="bert-slang-serverless",
            endpoint_config_name=endpoint_config.endpoint_config_name,
        )
        endpoint.add_dependency(endpoint_config)

        # Outputs
        CfnOutput(
            self,
            "EndpointName",
            value=endpoint.endpoint_name,
            description="SageMaker Serverless Endpoint Name"
        )

        CfnOutput(
            self,
            "SageMakerRoleArn",
            value=sagemaker_role.role_arn,
            description="SageMaker Execution Role ARN"
        )

