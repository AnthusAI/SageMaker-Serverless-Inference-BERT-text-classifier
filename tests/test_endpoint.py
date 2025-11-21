"""
Test the deployed SageMaker Serverless endpoint for Gen Z slang tone classification.

This script invokes the deployed endpoint with sample Gen Z slang data and
verifies that it returns correct tone predictions.
"""

import json
import time
import argparse
import boto3
from botocore.exceptions import ClientError


def load_sample_data(sample_file='tests/sample_data.json'):
    """Load sample test data."""
    with open(sample_file, 'r') as f:
        return json.load(f)


def invoke_endpoint(endpoint_name, payload, runtime_client):
    """
    Invoke the SageMaker endpoint.
    
    Args:
        endpoint_name: Name of the SageMaker endpoint
        payload: JSON payload to send
        runtime_client: boto3 SageMaker runtime client
        
    Returns:
        Response from endpoint
    """
    response = runtime_client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType='application/json',
        Accept='application/json',
        Body=json.dumps(payload)
    )
    
    result = json.loads(response['Body'].read().decode())
    return result


def test_endpoint(endpoint_name, region='us-east-1'):
    """
    Test the deployed SageMaker endpoint.
    
    Args:
        endpoint_name: Name of the SageMaker endpoint
        region: AWS region
    """
    print("=" * 80)
    print(f"Testing SageMaker Endpoint: {endpoint_name}")
    print("=" * 80)
    
    # Create SageMaker runtime client
    runtime_client = boto3.client('sagemaker-runtime', region_name=region)
    sagemaker_client = boto3.client('sagemaker', region_name=region)
    
    # Check endpoint status
    print(f"\nChecking endpoint status...")
    try:
        endpoint_info = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
        status = endpoint_info['EndpointStatus']
        print(f"Endpoint Status: {status}")
        
        if status != 'InService':
            print(f"\n⚠ Endpoint is not ready. Current status: {status}")
            print("Please wait for the endpoint to be 'InService' before testing.")
            return
            
    except ClientError as e:
        print(f"\n✗ Error: Could not find endpoint '{endpoint_name}'")
        print(f"Error details: {e}")
        return
    
    # Load sample data
    print("\nLoading sample test data...")
    sample_data = load_sample_data()
    
    # Test single prediction
    print("\n" + "-" * 80)
    print("Test 1: Single Text Prediction")
    print("-" * 80)
    
    test_text = sample_data[0]['text']
    expected = sample_data[0]['expected']
    
    print(f"Input: {test_text[:80]}...")
    
    start_time = time.time()
    result = invoke_endpoint(
        endpoint_name,
        {"text": test_text},
        runtime_client
    )
    latency = (time.time() - start_time) * 1000
    
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Scores: {result['scores']}")
    print(f"Expected: {expected}")
    print(f"Latency: {latency:.2f}ms")
    print(f"Status: {'✓ Correct' if result['prediction'] == expected else '✗ Incorrect'}")
    
    # Test batch prediction
    print("\n" + "-" * 80)
    print("Test 2: Batch Prediction")
    print("-" * 80)
    
    batch_texts = [item['text'] for item in sample_data[:4]]
    batch_expected = [item['expected'] for item in sample_data[:4]]
    
    print(f"Testing {len(batch_texts)} texts...")
    
    start_time = time.time()
    results = invoke_endpoint(
        endpoint_name,
        {"texts": batch_texts},
        runtime_client
    )
    latency = (time.time() - start_time) * 1000
    
    correct = 0
    for i, (result, expected) in enumerate(zip(results, batch_expected)):
        is_correct = result['prediction'] == expected
        correct += int(is_correct)
        status = "✓" if is_correct else "✗"
        print(f"{status} Text {i+1}: {result['prediction']} (expected: {expected}, "
              f"confidence: {result['confidence']:.4f})")
    
    accuracy = correct / len(results)
    print(f"\nBatch Results: {correct}/{len(results)} correct ({accuracy:.2%})")
    print(f"Total Latency: {latency:.2f}ms")
    print(f"Avg Latency per text: {latency/len(batch_texts):.2f}ms")
    
    # Test all samples
    print("\n" + "-" * 80)
    print("Test 3: Full Sample Dataset")
    print("-" * 80)
    
    all_texts = [item['text'] for item in sample_data]
    all_expected = [item['expected'] for item in sample_data]
    
    print(f"Testing all {len(all_texts)} samples...")
    
    total_correct = 0
    total_latency = 0
    
    for text, expected in zip(all_texts, all_expected):
        start_time = time.time()
        result = invoke_endpoint(
            endpoint_name,
            {"text": text},
            runtime_client
        )
        latency = (time.time() - start_time) * 1000
        total_latency += latency
        
        is_correct = result['prediction'] == expected
        total_correct += int(is_correct)
    
    accuracy = total_correct / len(all_texts)
    avg_latency = total_latency / len(all_texts)
    
    print(f"\nFinal Results:")
    print(f"  Accuracy: {total_correct}/{len(all_texts)} ({accuracy:.2%})")
    print(f"  Average Latency: {avg_latency:.2f}ms")
    print(f"  Total Time: {total_latency:.2f}ms")
    
    # Summary
    print("\n" + "=" * 80)
    if accuracy >= 0.75 and avg_latency < 5000:
        print("✓ Endpoint is working well!")
    elif accuracy >= 0.75:
        print("⚠ Endpoint accuracy is good but latency is high.")
        print("  Consider increasing memory or optimizing the model.")
    elif avg_latency < 5000:
        print("⚠ Endpoint latency is good but accuracy is low.")
        print("  Consider retraining the model with more data.")
    else:
        print("⚠ Endpoint needs improvement in both accuracy and latency.")
    print("=" * 80)


def main():
    """Main test function."""
    parser = argparse.ArgumentParser(description='Test SageMaker Serverless endpoint')
    parser.add_argument(
        '--endpoint-name',
        type=str,
        default='bert-slang-serverless',
        help='Name of the SageMaker endpoint'
    )
    parser.add_argument(
        '--region',
        type=str,
        default='us-east-1',
        help='AWS region'
    )
    
    args = parser.parse_args()
    
    test_endpoint(args.endpoint_name, args.region)


if __name__ == "__main__":
    main()

