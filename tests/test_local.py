"""
Test the trained Gen Z slang tone classifier locally before deploying to SageMaker.

This script loads the trained model from model_artifacts and runs
predictions on sample Gen Z slang data to verify it works correctly.
"""

import sys
import os
import json
import torch

# Add parent directory to path to import training modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'training'))

from model import SentimentClassifier
from config import TrainingConfig


def load_sample_data(sample_file='tests/sample_data.json'):
    """Load sample test data."""
    with open(sample_file, 'r') as f:
        return json.load(f)


def test_model(model_dir='model_artifacts'):
    """
    Test the trained model locally.
    
    Args:
        model_dir: Directory containing trained model artifacts
    """
    print("=" * 80)
    print("Testing BERT Gen Z Slang Tone Classifier Locally")
    print("=" * 80)
    
    # Check if model exists
    if not os.path.exists(model_dir):
        print(f"\nError: Model directory '{model_dir}' not found!")
        print("Please train the model first by running: python src/training/train.py")
        return
    
    # Load configuration
    config = TrainingConfig()
    
    # Initialize and load model
    print(f"\nLoading model from {model_dir}...")
    model = SentimentClassifier(config)
    model.load_model(model_dir)
    
    # Load sample data
    print("\nLoading sample test data...")
    sample_data = load_sample_data()
    texts = [item['text'] for item in sample_data]
    expected = [item['expected'] for item in sample_data]
    
    # Run predictions
    print("\nRunning predictions...")
    print("-" * 80)
    predictions = model.predict(texts)
    
    # Display results
    correct = 0
    total = len(predictions)
    
    for i, (text, pred, exp) in enumerate(zip(texts, predictions, expected)):
        is_correct = pred['prediction'] == exp
        correct += int(is_correct)
        
        status = "✓" if is_correct else "✗"
        print(f"\n{status} Test {i+1}:")
        print(f"  Text: {text[:80]}{'...' if len(text) > 80 else ''}")
        print(f"  Prediction: {pred['prediction']} (confidence: {pred['confidence']:.4f})")
        print(f"  Expected: {exp}")
        print(f"  Scores: positive={pred['scores']['positive']:.4f}, "
              f"negative={pred['scores']['negative']:.4f}")
    
    # Summary
    accuracy = correct / total
    print("\n" + "=" * 80)
    print(f"Test Results: {correct}/{total} correct ({accuracy:.2%})")
    print("=" * 80)
    
    if accuracy >= 0.75:
        print("\n✓ Model performance looks good! Ready for deployment.")
    else:
        print("\n⚠ Model performance is below expected. Consider retraining.")
    
    return accuracy


def test_inference_handler(model_dir='model_artifacts'):
    """
    Test the SageMaker inference handler locally.
    
    Args:
        model_dir: Directory containing trained model artifacts
    """
    print("\n" + "=" * 80)
    print("Testing SageMaker Inference Handler")
    print("=" * 80)
    
    # Add inference directory to path
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'inference'))
    
    try:
        from inference import model_fn, input_fn, predict_fn, output_fn
        
        # Test model_fn
        print("\n1. Testing model_fn...")
        model_dict = model_fn(model_dir)
        print("   ✓ Model loaded successfully")
        
        # Test input_fn
        print("\n2. Testing input_fn...")
        test_inputs = [
            '{"text": "This movie was great!"}',
            '{"texts": ["Good movie", "Bad movie"]}',
        ]
        
        for test_input in test_inputs:
            parsed = input_fn(test_input, 'application/json')
            print(f"   ✓ Parsed input: {parsed}")
        
        # Test predict_fn
        print("\n3. Testing predict_fn...")
        test_texts = ["This movie was amazing!", "Terrible film."]
        predictions = predict_fn(test_texts, model_dict)
        print(f"   ✓ Generated {len(predictions)} predictions")
        
        # Test output_fn
        print("\n4. Testing output_fn...")
        output = output_fn(predictions, 'application/json')
        print(f"   ✓ Formatted output: {output[:100]}...")
        
        print("\n" + "=" * 80)
        print("✓ All inference handler tests passed!")
        print("=" * 80)
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error testing inference handler: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test BERT Gen Z slang tone classifier locally')
    parser.add_argument(
        '--model-dir',
        type=str,
        default='model_artifacts',
        help='Directory containing trained model'
    )
    parser.add_argument(
        '--test-handler',
        action='store_true',
        help='Also test the SageMaker inference handler'
    )
    
    args = parser.parse_args()
    
    # Test model
    accuracy = test_model(args.model_dir)
    
    # Test inference handler if requested
    if args.test_handler:
        test_inference_handler(args.model_dir)


if __name__ == "__main__":
    main()

