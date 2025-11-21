"""
SageMaker inference handler for BERT Gen Z slang tone classifier.

This module implements the required functions for SageMaker inference:
- model_fn: Load the model
- input_fn: Parse input data
- predict_fn: Run inference
- output_fn: Format output
"""

import json
import os
import torch
from transformers import BertForSequenceClassification, BertTokenizer


# Global variables for model and tokenizer
model = None
tokenizer = None
device = None
label_names = ["negative", "positive"]


def model_fn(model_dir):
    """
    Load the model and tokenizer from the model directory.
    
    This function is called once when the endpoint is created.
    
    Args:
        model_dir: Path to the directory containing model artifacts
        
    Returns:
        Dictionary containing model, tokenizer, and device
    """
    global model, tokenizer, device
    
    print(f"Loading model from {model_dir}")
    
    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    model = BertForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    
    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    
    print("Model and tokenizer loaded successfully")
    
    return {
        'model': model,
        'tokenizer': tokenizer,
        'device': device
    }


def input_fn(request_body, content_type='application/json'):
    """
    Parse input data from the request.
    
    Args:
        request_body: The request body (bytes or string)
        content_type: The content type of the request
        
    Returns:
        Parsed input data (list of texts or single text)
    """
    if content_type == 'application/json':
        input_data = json.loads(request_body)
        
        # Handle single text or batch of texts
        if isinstance(input_data, dict):
            if 'text' in input_data:
                return [input_data['text']]
            elif 'texts' in input_data:
                return input_data['texts']
            else:
                raise ValueError("Input must contain 'text' or 'texts' field")
        elif isinstance(input_data, list):
            return input_data
        elif isinstance(input_data, str):
            return [input_data]
        else:
            raise ValueError("Invalid input format")
    else:
        raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data, model_dict):
    """
    Run inference on the input data.
    
    Args:
        input_data: Parsed input data (list of texts)
        model_dict: Dictionary containing model, tokenizer, and device
        
    Returns:
        List of predictions
    """
    model = model_dict['model']
    tokenizer = model_dict['tokenizer']
    device = model_dict['device']
    
    # Tokenize inputs
    encoded = tokenizer(
        input_data,
        truncation=True,
        padding=True,
        max_length=512,
        return_tensors='pt'
    )
    
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    
    # Run inference
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        predictions = torch.argmax(probs, dim=1)
    
    # Format results
    results = []
    for i, pred in enumerate(predictions):
        pred_label = label_names[pred.item()]
        confidence = probs[i][pred.item()].item()
        scores = {
            label: probs[i][j].item()
            for j, label in enumerate(label_names)
        }
        
        results.append({
            'prediction': pred_label,
            'confidence': confidence,
            'scores': scores
        })
    
    # Return single result if only one input, otherwise return list
    return results[0] if len(results) == 1 else results


def output_fn(prediction, accept='application/json'):
    """
    Format the prediction output.
    
    Args:
        prediction: Prediction results
        accept: Accept header from request
        
    Returns:
        Formatted output (JSON string)
    """
    if accept == 'application/json':
        # If single prediction, return as object; if multiple, return as array
        if len(prediction) == 1:
            return json.dumps(prediction[0])
        else:
            return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported accept type: {accept}")

