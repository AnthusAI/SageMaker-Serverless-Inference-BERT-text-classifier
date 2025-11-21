"""
Main training script for BERT sentiment classifier.

This script trains a BERT-based model for sentiment classification on the IMDB dataset.
The trained model is saved in a format compatible with SageMaker deployment.
"""

import os
import sys
import json
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW

from config import TrainingConfig
from dataset import SentimentDataset
from model import SentimentClassifier


def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_epoch(model, train_loader, optimizer, scheduler, device):
    """
    Train for one epoch.
    
    Args:
        model: SentimentClassifier model
        train_loader: DataLoader for training data
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        
    Returns:
        Average training loss
    """
    model.model.train()
    total_loss = 0
    
    progress_bar = tqdm(train_loader, desc="Training")
    for batch in progress_bar:
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        outputs = model.forward(input_ids, attention_mask, labels)
        loss = outputs.loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
        
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(train_loader)


def evaluate(model, eval_loader, device):
    """
    Evaluate model on validation/test set.
    
    Args:
        model: SentimentClassifier model
        eval_loader: DataLoader for evaluation data
        device: Device to evaluate on
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    progress_bar = tqdm(eval_loader, desc="Evaluating")
    with torch.no_grad():
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model.forward(input_ids, attention_mask, labels)
            loss = outputs.loss
            logits = outputs.logits
            
            total_loss += loss.item()
            
            predictions = torch.argmax(logits, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(eval_loader)
    accuracy = accuracy_score(all_labels, all_predictions)
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'predictions': all_predictions,
        'labels': all_labels
    }


def main():
    """Main training function."""
    print("=" * 80)
    print("BERT Sentiment Classifier Training")
    print("=" * 80)
    
    # Load configuration
    config = TrainingConfig()
    print("\nConfiguration:")
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")
    
    # Set random seed
    set_seed(config.seed)
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    # Load and prepare dataset
    print("\n" + "=" * 80)
    print("Loading Dataset")
    print("=" * 80)
    dataset_handler = SentimentDataset(config)
    train_loader, val_loader, test_loader = dataset_handler.get_dataloaders()
    
    # Initialize model
    print("\n" + "=" * 80)
    print("Initializing Model")
    print("=" * 80)
    model = SentimentClassifier(config)
    
    # Setup optimizer and scheduler
    optimizer = AdamW(
        model.model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    total_steps = len(train_loader) * config.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=total_steps
    )
    
    # Training loop
    print("\n" + "=" * 80)
    print("Training")
    print("=" * 80)
    
    best_val_accuracy = 0
    training_history = []
    
    for epoch in range(config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")
        print("-" * 80)
        
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, model.device
        )
        
        # Validate
        val_metrics = evaluate(model, val_loader, model.device)
        
        # Log metrics
        print(f"\nEpoch {epoch + 1} Results:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_metrics['loss']:.4f}")
        print(f"  Val Accuracy: {val_metrics['accuracy']:.4f}")
        
        training_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_metrics['loss'],
            'val_accuracy': val_metrics['accuracy']
        })
        
        # Save best model
        if val_metrics['accuracy'] > best_val_accuracy:
            best_val_accuracy = val_metrics['accuracy']
            checkpoint_path = os.path.join(config.checkpoint_dir, 'best_model')
            model.save_model(checkpoint_path)
            print(f"  New best model saved! (Accuracy: {best_val_accuracy:.4f})")
    
    # Load best model and evaluate on test set
    print("\n" + "=" * 80)
    print("Final Evaluation on Test Set")
    print("=" * 80)
    
    best_model_path = os.path.join(config.checkpoint_dir, 'best_model')
    model.load_model(best_model_path)
    
    test_metrics = evaluate(model, test_loader, model.device)
    print(f"\nTest Results:")
    print(f"  Test Loss: {test_metrics['loss']:.4f}")
    print(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(
        test_metrics['labels'],
        test_metrics['predictions'],
        target_names=config.label_names
    ))
    
    # Save final model for SageMaker deployment
    print("\n" + "=" * 80)
    print("Saving Model for SageMaker Deployment")
    print("=" * 80)
    model.save_model(config.output_dir)
    
    # Save training history
    history_path = os.path.join(config.output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    
    # Save test metrics
    test_results = {
        'test_loss': test_metrics['loss'],
        'test_accuracy': test_metrics['accuracy'],
        'best_val_accuracy': best_val_accuracy
    }
    results_path = os.path.join(config.output_dir, 'test_results.json')
    with open(results_path, 'w') as f:
        json.dump(test_results, f, indent=2)
    
    print(f"\nModel artifacts saved to: {config.output_dir}")
    print("\nTraining complete!")
    print("=" * 80)
    
    # Example predictions
    print("\n" + "=" * 80)
    print("Example Predictions")
    print("=" * 80)
    
    example_texts = [
        "This movie was absolutely fantastic! I loved every minute of it.",
        "Terrible film. Complete waste of time and money.",
        "It was okay, nothing special but not terrible either."
    ]
    
    predictions = model.predict(example_texts)
    for text, pred in zip(example_texts, predictions):
        print(f"\nText: {text}")
        print(f"Prediction: {pred['prediction']} (confidence: {pred['confidence']:.4f})")
        print(f"Scores: {pred['scores']}")


if __name__ == "__main__":
    main()

