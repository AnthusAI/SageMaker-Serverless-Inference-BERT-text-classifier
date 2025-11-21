"""
BERT model for Gen Z slang tone classification.
"""

import torch
from transformers import BertForSequenceClassification, BertTokenizer
from typing import Dict, List


class SentimentClassifier:
    """Wrapper for BERT-based tone classification model for Gen Z slang."""
    
    def __init__(self, config):
        """
        Initialize the sentiment classifier.
        
        Args:
            config: TrainingConfig object with model parameters
        """
        self.config = config
        
        # Check for available accelerators: MPS (Apple Silicon), CUDA, or CPU
        if config.use_cuda:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device("cpu")
        
        print(f"Using device: {self.device}")
        
        # Load pre-trained BERT model with classification head
        self.model = BertForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=config.num_labels
        )
        self.model.to(self.device)
        
        # Load tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(config.model_name)
        
    def forward(self, input_ids, attention_mask, labels=None):
        """
        Forward pass through the model.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            labels: Ground truth labels (optional)
            
        Returns:
            Model outputs (loss, logits)
        """
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        
        if labels is not None:
            labels = labels.to(self.device)
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        return outputs
    
    def predict(self, texts: List[str]) -> List[Dict]:
        """
        Make predictions on a list of texts.
        
        Args:
            texts: List of text strings to classify
            
        Returns:
            List of prediction dictionaries with labels and scores
        """
        self.model.eval()
        
        # Tokenize inputs
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.config.max_length,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probs, dim=1)
        
        # Format results
        results = []
        for i, pred in enumerate(predictions):
            pred_label = self.config.label_names[pred.item()]
            confidence = probs[i][pred.item()].item()
            scores = {
                label: probs[i][j].item()
                for j, label in enumerate(self.config.label_names)
            }
            
            results.append({
                'prediction': pred_label,
                'confidence': confidence,
                'scores': scores
            })
        
        return results
    
    def save_model(self, output_dir: str):
        """
        Save model and tokenizer to directory.
        
        Args:
            output_dir: Directory to save model artifacts
        """
        print(f"Saving model to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print("Model saved successfully")
    
    def load_model(self, model_dir: str):
        """
        Load model and tokenizer from directory.
        
        Args:
            model_dir: Directory containing model artifacts
        """
        print(f"Loading model from {model_dir}")
        self.model = BertForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.tokenizer = BertTokenizer.from_pretrained(model_dir)
        print("Model loaded successfully")

