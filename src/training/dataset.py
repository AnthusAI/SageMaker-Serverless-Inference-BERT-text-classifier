"""
Dataset loading and preprocessing utilities.
"""

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import BertTokenizer
import torch


class SentimentDataset:
    """Handles loading and preprocessing of sentiment analysis dataset."""
    
    def __init__(self, config):
        """
        Initialize dataset handler.
        
        Args:
            config: TrainingConfig object with dataset parameters
        """
        self.config = config
        self.tokenizer = BertTokenizer.from_pretrained(config.model_name)
        self.dataset = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
    def load_data(self):
        """Load the IMDB dataset from HuggingFace."""
        print(f"Loading {self.config.dataset_name} dataset...")
        self.dataset = load_dataset(self.config.dataset_name)
        print(f"Dataset loaded: {len(self.dataset['train'])} train, {len(self.dataset['test'])} test examples")
        
    def preprocess_function(self, examples):
        """
        Tokenize and preprocess text examples.
        
        Args:
            examples: Batch of examples from dataset
            
        Returns:
            Dictionary with tokenized inputs
        """
        return self.tokenizer(
            examples['text'],
            truncation=True,
            padding='max_length',
            max_length=self.config.max_length,
            return_tensors=None
        )
    
    def prepare_datasets(self):
        """Prepare train, validation, and test datasets."""
        if self.dataset is None:
            self.load_data()
        
        # Split training data into train and validation
        train_test_split = self.dataset['train'].train_test_split(
            test_size=self.config.validation_split,
            seed=self.config.seed
        )
        
        # Tokenize datasets
        print("Tokenizing datasets...")
        self.train_dataset = train_test_split['train'].map(
            self.preprocess_function,
            batched=True,
            desc="Tokenizing train dataset"
        )
        
        self.val_dataset = train_test_split['test'].map(
            self.preprocess_function,
            batched=True,
            desc="Tokenizing validation dataset"
        )
        
        self.test_dataset = self.dataset['test'].map(
            self.preprocess_function,
            batched=True,
            desc="Tokenizing test dataset"
        )
        
        # Set format for PyTorch
        self.train_dataset.set_format(
            type='torch',
            columns=['input_ids', 'attention_mask', 'label']
        )
        self.val_dataset.set_format(
            type='torch',
            columns=['input_ids', 'attention_mask', 'label']
        )
        self.test_dataset.set_format(
            type='torch',
            columns=['input_ids', 'attention_mask', 'label']
        )
        
        print(f"Prepared datasets - Train: {len(self.train_dataset)}, "
              f"Val: {len(self.val_dataset)}, Test: {len(self.test_dataset)}")
        
        return self.train_dataset, self.val_dataset, self.test_dataset
    
    def get_dataloaders(self):
        """
        Create PyTorch DataLoaders for training.
        
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        if self.train_dataset is None:
            self.prepare_datasets()
        
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )
        
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )
        
        return train_loader, val_loader, test_loader

