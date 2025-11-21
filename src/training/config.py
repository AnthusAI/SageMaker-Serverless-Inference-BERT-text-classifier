"""
Training configuration for BERT sentiment classifier.
"""

class TrainingConfig:
    """Configuration for training the BERT sentiment classifier."""
    
    # Model configuration
    model_name = "bert-base-uncased"
    num_labels = 2  # Binary classification: positive/negative
    max_length = 512  # Maximum sequence length for BERT
    
    # Training hyperparameters
    learning_rate = 2e-5
    batch_size = 16
    num_epochs = 3
    warmup_steps = 500
    weight_decay = 0.01
    
    # Dataset configuration
    dataset_name = "imdb"
    train_split = "train"
    test_split = "test"
    validation_split = 0.1  # Split from training data
    test_data_split = None  # Use the official test split
    
    # Training settings
    seed = 42
    logging_steps = 100
    eval_steps = 500
    save_steps = 1000
    
    # Output paths
    output_dir = "model_artifacts"
    checkpoint_dir = "checkpoints"
    
    # Device configuration
    use_cuda = True  # Use GPU if available
    
    # Class labels
    label_names = ["negative", "positive"]
    
    @classmethod
    def to_dict(cls):
        """Convert config to dictionary."""
        return {
            key: value for key, value in cls.__dict__.items()
            if not key.startswith('_') and not callable(value)
        }

