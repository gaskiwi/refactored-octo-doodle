"""
SageMaker Fine-tuning with Spot Instances

More control over training with SageMaker Training Jobs using Spot instances
for cost optimization.
"""

import boto3
import sagemaker
from sagemaker.huggingface import HuggingFace
from sagemaker.inputs import TrainingInput
import yaml
import json
import time
from pathlib import Path
from typing import Dict, Optional


class SageMakerFineTuner:
    """Fine-tune models using SageMaker with cost-optimized Spot instances."""
    
    TRAINING_SCRIPT = """
# training_script.py - Will be uploaded to SageMaker
import os
import json
import argparse
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

def parse_args():
    parser = argparse.ArgumentParser()
    
    # Model arguments
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--max_seq_length", type=int, default=8192)
    
    # Training arguments
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    
    # LoRA arguments
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    
    # SageMaker specific
    parser.add_argument("--output_dir", type=str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train_data", type=str, default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--val_data", type=str, default=os.environ.get("SM_CHANNEL_VALIDATION"))
    
    return parser.parse_args()

def load_data(train_path, val_path):
    \"\"\"Load training and validation data.\"\"\"
    train_dataset = load_dataset('json', data_files=train_path, split='train')
    val_dataset = load_dataset('json', data_files=val_path, split='train')
    return train_dataset, val_dataset

def prepare_model_and_tokenizer(model_name, lora_config):
    \"\"\"Load and prepare model with LoRA.\"\"\"
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        use_cache=False
    )
    
    # Apply LoRA
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, tokenizer

def preprocess_function(examples, tokenizer, max_length):
    \"\"\"Tokenize examples.\"\"\"
    # Combine input and output for causal LM training
    texts = [
        f"{inp}\\n{out}" 
        for inp, out in zip(examples['input'], examples['output'])
    ]
    
    return tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )

def main():
    args = parse_args()
    
    print("Loading data...")
    train_dataset, val_dataset = load_data(args.train_data, args.val_data)
    
    print("Preparing model and tokenizer...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model, tokenizer = prepare_model_and_tokenizer(args.model_name, lora_config)
    
    print("Tokenizing datasets...")
    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer, args.max_seq_length),
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    val_dataset = val_dataset.map(
        lambda x: preprocess_function(x, tokenizer, args.max_seq_length),
        batched=True,
        remove_columns=val_dataset.column_names
    )
    
    print("Setting up training...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=True,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        load_best_model_at_end=True,
        report_to="none"
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator
    )
    
    print("Starting training...")
    trainer.train()
    
    print("Saving final model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    print("Training complete!")

if __name__ == "__main__":
    main()
"""
    
    def __init__(self, config_path: str = "config.yaml", region: str = "us-west-2"):
        """
        Initialize SageMaker fine-tuner.
        
        Args:
            config_path: Path to configuration file
            region: AWS region
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.region = region
        self.session = sagemaker.Session(boto3.Session(region_name=region))
        self.role = self._get_execution_role()
        
    def _get_execution_role(self) -> str:
        """Get SageMaker execution role from config or environment."""
        # Try to get from config
        role_arn = self.config.get('bedrock', {}).get('role_arn')
        if role_arn:
            return role_arn
        
        # Fallback to SageMaker default
        try:
            return sagemaker.get_execution_role()
        except Exception as e:
            raise ValueError(
                f"Could not determine execution role. "
                f"Please set it in config.yaml or environment. Error: {e}"
            )
    
    def create_training_script(self, output_dir: str = "./sagemaker_training"):
        """
        Create the training script file for SageMaker.
        
        Args:
            output_dir: Directory to save the training script
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        script_file = output_path / "train.py"
        with open(script_file, 'w') as f:
            f.write(self.TRAINING_SCRIPT.strip())
        
        # Create requirements.txt for training dependencies
        requirements_file = output_path / "requirements.txt"
        with open(requirements_file, 'w') as f:
            f.write("""
transformers>=4.36.0
datasets>=2.14.0
peft>=0.7.0
accelerate>=0.25.0
bitsandbytes>=0.41.0
scipy
""".strip())
        
        print(f"Training script created at {script_file}")
        return str(script_file)
    
    def create_training_job(
        self,
        job_name: str,
        train_s3_uri: str,
        val_s3_uri: str,
        output_s3_uri: str,
        script_path: str = "./sagemaker_training/train.py",
        checkpoint_s3_uri: Optional[str] = None
    ) -> HuggingFace:
        """
        Create and start a SageMaker training job.
        
        Args:
            job_name: Name for the training job
            train_s3_uri: S3 URI for training data
            val_s3_uri: S3 URI for validation data
            output_s3_uri: S3 URI for output model
            script_path: Path to training script
            checkpoint_s3_uri: S3 URI for checkpoints
            
        Returns:
            HuggingFace estimator
        """
        print(f"Creating SageMaker training job: {job_name}")
        
        # Get configuration
        sm_config = self.config['sagemaker']
        training_config = self.config['training']
        lora_config = self.config['lora']
        model_config = self.config['model']
        
        # Hyperparameters for training script
        hyperparameters = {
            'model_name': model_config['base_model_id'],
            'max_seq_length': self.config['dataset']['max_seq_length'],
            'num_train_epochs': training_config['num_train_epochs'],
            'per_device_train_batch_size': training_config['per_device_train_batch_size'],
            'gradient_accumulation_steps': training_config['gradient_accumulation_steps'],
            'learning_rate': training_config['learning_rate'],
            'warmup_ratio': training_config['warmup_ratio'],
            'weight_decay': training_config['weight_decay'],
            'lora_r': lora_config['r'],
            'lora_alpha': lora_config['lora_alpha'],
            'lora_dropout': lora_config['lora_dropout'],
        }
        
        # Create HuggingFace estimator
        estimator = HuggingFace(
            entry_point=script_path,
            role=self.role,
            instance_type=sm_config['instance_type'],
            instance_count=sm_config['instance_count'],
            transformers_version='4.36.0',
            pytorch_version='2.1.0',
            py_version='py310',
            hyperparameters=hyperparameters,
            output_path=output_s3_uri,
            use_spot_instances=sm_config['use_spot_instances'],
            max_run=sm_config['max_run'],
            max_wait=sm_config['max_wait'],
            checkpoint_s3_uri=checkpoint_s3_uri,
            checkpoint_local_path=sm_config.get('checkpoint_local_path'),
            base_job_name=job_name,
            environment={
                'PYTORCH_CUDA_ALLOC_CONF': 'max_split_size_mb:512'
            }
        )
        
        # Start training
        training_input = TrainingInput(train_s3_uri, content_type='application/json')
        validation_input = TrainingInput(val_s3_uri, content_type='application/json')
        
        estimator.fit({
            'train': training_input,
            'validation': validation_input
        })
        
        return estimator
    
    def monitor_job(self, estimator: HuggingFace):
        """
        Monitor training job progress.
        
        Args:
            estimator: HuggingFace estimator
        """
        job_name = estimator.latest_training_job.name
        print(f"Monitoring training job: {job_name}")
        print(f"View logs at: https://console.aws.amazon.com/sagemaker/home?region={self.region}#/jobs/{job_name}")
        
        # The estimator.fit() call blocks until completion
        # Additional monitoring can be done via CloudWatch logs
        
        if estimator.model_data:
            print(f"Training complete! Model artifacts: {estimator.model_data}")
            return estimator.model_data
        else:
            print("Training failed or was stopped")
            return None
    
    def run_full_training(
        self,
        train_s3_uri: str,
        val_s3_uri: str,
        output_s3_uri: str,
        job_name: Optional[str] = None
    ) -> str:
        """
        Run complete fine-tuning workflow with SageMaker.
        
        Args:
            train_s3_uri: S3 URI for training data
            val_s3_uri: S3 URI for validation data
            output_s3_uri: S3 URI for output model
            job_name: Optional job name
            
        Returns:
            S3 URI of trained model
        """
        if job_name is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            job_name = f"code-optimizer-{timestamp}"
        
        # Create training script
        script_path = self.create_training_script()
        
        # Create and start training job
        estimator = self.create_training_job(
            job_name=job_name,
            train_s3_uri=train_s3_uri,
            val_s3_uri=val_s3_uri,
            output_s3_uri=output_s3_uri,
            script_path=script_path
        )
        
        # Monitor to completion
        model_uri = self.monitor_job(estimator)
        
        if model_uri:
            print(f"\nTraining complete! Model saved to: {model_uri}")
            return model_uri
        else:
            raise RuntimeError("Training failed")


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tune model with SageMaker")
    parser.add_argument("--train-uri", required=True, help="S3 URI for training data")
    parser.add_argument("--val-uri", required=True, help="S3 URI for validation data")
    parser.add_argument("--output-uri", required=True, help="S3 URI for output model")
    parser.add_argument("--job-name", help="Training job name")
    parser.add_argument("--config", default="config.yaml", help="Config file")
    parser.add_argument("--region", default="us-west-2", help="AWS region")
    
    args = parser.parse_args()
    
    # Create fine-tuner
    finetuner = SageMakerFineTuner(config_path=args.config, region=args.region)
    
    # Run training
    model_uri = finetuner.run_full_training(
        train_s3_uri=args.train_uri,
        val_s3_uri=args.val_uri,
        output_s3_uri=args.output_uri,
        job_name=args.job_name
    )
    
    print(f"\nFine-tuned model ready at: {model_uri}")


if __name__ == '__main__':
    main()

