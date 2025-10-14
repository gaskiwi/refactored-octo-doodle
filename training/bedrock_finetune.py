"""
AWS Bedrock Fine-tuning

Managed fine-tuning of CodeLlama using AWS Bedrock.
"""

import boto3
import json
import time
from datetime import datetime
from typing import Dict, Optional
import yaml


class BedrockFineTuner:
    """Fine-tune models using AWS Bedrock managed service."""
    
    def __init__(self, config_path: str = "config.yaml", region: str = "us-west-2"):
        """
        Initialize Bedrock fine-tuner.
        
        Args:
            config_path: Path to configuration file
            region: AWS region
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.region = region
        self.bedrock_client = boto3.client('bedrock', region_name=region)
        self.s3_client = boto3.client('s3', region_name=region)
        
    def prepare_training_data(
        self,
        train_file: str,
        val_file: str,
        s3_bucket: str,
        s3_prefix: str = "bedrock_training_data"
    ) -> tuple[str, str]:
        """
        Prepare and upload training data for Bedrock.
        
        Bedrock expects JSONL format with specific structure.
        
        Args:
            train_file: Local path to training data
            val_file: Local path to validation data
            s3_bucket: S3 bucket name
            s3_prefix: S3 prefix for uploaded data
            
        Returns:
            Tuple of (train_s3_uri, val_s3_uri)
        """
        print("Preparing training data for Bedrock...")
        
        # Upload training data
        train_key = f"{s3_prefix}/train.jsonl"
        self.s3_client.upload_file(train_file, s3_bucket, train_key)
        train_s3_uri = f"s3://{s3_bucket}/{train_key}"
        print(f"Training data uploaded to {train_s3_uri}")
        
        # Upload validation data
        val_key = f"{s3_prefix}/validation.jsonl"
        self.s3_client.upload_file(val_file, s3_bucket, val_key)
        val_s3_uri = f"s3://{s3_bucket}/{val_key}"
        print(f"Validation data uploaded to {val_s3_uri}")
        
        return train_s3_uri, val_s3_uri
    
    def create_fine_tuning_job(
        self,
        job_name: str,
        base_model_id: str,
        training_data_uri: str,
        validation_data_uri: Optional[str] = None,
        output_data_uri: Optional[str] = None,
        role_arn: Optional[str] = None,
        hyperparameters: Optional[Dict] = None
    ) -> str:
        """
        Create a Bedrock fine-tuning job.
        
        Args:
            job_name: Name for the fine-tuning job
            base_model_id: Base model identifier
            training_data_uri: S3 URI for training data
            validation_data_uri: S3 URI for validation data
            output_data_uri: S3 URI for output model
            role_arn: IAM role ARN
            hyperparameters: Training hyperparameters
            
        Returns:
            Job ARN
        """
        print(f"Creating fine-tuning job: {job_name}")
        
        # Use config defaults if not provided
        bedrock_config = self.config['bedrock']
        role_arn = role_arn or bedrock_config['role_arn']
        output_data_uri = output_data_uri or bedrock_config['output_data_uri']
        hyperparameters = hyperparameters or bedrock_config['hyperparameters']
        
        # Create job
        try:
            response = self.bedrock_client.create_model_customization_job(
                jobName=job_name,
                customModelName=f"{job_name}-model",
                roleArn=role_arn,
                baseModelIdentifier=base_model_id,
                trainingDataConfig={
                    's3Uri': training_data_uri
                },
                validationDataConfig={
                    's3Uri': validation_data_uri
                } if validation_data_uri else {},
                outputDataConfig={
                    's3Uri': output_data_uri
                },
                hyperParameters=hyperparameters
            )
            
            job_arn = response['jobArn']
            print(f"Fine-tuning job created: {job_arn}")
            return job_arn
            
        except Exception as e:
            print(f"Error creating fine-tuning job: {e}")
            raise
    
    def get_job_status(self, job_name: str) -> Dict:
        """
        Get the status of a fine-tuning job.
        
        Args:
            job_name: Name of the fine-tuning job
            
        Returns:
            Job status dictionary
        """
        try:
            response = self.bedrock_client.get_model_customization_job(
                jobIdentifier=job_name
            )
            return response
        except Exception as e:
            print(f"Error getting job status: {e}")
            raise
    
    def monitor_job(self, job_name: str, poll_interval: int = 60):
        """
        Monitor a fine-tuning job until completion.
        
        Args:
            job_name: Name of the fine-tuning job
            poll_interval: Seconds between status checks
        """
        print(f"Monitoring job: {job_name}")
        print("This may take several hours...")
        
        start_time = time.time()
        
        while True:
            status = self.get_job_status(job_name)
            current_status = status['status']
            
            elapsed = time.time() - start_time
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            
            print(f"[{elapsed_str}] Status: {current_status}")
            
            if current_status == 'Completed':
                print("Fine-tuning completed successfully!")
                print(f"Output model: {status.get('outputModelArn')}")
                return status
            elif current_status == 'Failed':
                print(f"Fine-tuning failed: {status.get('failureMessage')}")
                return status
            elif current_status == 'Stopped':
                print("Fine-tuning was stopped")
                return status
            
            # Still running, wait before next check
            time.sleep(poll_interval)
    
    def list_fine_tuned_models(self) -> list:
        """
        List all custom fine-tuned models.
        
        Returns:
            List of model summaries
        """
        try:
            response = self.bedrock_client.list_custom_models()
            models = response.get('modelSummaries', [])
            
            print(f"Found {len(models)} custom models:")
            for model in models:
                print(f"  - {model['modelName']} ({model['modelArn']})")
            
            return models
        except Exception as e:
            print(f"Error listing models: {e}")
            return []
    
    def run_full_training(
        self,
        train_file: str,
        val_file: str,
        s3_bucket: str,
        job_name: Optional[str] = None
    ) -> str:
        """
        Run complete fine-tuning workflow.
        
        Args:
            train_file: Local training data file
            val_file: Local validation data file
            s3_bucket: S3 bucket for data and models
            job_name: Optional job name (auto-generated if None)
            
        Returns:
            Fine-tuned model ARN
        """
        # Generate job name if not provided
        if job_name is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            job_name = f"code-optimizer-{timestamp}"
        
        # Step 1: Prepare and upload data
        train_uri, val_uri = self.prepare_training_data(
            train_file, val_file, s3_bucket
        )
        
        # Step 2: Create fine-tuning job
        job_arn = self.create_fine_tuning_job(
            job_name=job_name,
            base_model_id=self.config['bedrock']['model_id'],
            training_data_uri=train_uri,
            validation_data_uri=val_uri
        )
        
        # Step 3: Monitor until completion
        result = self.monitor_job(job_name)
        
        if result['status'] == 'Completed':
            model_arn = result['outputModelArn']
            print(f"\nTraining complete!")
            print(f"Model ARN: {model_arn}")
            return model_arn
        else:
            raise RuntimeError(f"Training failed with status: {result['status']}")


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tune model with AWS Bedrock")
    parser.add_argument("--train", required=True, help="Training data file")
    parser.add_argument("--val", required=True, help="Validation data file")
    parser.add_argument("--bucket", required=True, help="S3 bucket name")
    parser.add_argument("--job-name", help="Fine-tuning job name")
    parser.add_argument("--config", default="config.yaml", help="Config file")
    parser.add_argument("--region", default="us-west-2", help="AWS region")
    
    args = parser.parse_args()
    
    # Create fine-tuner
    finetuner = BedrockFineTuner(config_path=args.config, region=args.region)
    
    # Run training
    model_arn = finetuner.run_full_training(
        train_file=args.train,
        val_file=args.val,
        s3_bucket=args.bucket,
        job_name=args.job_name
    )
    
    print(f"\nFine-tuned model ready: {model_arn}")


if __name__ == '__main__':
    main()

