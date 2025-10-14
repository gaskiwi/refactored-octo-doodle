# Deployment Guide

Complete guide for deploying the Code-to-Assembly Optimizer system to AWS.

## Prerequisites

### AWS Account Setup

1. **Create AWS Account**: Ensure you have an AWS account with appropriate permissions
2. **Configure AWS CLI**:
   ```bash
   aws configure
   # Enter your AWS Access Key ID, Secret Access Key, and region
   ```

3. **Install AWS CDK**:
   ```bash
   npm install -g aws-cdk
   cdk --version
   ```

4. **Bootstrap CDK** (first time only):
   ```bash
   cdk bootstrap aws://ACCOUNT-ID/REGION
   ```

### Service Limits

Request limit increases if needed:
- EC2 Spot Instances: At least 8 g5.xlarge instances
- SageMaker: Training job limits
- Bedrock: Model access (request via AWS console)

## Step-by-Step Deployment

### Step 1: Prepare Environment

```bash
# Clone repository
cd code_optimizer

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
cat > .env << EOF
GITHUB_TOKEN=your_github_personal_access_token
AWS_REGION=us-west-2
AWS_ACCOUNT_ID=your_account_id
S3_BUCKET=your-unique-bucket-name
EOF

source .env  # Load environment variables
```

### Step 2: Deploy Training Infrastructure

```bash
cd infrastructure

# Review what will be deployed
cdk synth

# Deploy the stack
cdk deploy CodeOptimizerTrainingStack

# Save the outputs
# - DataBucketName: S3 bucket for datasets
# - EFSFileSystemId: Shared file system
# - TrainingRoleArn: IAM role ARN
```

**What gets created:**
- VPC with 2 availability zones
- EFS file system for shared storage
- S3 bucket for datasets and models
- Auto Scaling Group with Spot Fleet
- IAM roles with necessary permissions
- Security groups
- SSM parameters for configuration

**Estimated time**: 5-10 minutes
**Cost**: ~$0.50/hour when instances are running, $0 when scaled to zero

### Step 3: Generate Training Dataset

```bash
# Start dataset generation instances
aws autoscaling set-desired-capacity \
    --auto-scaling-group-name CodeOptimizerTrainingStack-SpotFleetASG \
    --desired-capacity 4

# SSH into an instance (via SSM)
aws ssm start-session --target i-1234567890abcdef0

# On the instance, run data collection
cd /opt/code_optimizer
export GITHUB_TOKEN=your_token

# Collect code
python -m dataset_generation.code_collector

# Compile to assembly
python -m dataset_generation.compiler_pipeline

# Format dataset
python -m dataset_generation.dataset_formatter

# Upload to S3
aws s3 cp train.jsonl.gz s3://$S3_BUCKET/datasets/
aws s3 cp val.jsonl.gz s3://$S3_BUCKET/datasets/
aws s3 cp test.jsonl.gz s3://$S3_BUCKET/datasets/
```

**Alternative: Run locally**
```bash
# If you have good bandwidth, run locally
python -m dataset_generation.code_collector
python -m dataset_generation.compiler_pipeline
python -m dataset_generation.dataset_formatter

# Upload to S3
aws s3 cp *.jsonl.gz s3://$S3_BUCKET/datasets/
```

**Estimated time**: 12-24 hours for 100K functions
**Cost**: ~$50-100 depending on instance count

### Step 4: Train the Model

#### Option A: AWS Bedrock (Recommended)

```bash
# Ensure you have Bedrock access
aws bedrock list-foundation-models --region us-west-2

# Start fine-tuning
python -m training.bedrock_finetune \
    --train s3://$S3_BUCKET/datasets/train.jsonl.gz \
    --val s3://$S3_BUCKET/datasets/val.jsonl.gz \
    --bucket $S3_BUCKET \
    --job-name code-optimizer-$(date +%Y%m%d) \
    --config training/config.yaml

# Monitor progress
aws bedrock get-model-customization-job \
    --job-identifier code-optimizer-YYYYMMDD
```

**Estimated time**: 3-5 days
**Cost**: $1,000-2,000

#### Option B: SageMaker with Spot Instances

```bash
# Update config with correct paths
vim training/config.yaml

# Start training
python -m training.sagemaker_finetune \
    --train-uri s3://$S3_BUCKET/datasets/train.jsonl.gz \
    --val-uri s3://$S3_BUCKET/datasets/val.jsonl.gz \
    --output-uri s3://$S3_BUCKET/models/ \
    --job-name code-optimizer-$(date +%Y%m%d)

# Monitor via console or CLI
aws sagemaker describe-training-job \
    --training-job-name code-optimizer-YYYYMMDD
```

**Estimated time**: 5-7 days (with potential Spot interruptions)
**Cost**: $800-1,500

### Step 5: Evaluate the Model

```bash
# Download trained model artifacts
aws s3 cp s3://$S3_BUCKET/models/code-optimizer-YYYYMMDD/model.tar.gz .
tar -xzf model.tar.gz

# Set model ID in environment
export MODEL_ID=your_bedrock_model_arn  # or local model path

# Run evaluation
python -m evaluation.metrics \
    --test-data s3://$S3_BUCKET/datasets/test.jsonl.gz \
    --model-id $MODEL_ID

# Run benchmarks
python -m evaluation.benchmark \
    --test-data s3://$S3_BUCKET/datasets/test.jsonl.gz \
    --model-id $MODEL_ID \
    --output-file benchmark_results.json

# Review results
cat benchmark_results.json | jq '.summary'
```

**Estimated time**: 2-4 hours
**Cost**: ~$20-50

### Step 6: Deploy Inference API

#### Build and Test Locally First

```bash
cd inference

# Build Docker image
docker build -t code-optimizer:latest .

# Test locally
docker run -p 8000:8000 \
    -e MODEL_ID=$MODEL_ID \
    -e AWS_REGION=$AWS_REGION \
    -e AWS_ACCESS_KEY_ID=$AWS_ACCESS_KEY_ID \
    -e AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY \
    code-optimizer:latest

# Test the API
curl http://localhost:8000/health

curl -X POST http://localhost:8000/optimize \
    -H "Content-Type: application/json" \
    -d '{
        "source_code": "int add(int a, int b) { return a + b; }",
        "language": "c"
    }'
```

#### Deploy to AWS

```bash
# Push to ECR
aws ecr create-repository --repository-name code-optimizer
aws ecr get-login-password --region $AWS_REGION | \
    docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com

docker tag code-optimizer:latest \
    $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/code-optimizer:latest
    
docker push $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/code-optimizer:latest

# Deploy via CDK
cd ../infrastructure

# Update InferenceStack with your model ID
# Edit app.py or pass as parameter

cdk deploy InferenceStack \
    -c modelId=$MODEL_ID

# Note the LoadBalancerURL from outputs
```

**Estimated time**: 15-20 minutes
**Cost**: ~$200-300/month for minimal traffic

### Step 7: Configure Auto-scaling

```bash
# Set up CloudWatch alarms for auto-scaling
aws cloudwatch put-metric-alarm \
    --alarm-name code-optimizer-high-cpu \
    --alarm-description "Scale up when CPU > 70%" \
    --metric-name CPUUtilization \
    --namespace AWS/ECS \
    --statistic Average \
    --period 300 \
    --threshold 70 \
    --comparison-operator GreaterThanThreshold \
    --evaluation-periods 2

# Configure scaling policies
aws application-autoscaling register-scalable-target \
    --service-namespace ecs \
    --resource-id service/InferenceCluster/InferenceService \
    --scalable-dimension ecs:service:DesiredCount \
    --min-capacity 1 \
    --max-capacity 10
```

### Step 8: Set Up Monitoring

```bash
# Create CloudWatch dashboard
aws cloudwatch put-dashboard \
    --dashboard-name CodeOptimizer \
    --dashboard-body file://dashboard.json

# Set up alarms for errors
aws cloudwatch put-metric-alarm \
    --alarm-name code-optimizer-errors \
    --alarm-description "Alert on high error rate" \
    --metric-name 5XXError \
    --namespace AWS/ApplicationELB \
    --statistic Sum \
    --period 300 \
    --threshold 10 \
    --comparison-operator GreaterThanThreshold \
    --evaluation-periods 1 \
    --alarm-actions arn:aws:sns:$AWS_REGION:$AWS_ACCOUNT_ID:alerts
```

## Production Checklist

- [ ] Set up proper IAM roles with least privilege
- [ ] Enable CloudWatch logging and monitoring
- [ ] Configure API authentication (API keys, OAuth)
- [ ] Set up rate limiting and throttling
- [ ] Enable AWS WAF for API protection
- [ ] Configure backup strategy for S3 data
- [ ] Set up CI/CD pipeline
- [ ] Enable cost allocation tags
- [ ] Configure alerting for errors and anomalies
- [ ] Set up log aggregation and analysis
- [ ] Perform load testing
- [ ] Document API for users
- [ ] Set up staging environment
- [ ] Configure disaster recovery plan

## Maintenance

### Updating the Model

```bash
# Train new version
python -m training.bedrock_finetune \
    --train s3://$S3_BUCKET/datasets/train_v2.jsonl.gz \
    --val s3://$S3_BUCKET/datasets/val_v2.jsonl.gz \
    --job-name code-optimizer-v2

# Test new model
export MODEL_ID=new_model_arn
python -m evaluation.metrics --model-id $MODEL_ID

# Deploy with blue-green deployment
cdk deploy InferenceStack -c modelId=$NEW_MODEL_ID -c deploymentType=blue-green

# Monitor for issues, then complete cutover
```

### Scaling Down

```bash
# Scale inference API to zero (during low usage)
aws ecs update-service \
    --cluster InferenceCluster \
    --service InferenceService \
    --desired-count 0

# Scale training infrastructure to zero
aws autoscaling set-desired-capacity \
    --auto-scaling-group-name CodeOptimizerTrainingStack-SpotFleetASG \
    --desired-capacity 0
```

### Cost Optimization

1. **Use Spot Instances**: Already configured in training stack
2. **Schedule scaling**: Scale down during off-hours
3. **Monitor usage**: Use Cost Explorer to identify optimization opportunities
4. **S3 lifecycle policies**: Move old datasets to Glacier
5. **Right-size instances**: Monitor metrics and adjust instance types

## Troubleshooting

### Deployment Fails

```bash
# Check CDK errors
cdk deploy --verbose

# Check CloudFormation events
aws cloudformation describe-stack-events \
    --stack-name CodeOptimizerTrainingStack

# Roll back if needed
cdk destroy CodeOptimizerTrainingStack
```

### Training Job Fails

```bash
# Check training logs
aws logs tail /aws/sagemaker/TrainingJobs --follow

# Check for Spot interruptions
aws ec2 describe-spot-instance-requests

# Restart from checkpoint
# (automatically handled if checkpoint S3 URI is configured)
```

### API Not Responding

```bash
# Check service status
aws ecs describe-services \
    --cluster InferenceCluster \
    --services InferenceService

# Check task logs
aws logs tail /ecs/inference --follow

# Check load balancer health
aws elbv2 describe-target-health \
    --target-group-arn <target-group-arn>
```

## Security Best Practices

1. **Secrets Management**: Use AWS Secrets Manager for API keys and tokens
2. **Network Security**: Use VPC endpoints, private subnets
3. **Encryption**: Enable encryption at rest and in transit
4. **Access Control**: Use IAM roles, not access keys
5. **Audit Logging**: Enable CloudTrail for all API calls
6. **Vulnerability Scanning**: Use ECR image scanning
7. **API Security**: Implement authentication, rate limiting, input validation

## Support

For deployment issues:
- Check CloudWatch logs
- Review CloudFormation events
- Consult AWS documentation
- Open GitHub issue with deployment logs

