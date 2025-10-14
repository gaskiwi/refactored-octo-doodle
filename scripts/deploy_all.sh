#!/bin/bash
# Complete deployment script

set -e

echo "========================================="
echo "Code Optimizer - Full Deployment"
echo "========================================="

# Load environment
if [ -f ".env" ]; then
    source .env
else
    echo "Error: .env file not found"
    exit 1
fi

# Check required variables
required_vars=("AWS_REGION" "AWS_ACCOUNT_ID" "S3_BUCKET")
for var in "${required_vars[@]}"; do
    if [ -z "${!var}" ]; then
        echo "Error: $var not set in .env"
        exit 1
    fi
done

# Activate virtual environment
source venv/bin/activate

# Step 1: Deploy Training Infrastructure
echo ""
echo "Step 1: Deploying Training Infrastructure..."
cd infrastructure
cdk bootstrap aws://$AWS_ACCOUNT_ID/$AWS_REGION || true
cdk deploy CodeOptimizerTrainingStack --require-approval never

# Save outputs
echo "Fetching stack outputs..."
STACK_OUTPUTS=$(aws cloudformation describe-stacks \
    --stack-name CodeOptimizerTrainingStack \
    --region $AWS_REGION \
    --query 'Stacks[0].Outputs' \
    --output json)

export DATA_BUCKET=$(echo $STACK_OUTPUTS | jq -r '.[] | select(.OutputKey=="DataBucketName") | .OutputValue')
export EFS_ID=$(echo $STACK_OUTPUTS | jq -r '.[] | select(.OutputKey=="EFSFileSystemId") | .OutputValue')

echo "✓ Training infrastructure deployed"
echo "  Data Bucket: $DATA_BUCKET"
echo "  EFS ID: $EFS_ID"

cd ..

# Step 2: Generate Dataset (if not exists)
echo ""
echo "Step 2: Checking for existing datasets..."
if aws s3 ls s3://$DATA_BUCKET/datasets/train.jsonl.gz &> /dev/null; then
    echo "✓ Training dataset already exists"
else
    echo "Generating dataset..."
    echo "This will take several hours. Press Ctrl+C to skip and upload manually later."
    read -p "Continue with dataset generation? (y/N) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        python -m dataset_generation.code_collector
        python -m dataset_generation.compiler_pipeline
        python -m dataset_generation.dataset_formatter
        
        # Upload to S3
        aws s3 cp train.jsonl.gz s3://$DATA_BUCKET/datasets/
        aws s3 cp val.jsonl.gz s3://$DATA_BUCKET/datasets/
        aws s3 cp test.jsonl.gz s3://$DATA_BUCKET/datasets/
        echo "✓ Dataset uploaded to S3"
    else
        echo "Skipping dataset generation"
    fi
fi

# Step 3: Train Model
echo ""
echo "Step 3: Training Model..."
echo "This will take 3-7 days depending on the method chosen."
read -p "Start training now? (y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Choose training method:"
    echo "1) AWS Bedrock (simpler, managed)"
    echo "2) SageMaker (more control, Spot instances)"
    read -p "Enter choice (1 or 2): " training_choice
    
    JOB_NAME="code-optimizer-$(date +%Y%m%d-%H%M%S)"
    
    if [ "$training_choice" = "1" ]; then
        python -m training.bedrock_finetune \
            --train s3://$DATA_BUCKET/datasets/train.jsonl.gz \
            --val s3://$DATA_BUCKET/datasets/val.jsonl.gz \
            --bucket $DATA_BUCKET \
            --job-name $JOB_NAME
    else
        python -m training.sagemaker_finetune \
            --train-uri s3://$DATA_BUCKET/datasets/train.jsonl.gz \
            --val-uri s3://$DATA_BUCKET/datasets/val.jsonl.gz \
            --output-uri s3://$DATA_BUCKET/models/ \
            --job-name $JOB_NAME
    fi
    
    echo "Training job started: $JOB_NAME"
    echo "Monitor progress in AWS console or CLI"
else
    echo "Skipping training - deploy after training completes"
    echo "Run: python -m training.bedrock_finetune --help"
    exit 0
fi

# Step 4: Wait for training (optional)
echo ""
read -p "Wait for training to complete? (y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Monitoring training job..."
    # This would poll for completion - implementation depends on service used
    echo "Note: This can take days. Recommend running deployment script again after training."
else
    echo "Continuing to next steps..."
fi

# Step 5: Evaluate Model
echo ""
echo "Step 5: Evaluating Model..."
if [ -n "$MODEL_ID" ]; then
    python -m evaluation.metrics --model-id $MODEL_ID
    python -m evaluation.benchmark --model-id $MODEL_ID
    echo "✓ Evaluation complete"
else
    echo "MODEL_ID not set - skipping evaluation"
    echo "Set MODEL_ID in .env after training completes"
fi

# Step 6: Deploy Inference API
echo ""
echo "Step 6: Deploying Inference API..."
if [ -n "$MODEL_ID" ]; then
    cd inference
    
    # Build and push Docker image
    echo "Building Docker image..."
    docker build -t code-optimizer:latest .
    
    # Push to ECR
    aws ecr get-login-password --region $AWS_REGION | \
        docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com
    
    aws ecr create-repository --repository-name code-optimizer --region $AWS_REGION || true
    
    docker tag code-optimizer:latest $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/code-optimizer:latest
    docker push $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/code-optimizer:latest
    
    # Deploy with CDK
    cd ../infrastructure
    cdk deploy InferenceStack --require-approval never -c modelId=$MODEL_ID
    
    # Get API URL
    API_URL=$(aws cloudformation describe-stacks \
        --stack-name InferenceStack \
        --region $AWS_REGION \
        --query 'Stacks[0].Outputs[?OutputKey==`LoadBalancerURL`].OutputValue' \
        --output text)
    
    echo "✓ Inference API deployed"
    echo "  API URL: $API_URL"
    
    # Test the API
    echo "Testing API..."
    curl $API_URL/health
    
    cd ..
else
    echo "MODEL_ID not set - skipping API deployment"
    echo "Set MODEL_ID in .env and run: cd infrastructure && cdk deploy InferenceStack"
fi

echo ""
echo "========================================="
echo "Deployment Complete!"
echo "========================================="
echo ""
echo "Summary:"
echo "  Training Infrastructure: Deployed"
echo "  Dataset: $([ -f "train.jsonl.gz" ] && echo "Generated" || echo "Pending")"
echo "  Model Training: $([ -n "$MODEL_ID" ] && echo "Complete" || echo "In Progress")"
echo "  Inference API: $([ -n "$API_URL" ] && echo "Deployed at $API_URL" || echo "Pending")"
echo ""
echo "Next steps:"
if [ -z "$MODEL_ID" ]; then
    echo "1. Wait for training to complete"
    echo "2. Set MODEL_ID in .env"
    echo "3. Re-run: ./scripts/deploy_all.sh"
else
    echo "1. Test the API: curl $API_URL/optimize -X POST -d '{...}'"
    echo "2. Monitor metrics: curl $API_URL/metrics"
    echo "3. Check CloudWatch logs for issues"
fi
echo ""

