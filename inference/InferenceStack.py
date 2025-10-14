"""
CDK Stack for Deploying Inference API

Deploys the inference API using either ECS Fargate or Lambda.
"""

from aws_cdk import (
    Stack,
    aws_ec2 as ec2,
    aws_ecs as ecs,
    aws_ecs_patterns as ecs_patterns,
    aws_iam as iam,
    aws_ecr_assets as ecr_assets,
    aws_apigateway as apigateway,
    aws_lambda as _lambda,
    aws_logs as logs,
    Duration,
    CfnOutput
)
from constructs import Construct
from pathlib import Path


class InferenceStack(Stack):
    """Deploy inference API using ECS Fargate."""
    
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        model_id: str,
        **kwargs
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        
        # ========================================
        # 1. VPC
        # ========================================
        vpc = ec2.Vpc(
            self, "InferenceVPC",
            max_azs=2,
            nat_gateways=1
        )
        
        # ========================================
        # 2. ECS Cluster
        # ========================================
        cluster = ecs.Cluster(
            self, "InferenceCluster",
            vpc=vpc,
            container_insights=True
        )
        
        # ========================================
        # 3. Task Role with Bedrock Permissions
        # ========================================
        task_role = iam.Role(
            self, "TaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com")
        )
        
        # Grant Bedrock access
        task_role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=[
                    "bedrock:InvokeModel",
                    "bedrock:InvokeModelWithResponseStream"
                ],
                resources=["*"]
            )
        )
        
        # ========================================
        # 4. Build Docker Image
        # ========================================
        # Create Dockerfile
        dockerfile_content = f"""
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc g++ clang llvm \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY code_optimizer/ /app/code_optimizer/

# Set environment variables
ENV MODEL_ID={model_id}
ENV PORT=8000
ENV PYTHONUNBUFFERED=1

# Expose port
EXPOSE 8000

# Run the API server
CMD ["python", "-m", "uvicorn", "code_optimizer.inference.api_server:app", "--host", "0.0.0.0", "--port", "8000"]
"""
        
        # Note: In production, you'd build and push this to ECR separately
        # For now, we'll use a placeholder
        
        # ========================================
        # 5. Fargate Service
        # ========================================
        fargate_service = ecs_patterns.ApplicationLoadBalancedFargateService(
            self, "InferenceService",
            cluster=cluster,
            cpu=2048,  # 2 vCPU
            memory_limit_mib=4096,  # 4 GB
            desired_count=1,
            task_image_options=ecs_patterns.ApplicationLoadBalancedTaskImageOptions(
                # You'll need to build and push the Docker image to ECR
                # image=ecs.ContainerImage.from_registry("your-ecr-repo/code-optimizer:latest"),
                image=ecs.ContainerImage.from_asset(
                    str(Path(__file__).parent.parent.parent),
                    file="code_optimizer/inference/Dockerfile"
                ),
                container_port=8000,
                task_role=task_role,
                environment={
                    "MODEL_ID": model_id,
                    "AWS_REGION": self.region
                },
                log_driver=ecs.LogDrivers.aws_logs(
                    stream_prefix="inference",
                    log_retention=logs.RetentionDays.ONE_WEEK
                )
            ),
            public_load_balancer=True,
            # Health check
            health_check_grace_period=Duration.seconds(60)
        )
        
        # Configure health check
        fargate_service.target_group.configure_health_check(
            path="/health",
            interval=Duration.seconds(30),
            timeout=Duration.seconds(5),
            healthy_threshold_count=2,
            unhealthy_threshold_count=3
        )
        
        # Auto-scaling
        scaling = fargate_service.service.auto_scale_task_count(
            min_capacity=1,
            max_capacity=10
        )
        
        scaling.scale_on_cpu_utilization(
            "CpuScaling",
            target_utilization_percent=70,
            scale_in_cooldown=Duration.seconds(60),
            scale_out_cooldown=Duration.seconds(60)
        )
        
        # ========================================
        # 6. Outputs
        # ========================================
        CfnOutput(
            self, "LoadBalancerURL",
            value=f"http://{fargate_service.load_balancer.load_balancer_dns_name}",
            description="URL of the inference API"
        )
        
        CfnOutput(
            self, "HealthCheckURL",
            value=f"http://{fargate_service.load_balancer.load_balancer_dns_name}/health",
            description="Health check endpoint"
        )


class LambdaInferenceStack(Stack):
    """Alternative: Deploy inference API using Lambda (for lower traffic)."""
    
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        model_id: str,
        **kwargs
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        
        # ========================================
        # 1. Lambda Function
        # ========================================
        lambda_role = iam.Role(
            self, "LambdaRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AWSLambdaBasicExecutionRole"
                )
            ]
        )
        
        # Grant Bedrock access
        lambda_role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=[
                    "bedrock:InvokeModel",
                    "bedrock:InvokeModelWithResponseStream"
                ],
                resources=["*"]
            )
        )
        
        # Create Lambda function
        inference_lambda = _lambda.DockerImageFunction(
            self, "InferenceLambda",
            code=_lambda.DockerImageCode.from_image_asset(
                str(Path(__file__).parent.parent.parent),
                file="code_optimizer/inference/Dockerfile.lambda"
            ),
            memory_size=3008,  # Max memory for better CPU
            timeout=Duration.seconds(300),  # 5 minutes
            environment={
                "MODEL_ID": model_id,
                "AWS_REGION": self.region
            },
            role=lambda_role
        )
        
        # ========================================
        # 2. API Gateway
        # ========================================
        api = apigateway.LambdaRestApi(
            self, "InferenceAPI",
            handler=inference_lambda,
            proxy=True,
            description="Code Optimizer Inference API",
            deploy_options=apigateway.StageOptions(
                throttling_rate_limit=100,
                throttling_burst_limit=200,
                logging_level=apigateway.MethodLoggingLevel.INFO,
                data_trace_enabled=True
            )
        )
        
        # ========================================
        # 3. Outputs
        # ========================================
        CfnOutput(
            self, "APIURL",
            value=api.url,
            description="API Gateway URL"
        )
        
        CfnOutput(
            self, "HealthCheckURL",
            value=f"{api.url}health",
            description="Health check endpoint"
        )


# Example Dockerfile for Lambda
LAMBDA_DOCKERFILE = """
FROM public.ecr.aws/lambda/python:3.10

# Install system dependencies
RUN yum install -y gcc gcc-c++ clang && yum clean all

# Copy requirements
COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Copy application
COPY code_optimizer/ ${LAMBDA_TASK_ROOT}/code_optimizer/

# Lambda handler
CMD ["code_optimizer.inference.lambda_handler.handler"]
"""

