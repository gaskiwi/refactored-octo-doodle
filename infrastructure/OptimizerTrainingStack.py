"""
CDK Stack for Code Optimizer Training Infrastructure

Adapted from RL_Trader_2/AWS_Stack.py to support LLM fine-tuning workloads.
"""

from aws_cdk import (
    Stack,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_efs as efs,
    aws_s3 as s3,
    aws_autoscaling as autoscaling,
    aws_ssm as ssm,
    aws_sagemaker as sagemaker,
    Duration,
    RemovalPolicy,
    CfnOutput
)
from constructs import Construct


class OptimizerTrainingStack(Stack):
    """CDK Stack for training the code optimizer model."""
    
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        
        # ========================================
        # 1. VPC for Training Infrastructure
        # ========================================
        vpc = ec2.Vpc(
            self, "OptimizerVPC",
            max_azs=2,
            nat_gateways=1  # Cost optimization - single NAT gateway
        )
        
        # ========================================
        # 2. S3 Bucket for Datasets and Models
        # ========================================
        data_bucket = s3.Bucket(
            self, "OptimizerDataBucket",
            versioned=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
            removal_policy=RemovalPolicy.RETAIN,  # Don't delete data
            lifecycle_rules=[
                s3.LifecycleRule(
                    # Move old versions to cheaper storage
                    noncurrent_version_transitions=[
                        s3.NoncurrentVersionTransition(
                            storage_class=s3.StorageClass.GLACIER,
                            transition_after=Duration.days(30)
                        )
                    ]
                )
            ]
        )
        
        # ========================================
        # 3. EFS for Shared Storage
        # ========================================
        file_system = efs.FileSystem(
            self, "OptimizerFileSystem",
            vpc=vpc,
            performance_mode=efs.PerformanceMode.GENERAL_PURPOSE,
            throughput_mode=efs.ThroughputMode.BURSTING,
            removal_policy=RemovalPolicy.DESTROY,  # Can recreate if needed
            encrypted=True
        )
        
        # ========================================
        # 4. IAM Role for Training Instances
        # ========================================
        training_role = iam.Role(
            self, "TrainingInstanceRole",
            assumed_by=iam.CompositePrincipal(
                iam.ServicePrincipal("ec2.amazonaws.com"),
                iam.ServicePrincipal("sagemaker.amazonaws.com")
            ),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess"),
            ]
        )
        
        # Grant access to S3 bucket
        data_bucket.grant_read_write(training_role)
        
        # Grant Bedrock access
        training_role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=[
                    "bedrock:*",
                    "bedrock-runtime:*"
                ],
                resources=["*"]
            )
        )
        
        # Grant CloudWatch logs access
        training_role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=[
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents"
                ],
                resources=["*"]
            )
        )
        
        # ========================================
        # 5. Security Group for Training Instances
        # ========================================
        training_sg = ec2.SecurityGroup(
            self, "TrainingSecurityGroup",
            vpc=vpc,
            description="Security group for training instances",
            allow_all_outbound=True
        )
        
        # Allow instances to communicate with each other (for distributed training)
        training_sg.add_ingress_rule(
            peer=training_sg,
            connection=ec2.Port.all_traffic(),
            description="Allow inter-instance communication for distributed training"
        )
        
        # Allow EFS access
        file_system.connections.allow_default_port_from(training_sg)
        
        # ========================================
        # 6. Launch Template for Spot Fleet
        # ========================================
        # User data script for dataset generation and compilation
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "#!/bin/bash",
            "set -euxo pipefail",
            "",
            "# Update system",
            "yum update -y",
            "yum install -y gcc gcc-c++ clang llvm git python3-pip nfs-utils",
            "",
            "# Mount EFS",
            f"mkdir -p /mnt/efs",
            f"mount -t nfs4 -o nfsvers=4.1,rsize=1048576,wsize=1048576,hard,timeo=600,retrans=2 "
            f"{file_system.file_system_id}.efs.{self.region}.amazonaws.com:/ /mnt/efs",
            "chmod 777 /mnt/efs",
            "",
            "# Install Python dependencies",
            "pip3 install boto3 tqdm tree-sitter PyGithub",
            "",
            "# Create working directory",
            "mkdir -p /opt/code_optimizer",
            "cd /opt/code_optimizer",
            "",
            "# Download code from S3 (to be uploaded separately)",
            f"aws s3 sync s3://{data_bucket.bucket_name}/code/ /opt/code_optimizer/ || echo 'No code in S3 yet'",
            "",
            "# Signal completion",
            "echo 'Instance setup complete' > /mnt/efs/instance_$(ec2-metadata --instance-id | cut -d ' ' -f 2)_ready.txt"
        )
        
        launch_template = ec2.LaunchTemplate(
            self, "TrainingLaunchTemplate",
            instance_type=ec2.InstanceType("g5.xlarge"),  # NVIDIA A10G GPU for ML workloads
            machine_image=ec2.MachineImage.latest_amazon_linux2023(),
            role=training_role,
            security_group=training_sg,
            user_data=user_data,
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/xvda",
                    volume=ec2.BlockDeviceVolume.ebs(
                        volume_size=200,  # GB - enough for datasets
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        delete_on_termination=True
                    )
                )
            ]
        )
        
        # ========================================
        # 7. Auto Scaling Group (Spot Fleet)
        # ========================================
        asg = autoscaling.AutoScalingGroup(
            self, "TrainingSpotFleet",
            vpc=vpc,
            launch_template=launch_template,
            min_capacity=0,  # Can scale to zero when not training
            max_capacity=8,  # Max instances for large-scale training
            desired_capacity=0,  # Start with 0, scale up when needed
            spot_price="1.50",  # Max spot price per hour
        )
        
        # ========================================
        # 8. SSM Parameters for Configuration
        # ========================================
        ssm.StringParameter(
            self, "DataBucketParam",
            parameter_name="/code-optimizer/data-bucket",
            string_value=data_bucket.bucket_name,
            description="S3 bucket for datasets and models"
        )
        
        ssm.StringParameter(
            self, "EFSIdParam",
            parameter_name="/code-optimizer/efs-id",
            string_value=file_system.file_system_id,
            description="EFS file system ID"
        )
        
        # ========================================
        # 9. Outputs
        # ========================================
        CfnOutput(
            self, "DataBucketName",
            value=data_bucket.bucket_name,
            description="S3 bucket for datasets and models"
        )
        
        CfnOutput(
            self, "EFSFileSystemId",
            value=file_system.file_system_id,
            description="EFS file system ID"
        )
        
        CfnOutput(
            self, "TrainingRoleArn",
            value=training_role.role_arn,
            description="IAM role ARN for training jobs"
        )
        
        CfnOutput(
            self, "VPCId",
            value=vpc.vpc_id,
            description="VPC ID"
        )
        
        CfnOutput(
            self, "SecurityGroupId",
            value=training_sg.security_group_id,
            description="Security group ID for training instances"
        )


class SageMakerTrainingStack(Stack):
    """Optional: Dedicated SageMaker training stack for more control."""
    
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        data_bucket: s3.Bucket,
        training_role: iam.Role,
        **kwargs
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        
        # This stack would contain SageMaker-specific resources
        # such as training job configurations, model registries, etc.
        # Implementation depends on whether we use Bedrock or SageMaker
        
        pass

