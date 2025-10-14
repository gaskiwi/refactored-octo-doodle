#!/usr/bin/env python3
"""
CDK App for Code Optimizer Infrastructure

Deploy with: cdk deploy
"""

from aws_cdk import App, Environment
from OptimizerTrainingStack import OptimizerTrainingStack
import os

app = App()

# Get AWS account and region from environment or use defaults
env = Environment(
    account=os.environ.get('CDK_DEFAULT_ACCOUNT'),
    region=os.environ.get('CDK_DEFAULT_REGION', 'us-west-2')
)

# Deploy the training infrastructure stack
OptimizerTrainingStack(
    app,
    "CodeOptimizerTrainingStack",
    env=env,
    description="Infrastructure for training code-to-assembly optimizer model"
)

app.synth()

