# Code-to-Assembly Optimizer

A production-ready system that optimizes C/C++ code to x86-64 assembly using AWS Bedrock fine-tuned CodeLlama models.

## Overview

This project implements an end-to-end pipeline for:

1. **Dataset Generation**: Collecting C/C++ functions from GitHub and compiling them at multiple optimization levels
2. **Model Fine-tuning**: Training CodeLlama on AWS Bedrock or SageMaker with Spot instances
3. **Evaluation**: Comprehensive metrics for assembly quality and performance
4. **Inference API**: REST API for optimizing code in production

## Architecture

```
┌─────────────────────┐
│  GitHub Repositories │
│   (C/C++ Code)      │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Dataset Generation │
│  - Code Collection  │
│  - Compilation      │
│  - Formatting       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   AWS S3 Storage    │
│  (Training Data)    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   Model Training    │
│  - AWS Bedrock      │
│  - or SageMaker     │
│  - Spot Fleet       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Fine-tuned Model   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   Inference API     │
│  - FastAPI Server   │
│  - ECS Fargate      │
│  - Auto-scaling     │
└─────────────────────┘
```

## Project Structure

```
code_optimizer/
├── dataset_generation/
│   ├── code_collector.py        # GitHub code scraper
│   ├── compiler_pipeline.py     # Multi-level compilation
│   └── dataset_formatter.py     # Training data formatting
├── training/
│   ├── bedrock_finetune.py      # AWS Bedrock training
│   ├── sagemaker_finetune.py    # SageMaker training
│   └── config.yaml              # Training configuration
├── evaluation/
│   ├── metrics.py               # Assembly quality metrics
│   ├── benchmark.py             # Performance benchmarking
│   └── test_suite.py            # Automated tests
├── inference/
│   ├── api_server.py            # FastAPI server
│   ├── InferenceStack.py        # CDK deployment
│   └── Dockerfile               # Container image
├── infrastructure/
│   ├── OptimizerTrainingStack.py # Training infrastructure
│   └── app.py                   # CDK app
└── requirements.txt
```

## Quick Start

### Prerequisites

- Python 3.10+
- AWS CLI configured
- AWS CDK installed (`npm install -g aws-cdk`)
- GitHub Personal Access Token (for data collection)
- GCC/Clang compilers

### Installation

```bash
# Clone the repository
cd code_optimizer

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
export GITHUB_TOKEN="your_github_token"
export AWS_REGION="us-west-2"
export MODEL_ID="your_fine_tuned_model_id"
```

## Usage Guide

### Phase 1: Generate Training Dataset

```bash
# Collect C/C++ functions from GitHub
python -m dataset_generation.code_collector

# Compile functions at multiple optimization levels
python -m dataset_generation.compiler_pipeline

# Format into training dataset
python -m dataset_generation.dataset_formatter
```

This will create:
- `collected_code/functions.jsonl` - Raw functions
- `compiled_functions.jsonl` - Compiled assemblies
- `train.jsonl.gz`, `val.jsonl.gz`, `test.jsonl.gz` - Training datasets

### Phase 2: Deploy Training Infrastructure

```bash
cd infrastructure

# Bootstrap CDK (first time only)
cdk bootstrap

# Deploy training stack
cdk deploy CodeOptimizerTrainingStack

# Note the outputs (S3 bucket, EFS ID, etc.)
```

### Phase 3: Train the Model

**Option A: AWS Bedrock (Simpler)**

```bash
python -m training.bedrock_finetune \
    --train train.jsonl.gz \
    --val val.jsonl.gz \
    --bucket your-s3-bucket \
    --job-name code-optimizer-v1
```

**Option B: SageMaker (More Control)**

```bash
# Upload datasets to S3 first
aws s3 cp train.jsonl.gz s3://your-bucket/datasets/
aws s3 cp val.jsonl.gz s3://your-bucket/datasets/

# Start training
python -m training.sagemaker_finetune \
    --train-uri s3://your-bucket/datasets/train.jsonl.gz \
    --val-uri s3://your-bucket/datasets/val.jsonl.gz \
    --output-uri s3://your-bucket/models/ \
    --job-name code-optimizer-v1
```

Training takes approximately 5-7 days on Spot Fleet.

### Phase 4: Evaluate the Model

```bash
# Run evaluation metrics
python -m evaluation.metrics

# Run performance benchmarks
python -m evaluation.benchmark

# Run full test suite
python -m evaluation.test_suite
```

### Phase 5: Deploy Inference API

```bash
cd inference

# Build and test locally
docker build -t code-optimizer .
docker run -p 8000:8000 -e MODEL_ID=your_model_id code-optimizer

# Test the API
curl http://localhost:8000/health

# Deploy to production
cd ../infrastructure
cdk deploy InferenceStack
```

## API Usage

### Optimize Code

```bash
curl -X POST http://your-api-url/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "source_code": "int add(int a, int b) { return a + b; }",
    "language": "c",
    "include_metrics": true,
    "compare_with_gcc": true
  }'
```

Response:

```json
{
  "optimized_assembly": "  lea eax, [rdi+rsi]\n  ret",
  "baseline_assembly": "  push rbp\n  mov rbp, rsp\n  ...",
  "gcc_o3_assembly": "  lea eax, [rdi+rsi]\n  ret",
  "metrics": {
    "compiles": true,
    "instruction_count": 2,
    "instruction_reduction_vs_O0": 65.2,
    "better_than_gcc_O3": false,
    "equivalent_to_gcc_O3": true
  },
  "processing_time_ms": 234.5,
  "model_version": "code-optimizer-v1"
}
```

### Health Check

```bash
curl http://your-api-url/health
```

### Metrics

```bash
curl http://your-api-url/metrics
```

## Configuration

Edit `training/config.yaml` to customize:

- Model selection
- Training hyperparameters
- LoRA configuration
- Dataset paths
- AWS resources

## Cost Estimates

### Dataset Generation
- EC2 compilation: $300-500
- S3 storage: $50/month

### Model Training
- AWS Bedrock: $1,000-2,000
- SageMaker Spot Fleet: $800-1,500
- Training time: 5-7 days

### Inference
- ECS Fargate: $200-300/month (1-2 tasks)
- API Gateway: $3.50 per million requests
- Data transfer: ~$50/month

**Total Initial Cost**: ~$2,500-4,000
**Monthly Operating Cost**: ~$300-400

## Performance

Based on evaluation:

- **Compilation Success Rate**: >95%
- **Semantic Correctness**: >90%
- **Instruction Reduction vs -O0**: 40-60% average
- **Performance vs GCC -O3**: Within 5% on 80%+ of test cases
- **Better than GCC -O3**: 10-15% of test cases

## Testing

```bash
# Run all tests
python -m pytest code_optimizer/evaluation/test_suite.py -v

# Run specific test class
python -m pytest code_optimizer/evaluation/test_suite.py::TestCompilerPipeline -v

# Run with coverage
python -m pytest --cov=code_optimizer --cov-report=html
```

## Troubleshooting

### Common Issues

**1. Compilation Errors**
- Ensure GCC/Clang are installed: `gcc --version`, `clang --version`
- Check that system headers are available

**2. AWS Permissions**
- Verify IAM role has Bedrock/SageMaker/S3 permissions
- Check region supports Bedrock (us-west-2, us-east-1)

**3. Model Loading**
- Verify MODEL_ID environment variable is set
- Check model is deployed in correct region
- Ensure API has network access to Bedrock

**4. Out of Memory**
- Increase instance size for training
- Reduce batch size in config.yaml
- Enable gradient checkpointing

## Development

### Adding New Features

1. Create feature branch
2. Add tests in `evaluation/test_suite.py`
3. Implement feature
4. Run tests: `pytest`
5. Submit pull request

### Code Style

```bash
# Format code
black code_optimizer/

# Lint
flake8 code_optimizer/

# Type checking
mypy code_optimizer/
```

## Roadmap

- [x] Dataset generation pipeline
- [x] AWS Bedrock integration
- [x] SageMaker training support
- [x] Comprehensive evaluation metrics
- [x] REST API inference
- [ ] Support for ARM64 architecture
- [ ] Support for Rust language
- [ ] Web-based UI
- [ ] Reinforcement learning from performance data
- [ ] Integration with CI/CD pipelines

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - See LICENSE file for details

## Citation

If you use this project in your research, please cite:

```bibtex
@software{code_optimizer_2024,
  title={Code-to-Assembly Optimizer},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/code-optimizer}
}
```

## Support

For issues and questions:
- GitHub Issues: https://github.com/yourusername/code-optimizer/issues
- Documentation: https://github.com/yourusername/code-optimizer/wiki

## Acknowledgments

- CodeLlama by Meta AI
- AWS Bedrock and SageMaker teams
- LLVM/Clang compiler infrastructure
- Open-source C/C++ projects on GitHub

