#!/bin/bash
# Setup script for Code Optimizer
# Supports C, C++, Python (Cython), and JavaScript (emscripten) pipelines

set -e

echo "========================================="
echo "Code Optimizer Setup"
echo "========================================="

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.10"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then 
    echo "Error: Python $required_version or higher is required"
    exit 1
fi
echo "✓ Python $python_version found"

# Check for C/C++ compilers
echo "Checking for C/C++ compilers..."
if ! command -v gcc &> /dev/null; then
    echo "Warning: gcc not found. Please install: sudo apt-get install gcc"
fi

if ! command -v clang &> /dev/null; then
    echo "Warning: clang not found. Please install: sudo apt-get install clang"
fi

# Check for Cython (Python compilation)
echo "Checking for Cython..."
if ! command -v cython &> /dev/null; then
    echo "Warning: cython not found. Will be installed via pip. For system-wide: pip install cython"
fi

# Check for Node.js (JavaScript fallback bytecode)
echo "Checking for Node.js..."
if ! command -v node &> /dev/null; then
    echo "Warning: node not found. Required for JavaScript support. Install from https://nodejs.org/"
else
    node_version=$(node --version 2>&1)
    echo "✓ Node.js $node_version found"
fi

# Check for emscripten (JavaScript WASM compilation)
echo "Checking for emscripten..."
if ! command -v emcc &> /dev/null; then
    echo "Warning: emcc (emscripten) not found."
    echo "  JavaScript support will fall back to V8 bytecode."
    echo "  To install: https://emscripten.org/docs/getting_started/downloads.html"
else
    emcc_version=$(emcc --version 2>&1 | head -1)
    echo "✓ emscripten found: $emcc_version"
fi

# Check for wasm2wat (WABT toolkit)
echo "Checking for wasm2wat..."
if ! command -v wasm2wat &> /dev/null; then
    echo "Warning: wasm2wat not found. Install WABT: sudo apt-get install wabt"
fi

# Check AWS CLI
echo "Checking AWS CLI..."
if ! command -v aws &> /dev/null; then
    echo "Error: AWS CLI not found. Please install from https://aws.amazon.com/cli/"
    exit 1
fi
echo "✓ AWS CLI found"

# Check CDK
echo "Checking AWS CDK..."
if ! command -v cdk &> /dev/null; then
    echo "Warning: AWS CDK not found. Install with: npm install -g aws-cdk"
fi

# Create virtual environment
echo "Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
echo "✓ Dependencies installed"

# Create necessary directories
echo "Creating directories..."
mkdir -p collected_code
mkdir -p datasets
mkdir -p models
mkdir -p logs
echo "✓ Directories created"

# Check environment variables
echo "Checking environment variables..."
if [ -z "$GITHUB_TOKEN" ]; then
    echo "Warning: GITHUB_TOKEN not set. Required for data collection."
    echo "Set with: export GITHUB_TOKEN=your_token"
fi

if [ -z "$AWS_REGION" ]; then
    echo "Setting default AWS_REGION=us-west-2"
    export AWS_REGION=us-west-2
fi

# Create .env template if it doesn't exist
if [ ! -f ".env" ]; then
    echo "Creating .env template..."
    cat > .env << EOF
# GitHub Personal Access Token (for data collection)
GITHUB_TOKEN=your_github_token_here

# AWS Configuration
AWS_REGION=us-west-2
AWS_ACCOUNT_ID=your_account_id_here
S3_BUCKET=your-unique-bucket-name

# Model Configuration
MODEL_ID=your_model_id_after_training
EOF
    echo "✓ Created .env template - please fill in your values"
fi

# Run tests
echo "Running tests..."
pytest evaluation/test_suite.py -v --tb=short || echo "Some tests failed - this is expected if compilers are not fully configured"

echo ""
echo "========================================="
echo "Setup Complete!"
echo "========================================="
echo ""
echo "Supported languages: C, C++, Python, JavaScript"
echo ""
echo "Next steps:"
echo "1. Edit .env file with your credentials"
echo "2. Source the environment: source .env"
echo "3. Follow the README.md for usage instructions"
echo ""
echo "Quick start:"
echo "  source venv/bin/activate"
echo "  source .env"
echo "  python -m dataset_generation.code_collector"
echo ""
