"""
FastAPI Server for Code Optimizer Inference

REST API for optimizing C/C++ code to x86-64 assembly.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, List
import boto3
import json
import time
from datetime import datetime
import os
import sys
from pathlib import Path

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset_generation.compiler_pipeline import CompilerPipeline
from evaluation.metrics import AssemblyEvaluator, AssemblyMetrics


# Pydantic models for API
class OptimizeRequest(BaseModel):
    """Request to optimize code."""
    source_code: str = Field(..., description="C/C++ source code to optimize")
    language: str = Field("c", description="Source language: 'c' or 'cpp'")
    target_arch: str = Field("x86-64", description="Target architecture")
    include_metrics: bool = Field(True, description="Include evaluation metrics")
    compare_with_gcc: bool = Field(True, description="Compare with GCC -O3")


class OptimizeResponse(BaseModel):
    """Response from optimization."""
    optimized_assembly: str
    baseline_assembly: Optional[str] = None
    gcc_o3_assembly: Optional[str] = None
    metrics: Optional[Dict] = None
    processing_time_ms: float
    model_version: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    timestamp: str
    version: str


class MetricsResponse(BaseModel):
    """API metrics response."""
    total_requests: int
    successful_requests: int
    failed_requests: int
    average_processing_time_ms: float
    uptime_seconds: float


# Initialize FastAPI app
app = FastAPI(
    title="Code Optimizer API",
    description="Optimize C/C++ code to x86-64 assembly using fine-tuned LLM",
    version="0.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
class APIState:
    """Global API state."""
    def __init__(self):
        self.model_loaded = False
        self.model_client = None
        self.model_id = None
        self.compiler = CompilerPipeline()
        self.evaluator = AssemblyEvaluator()
        self.start_time = time.time()
        
        # Metrics
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.processing_times = []
        
    def load_model(self):
        """Load the fine-tuned model."""
        try:
            # Initialize Bedrock client
            region = os.environ.get('AWS_REGION', 'us-west-2')
            self.model_client = boto3.client('bedrock-runtime', region_name=region)
            
            # Get model ID from environment or use default
            self.model_id = os.environ.get('MODEL_ID', 'cohere.command-text-v14')
            
            self.model_loaded = True
            print(f"Model loaded: {self.model_id}")
        except Exception as e:
            print(f"Failed to load model: {e}")
            self.model_loaded = False
    
    def generate_assembly(self, prompt: str) -> str:
        """
        Generate optimized assembly from prompt.
        
        Args:
            prompt: Input prompt with source code
            
        Returns:
            Generated assembly code
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Prepare request for Bedrock
            body = json.dumps({
                "prompt": prompt,
                "max_tokens": 4096,
                "temperature": 0.1,  # Low temperature for deterministic output
                "p": 0.9,
                "k": 0,
                "stop_sequences": []
            })
            
            # Call Bedrock
            response = self.model_client.invoke_model(
                modelId=self.model_id,
                body=body
            )
            
            # Parse response
            response_body = json.loads(response['body'].read())
            
            # Extract generated text
            if 'generations' in response_body:
                generated_text = response_body['generations'][0]['text']
            elif 'completion' in response_body:
                generated_text = response_body['completion']
            else:
                generated_text = str(response_body)
            
            return generated_text.strip()
            
        except Exception as e:
            raise RuntimeError(f"Model inference failed: {e}")

state = APIState()


@app.on_event("startup")
async def startup_event():
    """Initialize the API on startup."""
    print("Starting Code Optimizer API...")
    state.load_model()
    print("API ready!")


@app.get("/", response_model=Dict)
async def root():
    """Root endpoint."""
    return {
        "service": "Code Optimizer API",
        "version": "0.1.0",
        "status": "running",
        "endpoints": {
            "optimize": "/optimize",
            "health": "/health",
            "metrics": "/metrics"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if state.model_loaded else "degraded",
        model_loaded=state.model_loaded,
        timestamp=datetime.now().isoformat(),
        version="0.1.0"
    )


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get API metrics."""
    uptime = time.time() - state.start_time
    avg_time = (sum(state.processing_times) / len(state.processing_times)
                if state.processing_times else 0)
    
    return MetricsResponse(
        total_requests=state.total_requests,
        successful_requests=state.successful_requests,
        failed_requests=state.failed_requests,
        average_processing_time_ms=avg_time,
        uptime_seconds=uptime
    )


@app.post("/optimize", response_model=OptimizeResponse)
async def optimize_code(request: OptimizeRequest, background_tasks: BackgroundTasks):
    """
    Optimize C/C++ code to x86-64 assembly.
    
    This endpoint:
    1. Compiles source code at -O0 (baseline)
    2. Generates optimized assembly using the model
    3. Optionally compares with GCC -O3
    4. Returns assembly and metrics
    """
    start_time = time.time()
    state.total_requests += 1
    
    try:
        # Compile baseline (unoptimized)
        print(f"Compiling baseline for {len(request.source_code)} chars of code...")
        baseline_result = state.compiler.compile_function(
            function_name="user_function",
            source_code=request.source_code,
            language=request.language
        )
        
        if not baseline_result.success:
            state.failed_requests += 1
            raise HTTPException(
                status_code=400,
                detail=f"Source code compilation failed: {baseline_result.error_message}"
            )
        
        # Create prompt for model
        prompt = f"""Optimize this {request.language.upper()} function to x86-64 assembly:

{request.source_code}

Current unoptimized assembly:
{baseline_result.asm_O0}

Generate highly optimized assembly code:"""
        
        # Generate optimized assembly with model
        print("Generating optimized assembly...")
        optimized_asm = state.generate_assembly(prompt)
        
        # Prepare response
        response_data = {
            "optimized_assembly": optimized_asm,
            "processing_time_ms": (time.time() - start_time) * 1000,
            "model_version": state.model_id or "unknown"
        }
        
        # Include baseline if requested
        if request.include_metrics or request.compare_with_gcc:
            response_data["baseline_assembly"] = baseline_result.asm_O0
        
        # Compare with GCC -O3 if requested
        if request.compare_with_gcc:
            response_data["gcc_o3_assembly"] = baseline_result.asm_O3
        
        # Evaluate if requested
        if request.include_metrics:
            print("Evaluating generated assembly...")
            metrics = state.evaluator.evaluate(
                generated_assembly=optimized_asm,
                baseline_O0=baseline_result.asm_O0,
                reference_O3=baseline_result.asm_O3
            )
            
            response_data["metrics"] = {
                "compiles": metrics.compiles,
                "runs_successfully": metrics.runs_successfully,
                "semantically_equivalent": metrics.semantically_equivalent,
                "instruction_count": metrics.instruction_count,
                "instruction_reduction_vs_O0": metrics.instruction_reduction_vs_O0,
                "instruction_vs_gcc_O3": metrics.instruction_vs_gcc_O3,
                "better_than_gcc_O3": metrics.better_than_gcc_O3,
                "equivalent_to_gcc_O3": metrics.equivalent_to_gcc_O3,
                "register_usage_score": metrics.register_usage_score,
                "compilation_error": metrics.compilation_error,
                "runtime_error": metrics.runtime_error
            }
        
        # Update metrics
        state.successful_requests += 1
        state.processing_times.append(response_data["processing_time_ms"])
        if len(state.processing_times) > 1000:
            state.processing_times = state.processing_times[-1000:]  # Keep last 1000
        
        return OptimizeResponse(**response_data)
        
    except HTTPException:
        raise
    except Exception as e:
        state.failed_requests += 1
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


# For local development
if __name__ == "__main__":
    import uvicorn
    
    port = int(os.environ.get("PORT", 8000))
    print(f"Starting server on port {port}...")
    
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=port,
        reload=True  # Enable auto-reload for development
    )

