"""
FastAPI Server for Code Optimizer Inference

REST API for optimizing source code to compiled output.
Supports C, C++, Python, and JavaScript.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, List, Literal
import boto3
import json
import time
from datetime import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset_generation.compiler_pipeline import CompilerPipeline
from evaluation.metrics import CodeEvaluator

SUPPORTED_LANGUAGES = ('c', 'cpp', 'python', 'javascript')

TARGET_ARCH_FOR_LANGUAGE = {
    'c': 'x86-64',
    'cpp': 'x86-64',
    'python': 'cython-asm',
    'javascript': 'wasm',
}


class OptimizeRequest(BaseModel):
    """Request to optimize code."""
    source_code: str = Field(..., description="Source code to optimize")
    language: Literal['c', 'cpp', 'python', 'javascript'] = Field(
        "c", description="Source language"
    )
    target_arch: str = Field(
        "auto",
        description="Target architecture. 'auto' selects based on language.",
    )
    include_metrics: bool = Field(True, description="Include evaluation metrics")
    compare_with_reference: bool = Field(
        True, description="Compare with reference-optimized output"
    )


class OptimizeResponse(BaseModel):
    """Response from optimization."""
    optimized_output: str
    baseline_output: Optional[str] = None
    reference_output: Optional[str] = None
    language: str
    target_description: str
    metrics: Optional[Dict] = None
    processing_time_ms: float
    model_version: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    timestamp: str
    version: str
    supported_languages: List[str]


class MetricsResponse(BaseModel):
    """API metrics response."""
    total_requests: int
    successful_requests: int
    failed_requests: int
    average_processing_time_ms: float
    uptime_seconds: float


app = FastAPI(
    title="Code Optimizer API",
    description="Optimize source code using fine-tuned LLM. "
                "Supports C, C++, Python, and JavaScript.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class APIState:
    """Global API state."""

    def __init__(self):
        self.model_loaded = False
        self.model_client = None
        self.model_id = None
        self.compiler = CompilerPipeline()
        self.evaluator = CodeEvaluator()
        self.start_time = time.time()

        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.processing_times: List[float] = []

    def load_model(self):
        try:
            region = os.environ.get('AWS_REGION', 'us-west-2')
            self.model_client = boto3.client('bedrock-runtime', region_name=region)
            self.model_id = os.environ.get('MODEL_ID', 'cohere.command-text-v14')
            self.model_loaded = True
            print(f"Model loaded: {self.model_id}")
        except Exception as e:
            print(f"Failed to load model: {e}")
            self.model_loaded = False

    def generate_output(self, prompt: str) -> str:
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")

        try:
            body = json.dumps({
                "prompt": prompt,
                "max_tokens": 4096,
                "temperature": 0.1,
                "p": 0.9,
                "k": 0,
                "stop_sequences": [],
            })

            response = self.model_client.invoke_model(
                modelId=self.model_id,
                body=body,
            )

            response_body = json.loads(response['body'].read())

            if 'generations' in response_body:
                return response_body['generations'][0]['text'].strip()
            if 'completion' in response_body:
                return response_body['completion'].strip()
            return str(response_body)

        except Exception as e:
            raise RuntimeError(f"Model inference failed: {e}")


state = APIState()


@app.on_event("startup")
async def startup_event():
    print("Starting Code Optimizer API...")
    state.load_model()
    print("API ready!")


@app.get("/", response_model=Dict)
async def root():
    return {
        "service": "Code Optimizer API",
        "version": "0.2.0",
        "status": "running",
        "supported_languages": list(SUPPORTED_LANGUAGES),
        "endpoints": {
            "optimize": "/optimize",
            "health": "/health",
            "metrics": "/metrics",
        },
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy" if state.model_loaded else "degraded",
        model_loaded=state.model_loaded,
        timestamp=datetime.now().isoformat(),
        version="0.2.0",
        supported_languages=list(SUPPORTED_LANGUAGES),
    )


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    uptime = time.time() - state.start_time
    avg_time = (
        sum(state.processing_times) / len(state.processing_times)
        if state.processing_times else 0
    )
    return MetricsResponse(
        total_requests=state.total_requests,
        successful_requests=state.successful_requests,
        failed_requests=state.failed_requests,
        average_processing_time_ms=avg_time,
        uptime_seconds=uptime,
    )


LANGUAGE_DISPLAY = {
    'c': 'C',
    'cpp': 'C++',
    'python': 'Python',
    'javascript': 'JavaScript',
}

TARGET_DISPLAY = {
    'c': 'x86-64 assembly',
    'cpp': 'x86-64 assembly',
    'python': 'Cython assembly / CPython bytecode',
    'javascript': 'WASM text / V8 bytecode',
}


@app.post("/optimize", response_model=OptimizeResponse)
async def optimize_code(request: OptimizeRequest, background_tasks: BackgroundTasks):
    """
    Optimize source code.

    1. Compiles source at baseline optimization level
    2. Generates optimized output using the model
    3. Optionally compares with reference-optimized output
    4. Returns output and metrics
    """
    start_time = time.time()
    state.total_requests += 1

    lang = request.language
    lang_display = LANGUAGE_DISPLAY.get(lang, lang)
    target_desc = TARGET_DISPLAY.get(lang, 'optimized output')

    try:
        print(f"Compiling baseline for {len(request.source_code)} chars of {lang} code...")
        baseline_result = state.compiler.compile_function(
            function_name="user_function",
            source_code=request.source_code,
            language=lang,
        )

        if not baseline_result.success:
            state.failed_requests += 1
            raise HTTPException(
                status_code=400,
                detail=f"Source code compilation failed: {baseline_result.error_message}",
            )

        baseline_output = baseline_result.outputs.get('O0', '')

        prompt = (
            f"Optimize this {lang_display} function to {target_desc}:\n\n"
            f"{request.source_code}\n\n"
            f"Current unoptimized output:\n{baseline_output}\n\n"
            f"Generate highly optimized output:"
        )

        print("Generating optimized output...")
        optimized = state.generate_output(prompt)

        response_data: Dict = {
            "optimized_output": optimized,
            "language": lang,
            "target_description": target_desc,
            "processing_time_ms": (time.time() - start_time) * 1000,
            "model_version": state.model_id or "unknown",
        }

        if request.include_metrics or request.compare_with_reference:
            response_data["baseline_output"] = baseline_output

        if request.compare_with_reference:
            reference_level = 'O3' if 'O3' in baseline_result.outputs else None
            if reference_level:
                response_data["reference_output"] = baseline_result.outputs[reference_level]

        if request.include_metrics:
            print("Evaluating generated output...")
            reference = baseline_result.outputs.get('O3', baseline_output)
            metrics = state.evaluator.evaluate(
                generated_output=optimized,
                baseline=baseline_output,
                reference=reference,
                language=lang,
            )
            response_data["metrics"] = metrics

        state.successful_requests += 1
        state.processing_times.append(response_data["processing_time_ms"])
        if len(state.processing_times) > 1000:
            state.processing_times = state.processing_times[-1000:]

        return OptimizeResponse(**response_data)

    except HTTPException:
        raise
    except Exception as e:
        state.failed_requests += 1
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    print(f"Starting server on port {port}...")

    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=port,
        reload=True,
    )
