"""
Test Suite

Automated testing for the code optimizer system.
Covers C, C++, Python, and JavaScript pipelines.
"""

import pytest
import json
from pathlib import Path
from typing import List, Dict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset_generation.compiler_pipeline import (
    CompilerPipeline,
    CompilationResult,
    ClangCompiler,
    CythonCompiler,
    EmscriptenCompiler,
)
from evaluation.metrics import (
    AssemblyEvaluator,
    AssemblyMetrics,
    BytecodeEvaluator,
    WasmEvaluator,
    CodeEvaluator,
)


# -----------------------------------------------------------------------
# C / C++ tests  (existing -- kept for regression)
# -----------------------------------------------------------------------

class TestCompilerPipeline:
    """Test the compilation pipeline for C/C++."""

    def test_simple_c_function(self):
        pipeline = CompilerPipeline()

        source = """
int add(int a, int b) {
    return a + b;
}
"""
        result = pipeline.compile_function("add", source, "c")

        assert result.success, f"Compilation failed: {result.error_message}"
        assert result.asm_O0 is not None
        assert result.asm_O3 is not None
        assert result.instruction_count_O3 <= result.instruction_count_O0

    def test_cpp_function(self):
        pipeline = CompilerPipeline()

        source = """
int multiply(int a, int b) {
    int result = 0;
    for (int i = 0; i < b; i++) {
        result += a;
    }
    return result;
}
"""
        result = pipeline.compile_function("multiply", source, "cpp")

        assert result.success, f"Compilation failed: {result.error_message}"
        assert result.instruction_count_O3 < result.instruction_count_O0

    def test_optimization_levels(self):
        pipeline = CompilerPipeline()

        source = """
int sum_array(int* arr, int n) {
    int sum = 0;
    for (int i = 0; i < n; i++) {
        sum += arr[i];
    }
    return sum;
}
"""
        result = pipeline.compile_function("sum_array", source, "c")

        assert result.success
        assert result.asm_O0 != result.asm_O3
        assert result.instruction_count_O3 <= result.instruction_count_O2
        assert result.instruction_count_O2 <= result.instruction_count_O0


class TestAssemblyEvaluator:
    """Test the assembly evaluation metrics."""

    def test_instruction_counting(self):
        evaluator = AssemblyEvaluator()

        assembly = """
    mov eax, edi
    add eax, esi
    ret
"""
        count = evaluator.count_instructions(assembly)
        assert count == 3

    def test_register_usage(self):
        evaluator = AssemblyEvaluator()

        good_asm = """
    mov eax, edi
    add eax, esi
    ret
"""
        poor_asm = """
    mov QWORD PTR [rsp-8], rdi
    mov QWORD PTR [rsp-16], rsi
    mov rax, QWORD PTR [rsp-8]
    add rax, QWORD PTR [rsp-16]
    ret
"""
        good_score = evaluator.analyze_register_usage(good_asm)
        poor_score = evaluator.analyze_register_usage(poor_asm)

        assert good_score > poor_score

    def test_memory_access_counting(self):
        evaluator = AssemblyEvaluator()

        assembly = """
    mov eax, DWORD PTR [rdi]
    mov ebx, DWORD PTR [rsi]
    add eax, ebx
    mov DWORD PTR [rdx], eax
    ret
"""
        count = evaluator.count_memory_accesses(assembly)
        assert count == 3

    def test_branch_counting(self):
        evaluator = AssemblyEvaluator()

        assembly = """
    cmp edi, esi
    jge .L2
    mov eax, edi
    jmp .L3
.L2:
    mov eax, esi
.L3:
    ret
"""
        count = evaluator.count_branches(assembly)
        assert count >= 3


# -----------------------------------------------------------------------
# Python pipeline tests
# -----------------------------------------------------------------------

class TestPythonPipeline:
    """Test the Python compilation / bytecode pipeline."""

    def test_python_function_compiles(self):
        """Python functions should produce output at every opt level."""
        pipeline = CompilerPipeline()

        source = """
def fibonacci(n):
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b
"""
        result = pipeline.compile_function("fibonacci", source, "python")

        assert result.success, f"Python compilation failed: {result.error_message}"
        assert 'O0' in result.outputs
        assert 'O3' in result.outputs
        assert result.instruction_counts.get('O0', 0) > 0

    def test_python_decorated_function(self):
        """Decorated functions should still produce output."""
        pipeline = CompilerPipeline()

        source = """
def my_decorator(func):
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

@my_decorator
def compute(x, y):
    total = 0
    for i in range(x):
        total += i * y
    return total
"""
        result = pipeline.compile_function("compute", source, "python")
        assert result.success, f"Decorated function failed: {result.error_message}"

    def test_python_async_function(self):
        """Async functions should still produce output."""
        pipeline = CompilerPipeline()

        source = """
import asyncio

async def fetch_data(url):
    await asyncio.sleep(0)
    result = []
    for i in range(100):
        result.append(i * 2)
    return result
"""
        result = pipeline.compile_function("fetch_data", source, "python")
        assert result.success, f"Async function failed: {result.error_message}"


# -----------------------------------------------------------------------
# JavaScript pipeline tests
# -----------------------------------------------------------------------

class TestJavaScriptPipeline:
    """Test the JavaScript compilation / bytecode pipeline."""

    def test_js_function_compiles(self):
        """JS functions should produce output at every opt level."""
        pipeline = CompilerPipeline()

        source = """
function fibonacci(n) {
    if (n <= 1) return n;
    let a = 0, b = 1;
    for (let i = 2; i <= n; i++) {
        [a, b] = [b, a + b];
    }
    return b;
}
"""
        result = pipeline.compile_function("fibonacci", source, "javascript")

        assert result.success, f"JS compilation failed: {result.error_message}"
        assert 'O0' in result.outputs
        assert 'O3' in result.outputs

    def test_js_arrow_function(self):
        """Arrow functions should produce output."""
        pipeline = CompilerPipeline()

        source = """
const sumArray = (arr) => {
    let total = 0;
    for (let i = 0; i < arr.length; i++) {
        total += arr[i];
    }
    return total;
};
"""
        result = pipeline.compile_function("sumArray", source, "javascript")
        assert result.success, f"Arrow function failed: {result.error_message}"

    def test_js_async_function(self):
        """Async function declarations should produce output."""
        pipeline = CompilerPipeline()

        source = """
async function processItems(items) {
    const results = [];
    for (const item of items) {
        results.push(item * 2);
    }
    return results;
}
"""
        result = pipeline.compile_function("processItems", source, "javascript")
        assert result.success, f"Async JS function failed: {result.error_message}"


# -----------------------------------------------------------------------
# Bytecode / WASM evaluator tests
# -----------------------------------------------------------------------

class TestBytecodeEvaluator:
    """Test the Python bytecode evaluator."""

    def test_count_bytecode_instructions(self):
        evaluator = BytecodeEvaluator()

        bytecode = """; CPython bytecode
  1           0 LOAD_CONST               0 (1)
              2 LOAD_CONST               1 (2)
              4 BINARY_ADD
              6 RETURN_VALUE
"""
        count = evaluator.count_instructions(bytecode)
        assert count == 4

    def test_evaluate_returns_dict(self):
        evaluator = BytecodeEvaluator()
        fake_gen = "  1           0 LOAD_CONST 0\n              2 RETURN_VALUE\n"
        fake_base = fake_gen + "              4 POP_TOP\n              6 NOP\n"
        result = evaluator.evaluate(fake_gen, fake_base, fake_gen)
        assert 'instruction_count' in result
        assert 'instruction_reduction_vs_baseline' in result


class TestWasmEvaluator:
    """Test the WASM/V8 bytecode evaluator."""

    def test_count_wat_instructions(self):
        evaluator = WasmEvaluator()

        wat = """(module
  (func $add (param i32 i32) (result i32)
    local.get 0
    local.get 1
    i32.add
    return
  )
)"""
        count = evaluator.count_instructions(wat)
        assert count >= 3

    def test_evaluate_returns_dict(self):
        evaluator = WasmEvaluator()
        fake = "local.get 0\nlocal.get 1\ni32.add\nreturn\n"
        result = evaluator.evaluate(fake, fake, fake)
        assert 'instruction_count' in result


# -----------------------------------------------------------------------
# Unified evaluator
# -----------------------------------------------------------------------

class TestCodeEvaluator:
    """Test the unified CodeEvaluator dispatch."""

    def test_dispatch_python(self):
        evaluator = CodeEvaluator()
        bytecode = "  1           0 LOAD_CONST 0\n              2 RETURN_VALUE\n"
        result = evaluator.evaluate(
            generated_output=bytecode,
            baseline=bytecode,
            reference=bytecode,
            language='python',
        )
        assert 'instruction_count' in result

    def test_dispatch_javascript(self):
        evaluator = CodeEvaluator()
        wat = "local.get 0\ni32.add\nreturn\n"
        result = evaluator.evaluate(
            generated_output=wat,
            baseline=wat,
            reference=wat,
            language='javascript',
        )
        assert 'instruction_count' in result


# -----------------------------------------------------------------------
# Generalized CompilationResult tests
# -----------------------------------------------------------------------

class TestCompilationResult:
    """Test the generalized CompilationResult dataclass."""

    def test_backward_compat_properties(self):
        result = CompilationResult(
            function_name="test",
            source_code="void f() {}",
            language="c",
            success=True,
            outputs={'O0': 'asm0', 'O2': 'asm2', 'O3': 'asm3', 'Os': 'asms'},
            instruction_counts={'O0': 10, 'O2': 6, 'O3': 4, 'Os': 5},
        )

        assert result.asm_O0 == 'asm0'
        assert result.asm_O3 == 'asm3'
        assert result.instruction_count_O0 == 10
        assert result.instruction_count_O3 == 4

    def test_serialization(self):
        pipeline = CompilerPipeline()

        source = """
int max(int a, int b) {
    return (a > b) ? a : b;
}
"""
        result = pipeline.compile_function("max", source, "c")
        result_dict = CompilerPipeline._result_to_dict(result)

        json_str = json.dumps(result_dict)
        assert len(json_str) > 0
        assert 'asm_O0' in result_dict
        assert 'instruction_count_O3' in result_dict


# -----------------------------------------------------------------------
# Integration
# -----------------------------------------------------------------------

class TestIntegration:
    """Integration tests for the full pipeline."""

    def test_end_to_end_c_function(self):
        pipeline = CompilerPipeline()
        source = """
int fibonacci(int n) {
    if (n <= 1) return n;
    return fibonacci(n-1) + fibonacci(n-2);
}
"""
        result = pipeline.compile_function("fibonacci", source, "c")
        assert result.success

        evaluator = AssemblyEvaluator()
        metrics = evaluator.evaluate(
            generated_assembly=result.asm_O3,
            baseline_O0=result.asm_O0,
            reference_O3=result.asm_O3,
        )

        assert metrics.compiles
        assert metrics.instruction_reduction_vs_O0 > 0

    def test_end_to_end_python_function(self):
        pipeline = CompilerPipeline()
        source = """
def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result
"""
        result = pipeline.compile_function("factorial", source, "python")
        assert result.success

        evaluator = CodeEvaluator()
        metrics = evaluator.evaluate(
            generated_output=result.outputs.get('O3', ''),
            baseline=result.outputs.get('O0', ''),
            reference=result.outputs.get('O3', ''),
            language='python',
        )
        assert 'instruction_count' in metrics

    def test_end_to_end_javascript_function(self):
        pipeline = CompilerPipeline()
        source = """
function factorial(n) {
    let result = 1;
    for (let i = 2; i <= n; i++) {
        result *= i;
    }
    return result;
}
"""
        result = pipeline.compile_function("factorial", source, "javascript")
        assert result.success

        evaluator = CodeEvaluator()
        metrics = evaluator.evaluate(
            generated_output=result.outputs.get('O3', ''),
            baseline=result.outputs.get('O0', ''),
            reference=result.outputs.get('O3', ''),
            language='javascript',
        )
        assert 'instruction_count' in metrics

    def test_unsupported_language_fails_gracefully(self):
        pipeline = CompilerPipeline()
        result = pipeline.compile_function("test", "void f() {}", "rust")
        assert not result.success
        assert "No compiler strategy" in result.error_message


def run_tests():
    """Run all tests."""
    print("Running test suite...")
    pytest.main([__file__, '-v'])


if __name__ == '__main__':
    run_tests()
