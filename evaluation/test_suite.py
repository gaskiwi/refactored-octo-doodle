"""
Test Suite

Automated testing for the code optimizer system.
"""

import pytest
import json
from pathlib import Path
from typing import List, Dict
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset_generation.compiler_pipeline import CompilerPipeline
from evaluation.metrics import AssemblyEvaluator, AssemblyMetrics


class TestCompilerPipeline:
    """Test the compilation pipeline."""
    
    def test_simple_c_function(self):
        """Test compiling a simple C function."""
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
        """Test compiling a C++ function."""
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
        # O3 should optimize this to a simple multiplication
        assert result.instruction_count_O3 < result.instruction_count_O0
    
    def test_optimization_levels(self):
        """Test that different optimization levels produce different results."""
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
        # Check that we have different assembly for different opt levels
        assert result.asm_O0 != result.asm_O3
        # O3 should generally have fewer instructions
        assert result.instruction_count_O3 <= result.instruction_count_O2
        assert result.instruction_count_O2 <= result.instruction_count_O0


class TestAssemblyEvaluator:
    """Test the assembly evaluation metrics."""
    
    def test_instruction_counting(self):
        """Test instruction counting."""
        evaluator = AssemblyEvaluator()
        
        assembly = """
    mov eax, edi
    add eax, esi
    ret
"""
        
        count = evaluator.count_instructions(assembly)
        assert count == 3  # mov, add, ret
    
    def test_register_usage(self):
        """Test register usage analysis."""
        evaluator = AssemblyEvaluator()
        
        # Good register usage
        good_asm = """
    mov eax, edi
    add eax, esi
    ret
"""
        
        # Poor register usage with spills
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
        """Test memory access counting."""
        evaluator = AssemblyEvaluator()
        
        assembly = """
    mov eax, DWORD PTR [rdi]
    mov ebx, DWORD PTR [rsi]
    add eax, ebx
    mov DWORD PTR [rdx], eax
    ret
"""
        
        count = evaluator.count_memory_accesses(assembly)
        assert count == 3  # 2 loads, 1 store
    
    def test_branch_counting(self):
        """Test branch instruction counting."""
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
        assert count >= 3  # jge, jmp, ret


class TestDatasetGeneration:
    """Test dataset generation components."""
    
    def test_compilation_result_serialization(self):
        """Test that compilation results can be serialized."""
        pipeline = CompilerPipeline()
        
        source = """
int max(int a, int b) {
    return (a > b) ? a : b;
}
"""
        
        result = pipeline.compile_function("max", source, "c")
        
        # Convert to dict (as would be done when saving)
        result_dict = {
            'function_name': result.function_name,
            'source_code': result.source_code,
            'language': result.language,
            'asm_O0': result.asm_O0,
            'asm_O3': result.asm_O3,
            'instruction_count_O0': result.instruction_count_O0,
            'instruction_count_O3': result.instruction_count_O3,
        }
        
        # Should be JSON serializable
        json_str = json.dumps(result_dict)
        assert len(json_str) > 0


class TestIntegration:
    """Integration tests for the full pipeline."""
    
    def test_end_to_end_single_function(self):
        """Test complete pipeline for a single function."""
        # Compile
        pipeline = CompilerPipeline()
        source = """
int fibonacci(int n) {
    if (n <= 1) return n;
    return fibonacci(n-1) + fibonacci(n-2);
}
"""
        
        result = pipeline.compile_function("fibonacci", source, "c")
        assert result.success
        
        # Evaluate
        evaluator = AssemblyEvaluator()
        metrics = evaluator.evaluate(
            generated_assembly=result.asm_O3,  # Using O3 as "generated" for testing
            baseline_O0=result.asm_O0,
            reference_O3=result.asm_O3
        )
        
        # Should compile and show improvement
        assert metrics.compiles
        assert metrics.instruction_reduction_vs_O0 > 0


def run_tests():
    """Run all tests."""
    print("Running test suite...")
    
    # Run with pytest
    pytest.main([__file__, '-v'])


if __name__ == '__main__':
    run_tests()

