"""
Performance Benchmarking

Measure actual runtime performance of generated assembly code.
"""

import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import statistics
import json


@dataclass
class BenchmarkResult:
    """Result of benchmarking a piece of assembly."""
    function_name: str
    avg_execution_time_ns: float
    std_execution_time_ns: float
    min_execution_time_ns: float
    max_execution_time_ns: float
    iterations: int
    
    # Performance counters (if available)
    cpu_cycles: Optional[int] = None
    instructions_retired: Optional[int] = None
    cache_misses: Optional[int] = None
    branch_mispredictions: Optional[int] = None


class PerformanceBenchmark:
    """Benchmark assembly code performance."""
    
    BENCHMARK_WRAPPER_TEMPLATE = """
// Benchmark wrapper for measuring execution time
#include <stdio.h>
#include <stdint.h>
#include <time.h>

{extern_declaration}

int main(int argc, char** argv) {{
    int iterations = 1000000;
    if (argc > 1) {{
        iterations = atoi(argv[1]);
    }}
    
    struct timespec start, end;
    uint64_t total_ns = 0;
    
    // Warmup
    for (int i = 0; i < 1000; i++) {{
        {function_call}
    }}
    
    // Actual benchmark
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int i = 0; i < iterations; i++) {{
        {function_call}
    }}
    clock_gettime(CLOCK_MONOTONIC, &end);
    
    total_ns = (end.tv_sec - start.tv_sec) * 1000000000ULL + 
               (end.tv_nsec - start.tv_nsec);
    
    printf("%lu\\n", total_ns / iterations);
    
    return 0;
}}
"""
    
    def __init__(self, compiler: str = "gcc", optimization: str = "-O0"):
        """
        Initialize benchmarker.
        
        Args:
            compiler: Compiler to use
            optimization: Optimization level for wrapper code
        """
        self.compiler = compiler
        self.optimization = optimization
    
    def create_benchmark_binary(
        self,
        assembly: str,
        function_name: str,
        function_signature: str = "void test_func()",
        test_args: str = "test_func()"
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Create a benchmark binary from assembly.
        
        Args:
            assembly: Assembly code to benchmark
            function_name: Name of the function
            function_signature: C signature of the function
            test_args: Function call with test arguments
            
        Returns:
            Tuple of (success, binary_path, error_message)
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            asm_file = Path(tmpdir) / "func.s"
            wrapper_file = Path(tmpdir) / "wrapper.c"
            binary_file = Path(tmpdir) / "benchmark"
            
            # Write assembly
            with open(asm_file, 'w') as f:
                f.write(assembly)
            
            # Create wrapper C code
            wrapper_code = self.BENCHMARK_WRAPPER_TEMPLATE.format(
                extern_declaration=f"extern {function_signature};",
                function_call=test_args
            )
            
            with open(wrapper_file, 'w') as f:
                f.write(wrapper_code)
            
            # Compile
            try:
                result = subprocess.run(
                    [
                        self.compiler,
                        str(wrapper_file),
                        str(asm_file),
                        self.optimization,
                        '-o', str(binary_file),
                        '-lm'  # Link math library
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                
                if result.returncode == 0:
                    # Copy binary to persistent location
                    import shutil
                    persistent_binary = Path(tempfile.gettempdir()) / f"benchmark_{function_name}"
                    shutil.copy(binary_file, persistent_binary)
                    return True, str(persistent_binary), None
                else:
                    return False, None, result.stderr
                    
            except Exception as e:
                return False, None, str(e)
    
    def run_benchmark(
        self,
        binary_path: str,
        iterations: int = 1000000,
        runs: int = 10
    ) -> Tuple[bool, Optional[List[float]], Optional[str]]:
        """
        Run benchmark binary multiple times and collect timing data.
        
        Args:
            binary_path: Path to benchmark binary
            iterations: Number of iterations per run
            runs: Number of times to run the benchmark
            
        Returns:
            Tuple of (success, timing_data_ns, error_message)
        """
        timings = []
        
        try:
            for _ in range(runs):
                result = subprocess.run(
                    [binary_path, str(iterations)],
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                
                if result.returncode == 0:
                    # Parse timing output (nanoseconds per iteration)
                    timing_ns = float(result.stdout.strip())
                    timings.append(timing_ns)
                else:
                    return False, None, f"Benchmark failed: {result.stderr}"
            
            return True, timings, None
            
        except Exception as e:
            return False, None, str(e)
    
    def benchmark_assembly(
        self,
        assembly: str,
        function_name: str,
        iterations: int = 1000000,
        runs: int = 10,
        function_signature: str = "void test_func()",
        test_args: str = "test_func()"
    ) -> Optional[BenchmarkResult]:
        """
        Complete benchmark of assembly code.
        
        Args:
            assembly: Assembly code to benchmark
            function_name: Name of the function
            iterations: Iterations per benchmark run
            runs: Number of benchmark runs
            function_signature: C function signature
            test_args: Function call with test arguments
            
        Returns:
            BenchmarkResult or None if benchmark failed
        """
        print(f"Benchmarking {function_name}...")
        
        # Create benchmark binary
        success, binary_path, error = self.create_benchmark_binary(
            assembly, function_name, function_signature, test_args
        )
        
        if not success:
            print(f"Failed to create benchmark: {error}")
            return None
        
        # Run benchmark
        success, timings, error = self.run_benchmark(
            binary_path, iterations, runs
        )
        
        if not success:
            print(f"Benchmark execution failed: {error}")
            return None
        
        # Calculate statistics
        avg_time = statistics.mean(timings)
        std_time = statistics.stdev(timings) if len(timings) > 1 else 0
        min_time = min(timings)
        max_time = max(timings)
        
        # Cleanup
        Path(binary_path).unlink(missing_ok=True)
        
        return BenchmarkResult(
            function_name=function_name,
            avg_execution_time_ns=avg_time,
            std_execution_time_ns=std_time,
            min_execution_time_ns=min_time,
            max_execution_time_ns=max_time,
            iterations=iterations
        )
    
    def compare_optimizations(
        self,
        function_name: str,
        asm_O0: str,
        asm_generated: str,
        asm_O3: str,
        iterations: int = 1000000
    ) -> Dict:
        """
        Compare performance across optimization levels.
        
        Args:
            function_name: Name of the function
            asm_O0: Unoptimized assembly
            asm_generated: Model-generated assembly
            asm_O3: GCC -O3 optimized assembly
            iterations: Benchmark iterations
            
        Returns:
            Dictionary with comparative results
        """
        print(f"\nComparing optimizations for {function_name}")
        print("="*60)
        
        # Benchmark each version
        result_O0 = self.benchmark_assembly(
            asm_O0, function_name, iterations
        )
        
        result_generated = self.benchmark_assembly(
            asm_generated, function_name, iterations
        )
        
        result_O3 = self.benchmark_assembly(
            asm_O3, function_name, iterations
        )
        
        # Calculate speedups
        comparison = {
            'function_name': function_name,
            'benchmarks': {
                'O0': result_O0.__dict__ if result_O0 else None,
                'generated': result_generated.__dict__ if result_generated else None,
                'O3': result_O3.__dict__ if result_O3 else None
            }
        }
        
        if result_O0 and result_generated and result_O3:
            speedup_vs_O0 = result_O0.avg_execution_time_ns / result_generated.avg_execution_time_ns
            speedup_vs_O3 = result_generated.avg_execution_time_ns / result_O3.avg_execution_time_ns
            
            comparison['speedups'] = {
                'generated_vs_O0': speedup_vs_O0,
                'O3_vs_generated': speedup_vs_O3,
                'better_than_O3': speedup_vs_O3 > 1.0
            }
            
            # Print results
            print(f"\nResults (avg time per call):")
            print(f"  -O0:        {result_O0.avg_execution_time_ns:.2f} ns")
            print(f"  Generated:  {result_generated.avg_execution_time_ns:.2f} ns  "
                  f"({speedup_vs_O0:.2f}x speedup)")
            print(f"  GCC -O3:    {result_O3.avg_execution_time_ns:.2f} ns  "
                  f"({1/speedup_vs_O3:.2f}x speedup)")
            
            if speedup_vs_O3 > 1.0:
                print(f"\n✓ Model beats GCC -O3 by {(speedup_vs_O3-1)*100:.1f}%")
            elif speedup_vs_O3 > 0.95:
                print(f"\n≈ Model performance within 5% of GCC -O3")
            else:
                print(f"\n✗ Model slower than GCC -O3 by {(1-speedup_vs_O3)*100:.1f}%")
        
        print("="*60)
        return comparison


class BenchmarkSuite:
    """Run comprehensive benchmark suites on test datasets."""
    
    def __init__(self, test_data_path: str):
        """
        Initialize benchmark suite.
        
        Args:
            test_data_path: Path to test dataset (JSONL)
        """
        self.test_data_path = test_data_path
        self.benchmarker = PerformanceBenchmark()
    
    def load_test_data(self) -> List[Dict]:
        """Load test dataset."""
        test_cases = []
        with open(self.test_data_path, 'r') as f:
            for line in f:
                if line.strip():
                    test_cases.append(json.loads(line))
        return test_cases
    
    def run_full_suite(
        self,
        model_inference_fn,
        max_cases: Optional[int] = None
    ) -> Dict:
        """
        Run complete benchmark suite.
        
        Args:
            model_inference_fn: Function that takes source code and returns assembly
            max_cases: Maximum test cases to run (None for all)
            
        Returns:
            Summary statistics
        """
        test_cases = self.load_test_data()
        if max_cases:
            test_cases = test_cases[:max_cases]
        
        results = []
        wins = 0
        losses = 0
        ties = 0
        
        for i, test_case in enumerate(test_cases):
            print(f"\nTest case {i+1}/{len(test_cases)}")
            
            # Get model prediction
            generated_asm = model_inference_fn(test_case['source_code'])
            
            # Benchmark
            comparison = self.benchmarker.compare_optimizations(
                function_name=test_case['function_name'],
                asm_O0=test_case['asm_O0'],
                asm_generated=generated_asm,
                asm_O3=test_case['asm_O3']
            )
            
            results.append(comparison)
            
            # Track wins/losses/ties
            if comparison.get('speedups', {}).get('better_than_O3', False):
                wins += 1
            elif comparison.get('speedups', {}).get('O3_vs_generated', 0) > 1.05:
                losses += 1
            else:
                ties += 1
        
        # Summary
        summary = {
            'total_tests': len(results),
            'wins': wins,
            'losses': losses,
            'ties': ties,
            'win_rate': wins / len(results) * 100 if results else 0,
            'detailed_results': results
        }
        
        print(f"\n{'='*60}")
        print("Benchmark Suite Summary")
        print(f"{'='*60}")
        print(f"Total tests: {summary['total_tests']}")
        print(f"Wins (better than GCC -O3): {wins} ({summary['win_rate']:.1f}%)")
        print(f"Ties (within 5%): {ties}")
        print(f"Losses: {losses}")
        print(f"{'='*60}\n")
        
        return summary


def main():
    """Example usage."""
    # This would normally use actual compiled assembly
    print("Performance benchmarking example")
    print("In production, this would benchmark real assembly code")
    
    # Example: Create a simple benchmark
    benchmarker = PerformanceBenchmark()
    
    # Normally you'd have actual assembly here
    print("\nTo use this module:")
    print("1. Compile your functions to assembly")
    print("2. Use benchmark_assembly() or compare_optimizations()")
    print("3. Analyze the performance results")


if __name__ == '__main__':
    main()

