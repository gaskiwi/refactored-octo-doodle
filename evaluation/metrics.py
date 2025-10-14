"""
Evaluation Metrics

Metrics for assessing the quality of generated assembly code.
"""

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import difflib


@dataclass
class AssemblyMetrics:
    """Metrics for evaluating assembly quality."""
    
    # Correctness
    compiles: bool
    runs_successfully: bool
    semantically_equivalent: bool
    
    # Optimization quality
    instruction_count: int
    instruction_reduction_vs_O0: float
    instruction_vs_gcc_O3: float
    
    # Code quality
    register_usage_score: float
    memory_access_count: int
    branch_count: int
    
    # Comparison with baseline
    better_than_gcc_O3: bool
    equivalent_to_gcc_O3: bool
    
    # Performance (if measured)
    execution_cycles: Optional[int] = None
    execution_time_ns: Optional[int] = None
    
    # Error information
    compilation_error: Optional[str] = None
    runtime_error: Optional[str] = None


class AssemblyEvaluator:
    """Evaluate generated assembly code quality."""
    
    def __init__(self, compiler: str = "gcc", timeout: int = 10):
        """
        Initialize evaluator.
        
        Args:
            compiler: Compiler to use for verification (gcc or clang)
            timeout: Timeout for compilation and execution in seconds
        """
        self.compiler = compiler
        self.timeout = timeout
    
    def count_instructions(self, assembly: str) -> int:
        """
        Count assembly instructions.
        
        Args:
            assembly: Assembly code
            
        Returns:
            Number of instructions
        """
        count = 0
        for line in assembly.split('\n'):
            line = line.strip()
            # Skip empty lines, comments, labels, and directives
            if (line and 
                not line.startswith('#') and 
                not line.startswith('.') and 
                not line.startswith(';') and
                not line.endswith(':') and
                line):
                count += 1
        return count
    
    def analyze_register_usage(self, assembly: str) -> float:
        """
        Analyze register usage efficiency.
        
        Returns a score from 0-1 where higher is better.
        Considers number of unique registers used and spills to memory.
        
        Args:
            assembly: Assembly code
            
        Returns:
            Register usage efficiency score
        """
        registers_used = set()
        memory_spills = 0
        
        # x86-64 register patterns
        register_pattern = re.compile(r'\b(rax|rbx|rcx|rdx|rsi|rdi|rbp|rsp|r[89]|r1[0-5])\b')
        spill_pattern = re.compile(r'(mov|store).*(stack|rbp|rsp)')
        
        for line in assembly.split('\n'):
            line = line.strip().lower()
            
            # Find registers
            regs = register_pattern.findall(line)
            registers_used.update(regs)
            
            # Count memory spills
            if spill_pattern.search(line):
                memory_spills += 1
        
        # Calculate score
        # Optimal: use many registers (fewer spills)
        # Penalty for excessive spills
        num_regs = len(registers_used)
        optimal_regs = 14  # x86-64 has ~14 general purpose registers
        
        reg_score = min(num_regs / optimal_regs, 1.0)
        spill_penalty = max(0, 1.0 - (memory_spills * 0.05))
        
        return reg_score * spill_penalty
    
    def count_memory_accesses(self, assembly: str) -> int:
        """
        Count memory access instructions.
        
        Args:
            assembly: Assembly code
            
        Returns:
            Number of memory accesses
        """
        count = 0
        memory_pattern = re.compile(r'\b(mov|load|store|lea)\b.*\[')
        
        for line in assembly.split('\n'):
            if memory_pattern.search(line.lower()):
                count += 1
        
        return count
    
    def count_branches(self, assembly: str) -> int:
        """
        Count branch instructions (jumps, calls).
        
        Args:
            assembly: Assembly code
            
        Returns:
            Number of branch instructions
        """
        count = 0
        branch_pattern = re.compile(r'\b(jmp|je|jne|jg|jl|jge|jle|jz|jnz|call|ret)\b')
        
        for line in assembly.split('\n'):
            if branch_pattern.search(line.lower()):
                count += 1
        
        return count
    
    def compile_assembly(
        self, 
        assembly: str,
        output_file: Optional[str] = None
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Compile assembly to binary.
        
        Args:
            assembly: Assembly code
            output_file: Output binary path (temporary if None)
            
        Returns:
            Tuple of (success, binary_path, error_message)
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            asm_file = Path(tmpdir) / "code.s"
            
            if output_file is None:
                output_file = str(Path(tmpdir) / "output")
            
            # Write assembly to file
            with open(asm_file, 'w') as f:
                f.write(assembly)
            
            # Compile
            try:
                result = subprocess.run(
                    [self.compiler, str(asm_file), '-o', output_file],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout
                )
                
                if result.returncode == 0:
                    return True, output_file, None
                else:
                    return False, None, result.stderr
                    
            except subprocess.TimeoutExpired:
                return False, None, "Compilation timeout"
            except Exception as e:
                return False, None, str(e)
    
    def test_semantic_equivalence(
        self,
        assembly1: str,
        assembly2: str,
        test_inputs: Optional[list] = None
    ) -> Tuple[bool, Optional[str]]:
        """
        Test if two assembly implementations are semantically equivalent.
        
        This is a simplified test - compiles both and checks if they produce
        the same results for test inputs.
        
        Args:
            assembly1: First assembly implementation
            assembly2: Second assembly implementation  
            test_inputs: Optional test inputs to try
            
        Returns:
            Tuple of (equivalent, error_message)
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            binary1 = Path(tmpdir) / "bin1"
            binary2 = Path(tmpdir) / "bin2"
            
            # Compile both
            success1, _, error1 = self.compile_assembly(assembly1, str(binary1))
            success2, _, error2 = self.compile_assembly(assembly2, str(binary2))
            
            if not success1:
                return False, f"Assembly 1 compilation failed: {error1}"
            if not success2:
                return False, f"Assembly 2 compilation failed: {error2}"
            
            # Run both and compare outputs
            # This is simplified - in practice you'd need proper test harness
            try:
                result1 = subprocess.run(
                    [str(binary1)],
                    capture_output=True,
                    timeout=self.timeout
                )
                result2 = subprocess.run(
                    [str(binary2)],
                    capture_output=True,
                    timeout=self.timeout
                )
                
                # Compare outputs and return codes
                if result1.returncode == result2.returncode and \
                   result1.stdout == result2.stdout:
                    return True, None
                else:
                    return False, "Different outputs or return codes"
                    
            except Exception as e:
                return False, f"Execution error: {e}"
    
    def evaluate(
        self,
        generated_assembly: str,
        baseline_O0: str,
        reference_O3: str,
        source_code: Optional[str] = None
    ) -> AssemblyMetrics:
        """
        Comprehensive evaluation of generated assembly.
        
        Args:
            generated_assembly: Assembly generated by the model
            baseline_O0: Baseline unoptimized assembly
            reference_O3: Reference GCC -O3 assembly
            source_code: Original source code (for additional verification)
            
        Returns:
            AssemblyMetrics object
        """
        # Test compilation
        compiles, binary_path, compile_error = self.compile_assembly(generated_assembly)
        
        # Test execution
        runs_successfully = False
        runtime_error = None
        if compiles:
            try:
                result = subprocess.run(
                    [binary_path],
                    capture_output=True,
                    timeout=self.timeout
                )
                runs_successfully = result.returncode == 0
                if not runs_successfully:
                    runtime_error = result.stderr.decode()
            except Exception as e:
                runtime_error = str(e)
        
        # Test semantic equivalence with GCC -O3
        semantically_equivalent = False
        if compiles and runs_successfully:
            semantically_equivalent, _ = self.test_semantic_equivalence(
                generated_assembly, reference_O3
            )
        
        # Count instructions
        inst_count = self.count_instructions(generated_assembly)
        inst_count_O0 = self.count_instructions(baseline_O0)
        inst_count_O3 = self.count_instructions(reference_O3)
        
        # Calculate reduction percentages
        reduction_vs_O0 = ((inst_count_O0 - inst_count) / inst_count_O0 * 100) \
            if inst_count_O0 > 0 else 0
        
        diff_vs_O3 = ((inst_count - inst_count_O3) / inst_count_O3 * 100) \
            if inst_count_O3 > 0 else 0
        
        # Quality metrics
        reg_score = self.analyze_register_usage(generated_assembly)
        mem_accesses = self.count_memory_accesses(generated_assembly)
        branches = self.count_branches(generated_assembly)
        
        # Comparison with GCC -O3
        better_than_gcc = inst_count < inst_count_O3
        equivalent_to_gcc = abs(inst_count - inst_count_O3) <= 2  # Within 2 instructions
        
        return AssemblyMetrics(
            compiles=compiles,
            runs_successfully=runs_successfully,
            semantically_equivalent=semantically_equivalent,
            instruction_count=inst_count,
            instruction_reduction_vs_O0=reduction_vs_O0,
            instruction_vs_gcc_O3=diff_vs_O3,
            register_usage_score=reg_score,
            memory_access_count=mem_accesses,
            branch_count=branches,
            better_than_gcc_O3=better_than_gcc,
            equivalent_to_gcc_O3=equivalent_to_gcc,
            compilation_error=compile_error,
            runtime_error=runtime_error
        )


def print_metrics(metrics: AssemblyMetrics):
    """Pretty print evaluation metrics."""
    print("\n" + "="*60)
    print("Assembly Evaluation Metrics")
    print("="*60)
    
    print("\nCorrectness:")
    print(f"  Compiles:              {'✓' if metrics.compiles else '✗'}")
    print(f"  Runs Successfully:     {'✓' if metrics.runs_successfully else '✗'}")
    print(f"  Semantically Correct:  {'✓' if metrics.semantically_equivalent else '✗'}")
    
    print("\nOptimization Quality:")
    print(f"  Instruction Count:     {metrics.instruction_count}")
    print(f"  Reduction vs -O0:      {metrics.instruction_reduction_vs_O0:+.1f}%")
    print(f"  Diff vs GCC -O3:       {metrics.instruction_vs_gcc_O3:+.1f}%")
    print(f"  Better than GCC -O3:   {'✓' if metrics.better_than_gcc_O3 else '✗'}")
    print(f"  Equivalent to GCC -O3: {'✓' if metrics.equivalent_to_gcc_O3 else '✗'}")
    
    print("\nCode Quality:")
    print(f"  Register Usage Score:  {metrics.register_usage_score:.2f}")
    print(f"  Memory Accesses:       {metrics.memory_access_count}")
    print(f"  Branch Instructions:   {metrics.branch_count}")
    
    if metrics.compilation_error:
        print(f"\nCompilation Error:")
        print(f"  {metrics.compilation_error}")
    
    if metrics.runtime_error:
        print(f"\nRuntime Error:")
        print(f"  {metrics.runtime_error}")
    
    print("="*60 + "\n")


def main():
    """Example usage."""
    # Example assembly snippets
    baseline_O0 = """
    push rbp
    mov rbp, rsp
    mov DWORD PTR [rbp-4], edi
    mov DWORD PTR [rbp-8], esi
    mov edx, DWORD PTR [rbp-4]
    mov eax, DWORD PTR [rbp-8]
    add eax, edx
    pop rbp
    ret
    """
    
    reference_O3 = """
    lea eax, [rdi+rsi]
    ret
    """
    
    generated = """
    mov eax, edi
    add eax, esi
    ret
    """
    
    evaluator = AssemblyEvaluator()
    metrics = evaluator.evaluate(generated, baseline_O0, reference_O3)
    print_metrics(metrics)


if __name__ == '__main__':
    main()

