"""
Evaluation Metrics

Language-aware metrics for assessing the quality of generated compiled output.
Supports x86-64 assembly (C/C++), CPython bytecode (Python), and
WASM/V8 bytecode (JavaScript).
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
    """Metrics for evaluating x86-64 assembly quality."""

    compiles: bool
    runs_successfully: bool
    semantically_equivalent: bool

    instruction_count: int
    instruction_reduction_vs_O0: float
    instruction_vs_gcc_O3: float

    register_usage_score: float
    memory_access_count: int
    branch_count: int

    better_than_gcc_O3: bool
    equivalent_to_gcc_O3: bool

    execution_cycles: Optional[int] = None
    execution_time_ns: Optional[int] = None

    compilation_error: Optional[str] = None
    runtime_error: Optional[str] = None


class AssemblyEvaluator:
    """Evaluate generated x86-64 assembly code quality."""

    def __init__(self, compiler: str = "gcc", timeout: int = 10):
        self.compiler = compiler
        self.timeout = timeout

    def count_instructions(self, assembly: str) -> int:
        count = 0
        for line in assembly.split('\n'):
            line = line.strip()
            if (line and
                not line.startswith('#') and
                not line.startswith('.') and
                not line.startswith(';') and
                not line.endswith(':')):
                count += 1
        return count

    def analyze_register_usage(self, assembly: str) -> float:
        registers_used = set()
        memory_spills = 0

        register_pattern = re.compile(r'\b(rax|rbx|rcx|rdx|rsi|rdi|rbp|rsp|r[89]|r1[0-5])\b')
        spill_pattern = re.compile(r'(mov|store).*(stack|rbp|rsp)')

        for line in assembly.split('\n'):
            line = line.strip().lower()
            regs = register_pattern.findall(line)
            registers_used.update(regs)
            if spill_pattern.search(line):
                memory_spills += 1

        num_regs = len(registers_used)
        optimal_regs = 14
        reg_score = min(num_regs / optimal_regs, 1.0)
        spill_penalty = max(0, 1.0 - (memory_spills * 0.05))

        return reg_score * spill_penalty

    def count_memory_accesses(self, assembly: str) -> int:
        count = 0
        memory_pattern = re.compile(r'\b(mov|load|store|lea)\b.*\[')
        for line in assembly.split('\n'):
            if memory_pattern.search(line.lower()):
                count += 1
        return count

    def count_branches(self, assembly: str) -> int:
        count = 0
        branch_pattern = re.compile(r'\b(jmp|je|jne|jg|jl|jge|jle|jz|jnz|call|ret)\b')
        for line in assembly.split('\n'):
            if branch_pattern.search(line.lower()):
                count += 1
        return count

    def compile_assembly(
        self,
        assembly: str,
        output_file: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        with tempfile.TemporaryDirectory() as tmpdir:
            asm_file = Path(tmpdir) / "code.s"
            if output_file is None:
                output_file = str(Path(tmpdir) / "output")

            asm_file.write_text(assembly)

            try:
                result = subprocess.run(
                    [self.compiler, str(asm_file), '-o', output_file],
                    capture_output=True, text=True, timeout=self.timeout,
                )
                if result.returncode == 0:
                    return True, output_file, None
                return False, None, result.stderr
            except subprocess.TimeoutExpired:
                return False, None, "Compilation timeout"
            except Exception as e:
                return False, None, str(e)

    def test_semantic_equivalence(
        self,
        assembly1: str,
        assembly2: str,
        test_inputs: Optional[list] = None,
    ) -> Tuple[bool, Optional[str]]:
        with tempfile.TemporaryDirectory() as tmpdir:
            binary1 = Path(tmpdir) / "bin1"
            binary2 = Path(tmpdir) / "bin2"

            success1, _, error1 = self.compile_assembly(assembly1, str(binary1))
            success2, _, error2 = self.compile_assembly(assembly2, str(binary2))

            if not success1:
                return False, f"Assembly 1 compilation failed: {error1}"
            if not success2:
                return False, f"Assembly 2 compilation failed: {error2}"

            try:
                result1 = subprocess.run([str(binary1)], capture_output=True, timeout=self.timeout)
                result2 = subprocess.run([str(binary2)], capture_output=True, timeout=self.timeout)

                if result1.returncode == result2.returncode and result1.stdout == result2.stdout:
                    return True, None
                return False, "Different outputs or return codes"
            except Exception as e:
                return False, f"Execution error: {e}"

    def evaluate(
        self,
        generated_assembly: str,
        baseline_O0: str,
        reference_O3: str,
        source_code: Optional[str] = None,
    ) -> AssemblyMetrics:
        compiles, binary_path, compile_error = self.compile_assembly(generated_assembly)

        runs_successfully = False
        runtime_error = None
        if compiles:
            try:
                result = subprocess.run([binary_path], capture_output=True, timeout=self.timeout)
                runs_successfully = result.returncode == 0
                if not runs_successfully:
                    runtime_error = result.stderr.decode()
            except Exception as e:
                runtime_error = str(e)

        semantically_equivalent = False
        if compiles and runs_successfully:
            semantically_equivalent, _ = self.test_semantic_equivalence(
                generated_assembly, reference_O3,
            )

        inst_count = self.count_instructions(generated_assembly)
        inst_count_O0 = self.count_instructions(baseline_O0)
        inst_count_O3 = self.count_instructions(reference_O3)

        reduction_vs_O0 = (
            (inst_count_O0 - inst_count) / inst_count_O0 * 100
        ) if inst_count_O0 > 0 else 0

        diff_vs_O3 = (
            (inst_count - inst_count_O3) / inst_count_O3 * 100
        ) if inst_count_O3 > 0 else 0

        reg_score = self.analyze_register_usage(generated_assembly)
        mem_accesses = self.count_memory_accesses(generated_assembly)
        branches = self.count_branches(generated_assembly)

        better_than_gcc = inst_count < inst_count_O3
        equivalent_to_gcc = abs(inst_count - inst_count_O3) <= 2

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
            runtime_error=runtime_error,
        )


# ---------------------------------------------------------------------------
# Python bytecode evaluator
# ---------------------------------------------------------------------------

class BytecodeEvaluator:
    """Evaluate CPython bytecode output quality (Python language)."""

    def count_instructions(self, bytecode: str) -> int:
        count = 0
        for line in bytecode.split('\n'):
            stripped = line.strip()
            if not stripped or stripped.startswith(';') or stripped.startswith('Disassembly'):
                continue
            parts = stripped.split()
            if len(parts) >= 2:
                try:
                    int(parts[0])
                    count += 1
                except ValueError:
                    pass
        return count

    def evaluate(
        self,
        generated: str,
        baseline: str,
        reference: str,
    ) -> Dict:
        gen_count = self.count_instructions(generated)
        baseline_count = self.count_instructions(baseline)
        ref_count = self.count_instructions(reference)

        reduction = (
            (baseline_count - gen_count) / baseline_count * 100
        ) if baseline_count > 0 else 0.0

        diff_vs_ref = (
            (gen_count - ref_count) / ref_count * 100
        ) if ref_count > 0 else 0.0

        return {
            'instruction_count': gen_count,
            'instruction_count_baseline': baseline_count,
            'instruction_count_reference': ref_count,
            'instruction_reduction_vs_baseline': reduction,
            'instruction_diff_vs_reference': diff_vs_ref,
            'better_than_reference': gen_count < ref_count,
            'equivalent_to_reference': abs(gen_count - ref_count) <= 2,
        }


# ---------------------------------------------------------------------------
# WASM / V8 bytecode evaluator (JavaScript)
# ---------------------------------------------------------------------------

class WasmEvaluator:
    """Evaluate WASM text or V8 bytecode output quality (JavaScript)."""

    WASM_OPS = (
        'i32.', 'i64.', 'f32.', 'f64.',
        'local.', 'global.', 'memory.',
        'call', 'br', 'return', 'drop', 'select',
        'block', 'loop', 'end', 'if', 'else',
        'nop', 'unreachable',
    )

    def count_instructions(self, output: str) -> int:
        if '; V8 bytecode' in output or '; JavaScript source' in output:
            return self._count_v8(output)
        return self._count_wat(output)

    def _count_wat(self, output: str) -> int:
        count = 0
        for line in output.split('\n'):
            stripped = line.strip()
            if stripped and not stripped.startswith('(') and not stripped.startswith(')') \
                    and not stripped.startswith(';;'):
                if any(stripped.startswith(op) for op in self.WASM_OPS):
                    count += 1
        return count

    def _count_v8(self, output: str) -> int:
        count = 0
        for line in output.split('\n'):
            stripped = line.strip()
            if stripped and not stripped.startswith(';'):
                parts = stripped.split()
                if len(parts) >= 2:
                    try:
                        int(parts[0], 16)
                        count += 1
                    except ValueError:
                        pass
        return count

    def evaluate(
        self,
        generated: str,
        baseline: str,
        reference: str,
    ) -> Dict:
        gen_count = self.count_instructions(generated)
        baseline_count = self.count_instructions(baseline)
        ref_count = self.count_instructions(reference)

        reduction = (
            (baseline_count - gen_count) / baseline_count * 100
        ) if baseline_count > 0 else 0.0

        diff_vs_ref = (
            (gen_count - ref_count) / ref_count * 100
        ) if ref_count > 0 else 0.0

        return {
            'instruction_count': gen_count,
            'instruction_count_baseline': baseline_count,
            'instruction_count_reference': ref_count,
            'instruction_reduction_vs_baseline': reduction,
            'instruction_diff_vs_reference': diff_vs_ref,
            'better_than_reference': gen_count < ref_count,
            'equivalent_to_reference': abs(gen_count - ref_count) <= 2,
        }


# ---------------------------------------------------------------------------
# Unified evaluator that dispatches by language
# ---------------------------------------------------------------------------

class CodeEvaluator:
    """Language-aware evaluator that dispatches to the right sub-evaluator."""

    def __init__(self, compiler: str = "gcc", timeout: int = 10):
        self.asm_evaluator = AssemblyEvaluator(compiler=compiler, timeout=timeout)
        self.bytecode_evaluator = BytecodeEvaluator()
        self.wasm_evaluator = WasmEvaluator()

    def evaluate(
        self,
        generated_output: str,
        baseline: str,
        reference: str,
        language: str = 'c',
        source_code: Optional[str] = None,
    ) -> Dict:
        if language in ('c', 'cpp'):
            metrics = self.asm_evaluator.evaluate(
                generated_assembly=generated_output,
                baseline_O0=baseline,
                reference_O3=reference,
                source_code=source_code,
            )
            return {
                'compiles': metrics.compiles,
                'runs_successfully': metrics.runs_successfully,
                'semantically_equivalent': metrics.semantically_equivalent,
                'instruction_count': metrics.instruction_count,
                'instruction_reduction_vs_O0': metrics.instruction_reduction_vs_O0,
                'instruction_vs_reference': metrics.instruction_vs_gcc_O3,
                'better_than_reference': metrics.better_than_gcc_O3,
                'equivalent_to_reference': metrics.equivalent_to_gcc_O3,
                'register_usage_score': metrics.register_usage_score,
                'compilation_error': metrics.compilation_error,
                'runtime_error': metrics.runtime_error,
            }

        if language == 'python':
            return self.bytecode_evaluator.evaluate(generated_output, baseline, reference)

        if language == 'javascript':
            return self.wasm_evaluator.evaluate(generated_output, baseline, reference)

        return {'error': f'Unsupported language: {language}'}


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def print_metrics(metrics: AssemblyMetrics):
    """Pretty print evaluation metrics (x86-64 assembly)."""
    print("\n" + "=" * 60)
    print("Assembly Evaluation Metrics")
    print("=" * 60)

    print("\nCorrectness:")
    print(f"  Compiles:              {'Y' if metrics.compiles else 'N'}")
    print(f"  Runs Successfully:     {'Y' if metrics.runs_successfully else 'N'}")
    print(f"  Semantically Correct:  {'Y' if metrics.semantically_equivalent else 'N'}")

    print("\nOptimization Quality:")
    print(f"  Instruction Count:     {metrics.instruction_count}")
    print(f"  Reduction vs -O0:      {metrics.instruction_reduction_vs_O0:+.1f}%")
    print(f"  Diff vs GCC -O3:       {metrics.instruction_vs_gcc_O3:+.1f}%")
    print(f"  Better than GCC -O3:   {'Y' if metrics.better_than_gcc_O3 else 'N'}")
    print(f"  Equivalent to GCC -O3: {'Y' if metrics.equivalent_to_gcc_O3 else 'N'}")

    print("\nCode Quality:")
    print(f"  Register Usage Score:  {metrics.register_usage_score:.2f}")
    print(f"  Memory Accesses:       {metrics.memory_access_count}")
    print(f"  Branch Instructions:   {metrics.branch_count}")

    if metrics.compilation_error:
        print(f"\nCompilation Error:\n  {metrics.compilation_error}")
    if metrics.runtime_error:
        print(f"\nRuntime Error:\n  {metrics.runtime_error}")

    print("=" * 60 + "\n")


def print_generic_metrics(metrics_dict: Dict, language: str):
    """Pretty print evaluation metrics for any language."""
    print("\n" + "=" * 60)
    print(f"Evaluation Metrics ({language})")
    print("=" * 60)
    for k, v in metrics_dict.items():
        if isinstance(v, float):
            print(f"  {k}: {v:+.2f}")
        elif isinstance(v, bool):
            print(f"  {k}: {'Y' if v else 'N'}")
        else:
            print(f"  {k}: {v}")
    print("=" * 60 + "\n")


def main():
    """Example usage."""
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
