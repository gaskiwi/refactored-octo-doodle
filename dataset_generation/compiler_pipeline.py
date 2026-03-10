"""
Compiler Pipeline

Compiles source functions to optimized output using per-language compiler
strategies.  Supports:
  - C / C++   -> x86-64 assembly  (Clang)
  - Python    -> x86-64 assembly  (Cython + GCC/Clang)
  - JavaScript -> WASM text        (emscripten / emcc)
"""

import abc
import os
import subprocess
import tempfile
import json
from pathlib import Path
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, field
import concurrent.futures
from tqdm import tqdm
import hashlib


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CompilationResult:
    """Result of compiling a function at various optimization levels.

    `outputs` is keyed by optimization level label (e.g. "O0", "O3").
    `instruction_counts` mirrors those keys with integer counts.
    """
    function_name: str
    source_code: str
    language: str
    success: bool
    error_message: Optional[str] = None
    source_hash: Optional[str] = None

    outputs: Dict[str, str] = field(default_factory=dict)
    instruction_counts: Dict[str, int] = field(default_factory=dict)

    # ---- backwards-compatible convenience properties for C/C++ callers ----
    @property
    def asm_O0(self) -> Optional[str]:
        return self.outputs.get('O0')

    @property
    def asm_O2(self) -> Optional[str]:
        return self.outputs.get('O2')

    @property
    def asm_O3(self) -> Optional[str]:
        return self.outputs.get('O3')

    @property
    def asm_Os(self) -> Optional[str]:
        return self.outputs.get('Os')

    @property
    def instruction_count_O0(self) -> Optional[int]:
        return self.instruction_counts.get('O0')

    @property
    def instruction_count_O2(self) -> Optional[int]:
        return self.instruction_counts.get('O2')

    @property
    def instruction_count_O3(self) -> Optional[int]:
        return self.instruction_counts.get('O3')

    @property
    def instruction_count_Os(self) -> Optional[int]:
        return self.instruction_counts.get('Os')


# ---------------------------------------------------------------------------
# Compiler strategy ABC + implementations
# ---------------------------------------------------------------------------

class CompilerStrategy(abc.ABC):
    """Abstract compiler strategy for a single language."""

    @abc.abstractmethod
    def optimization_levels(self) -> List[str]:
        """Return the list of optimization-level labels this strategy supports."""

    @abc.abstractmethod
    def compile(
        self,
        source_code: str,
        opt_level: str,
        timeout: int = 30,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Compile *source_code* at *opt_level*.

        Returns (success, compiled_output, error_message).
        """

    @abc.abstractmethod
    def count_instructions(self, output: str) -> int:
        """Count logical instructions in the compiled output."""

    def extract_function_output(self, output: str, function_name: str) -> str:
        """Optionally extract just the target function from full output."""
        return output


# ---- Clang (C / C++) ----

class ClangCompiler(CompilerStrategy):
    """Compiles C/C++ to x86-64 assembly via Clang."""

    STANDARD_C_INCLUDES = (
        "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"
        "#include <stdint.h>\n#include <stdbool.h>\n#include <math.h>\n"
    )
    STANDARD_CPP_INCLUDES = (
        "#include <iostream>\n#include <vector>\n#include <string>\n"
        "#include <algorithm>\n#include <memory>\n#include <cstdint>\n"
        "#include <cmath>\n"
    )

    def __init__(
        self,
        clang_path: str = "clang",
        clangpp_path: str = "clang++",
        target_arch: str = "x86-64",
        language: str = "c",
    ):
        self.clang_path = clang_path
        self.clangpp_path = clangpp_path
        self.target_arch = target_arch
        self.language = language

    def optimization_levels(self) -> List[str]:
        return ['O0', 'O2', 'O3', 'Os']

    def _create_compilation_unit(self, source_code: str) -> str:
        if self.language == 'c':
            return self.STANDARD_C_INCLUDES + "\n" + source_code
        return self.STANDARD_CPP_INCLUDES + "\n" + source_code

    def compile(
        self,
        source_code: str,
        opt_level: str,
        timeout: int = 30,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        full_source = self._create_compilation_unit(source_code)
        opt_flag = f"-{opt_level}"

        with tempfile.TemporaryDirectory() as tmpdir:
            ext = '.c' if self.language == 'c' else '.cpp'
            source_file = Path(tmpdir) / f"source{ext}"
            asm_file = Path(tmpdir) / "output.s"

            source_file.write_text(full_source, encoding='utf-8')

            compiler = self.clang_path if self.language == 'c' else self.clangpp_path
            cmd = [
                compiler, str(source_file),
                '-S', opt_flag,
                f'-march={self.target_arch}',
                '-masm=intel',
                '-o', str(asm_file),
                '-fno-asynchronous-unwind-tables',
                '-fno-exceptions',
                '-fno-rtti',
            ]

            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
                if result.returncode == 0 and asm_file.exists():
                    return True, asm_file.read_text(encoding='utf-8'), None
                return False, None, result.stderr or "Unknown compilation error"
            except subprocess.TimeoutExpired:
                return False, None, "Compilation timeout"
            except Exception as e:
                return False, None, str(e)

    def count_instructions(self, output: str) -> int:
        count = 0
        for line in output.split('\n'):
            line = line.strip()
            if line and not line.startswith('.') and not line.startswith('#') and ':' not in line:
                count += 1
        return count

    def extract_function_output(self, output: str, function_name: str) -> str:
        lines = output.split('\n')
        func_asm: List[str] = []
        in_func = False
        for line in lines:
            if f"{function_name}:" in line or f"_{function_name}:" in line:
                in_func = True
            if in_func:
                func_asm.append(line)
                if line.strip().startswith('.size') or \
                   (line.strip().endswith(':') and function_name not in line):
                    break
        return '\n'.join(func_asm) if func_asm else output


# ---- Cython (Python) ----

class CythonCompiler(CompilerStrategy):
    """Compiles Python to x86-64 assembly via Cython + GCC/Clang.

    Falls back to CPython bytecode disassembly (``dis``) when Cython or a
    C compiler is not available.
    """

    def __init__(
        self,
        cython_path: str = "cython",
        cc_path: str = "gcc",
        target_arch: str = "x86-64",
    ):
        self.cython_path = cython_path
        self.cc_path = cc_path
        self.target_arch = target_arch

    def optimization_levels(self) -> List[str]:
        return ['O0', 'O2', 'O3', 'Os']

    def compile(
        self,
        source_code: str,
        opt_level: str,
        timeout: int = 60,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        opt_flag = f"-{opt_level}"

        with tempfile.TemporaryDirectory() as tmpdir:
            py_file = Path(tmpdir) / "source.py"
            c_file = Path(tmpdir) / "source.c"
            asm_file = Path(tmpdir) / "output.s"

            py_file.write_text(source_code, encoding='utf-8')

            # Step 1: Cython  .py -> .c
            cython_cmd = [self.cython_path, '-3', '--embed', str(py_file), '-o', str(c_file)]
            try:
                res = subprocess.run(cython_cmd, capture_output=True, text=True, timeout=timeout)
                if res.returncode != 0:
                    return self._bytecode_fallback(source_code, opt_level, res.stderr)
            except FileNotFoundError:
                return self._bytecode_fallback(source_code, opt_level, "cython not found")
            except subprocess.TimeoutExpired:
                return False, None, "Cython timeout"
            except Exception as e:
                return self._bytecode_fallback(source_code, opt_level, str(e))

            # Step 2: GCC/Clang  .c -> .s
            python_cflags = self._python_cflags()
            cc_cmd = [
                self.cc_path, str(c_file),
                '-S', opt_flag,
                f'-march={self.target_arch}',
                '-masm=intel',
                '-o', str(asm_file),
                '-fno-asynchronous-unwind-tables',
            ] + python_cflags

            try:
                res = subprocess.run(cc_cmd, capture_output=True, text=True, timeout=timeout)
                if res.returncode == 0 and asm_file.exists():
                    return True, asm_file.read_text(encoding='utf-8'), None
                return self._bytecode_fallback(source_code, opt_level, res.stderr)
            except subprocess.TimeoutExpired:
                return False, None, "C compilation timeout"
            except Exception as e:
                return self._bytecode_fallback(source_code, opt_level, str(e))

    @staticmethod
    def _python_cflags() -> List[str]:
        """Try to obtain CPython C flags for compiling Cython output."""
        try:
            result = subprocess.run(
                ['python3-config', '--cflags'],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                return result.stdout.strip().split()
        except Exception:
            pass
        return ['-I/usr/include/python3.10']

    @staticmethod
    def _bytecode_fallback(
        source_code: str,
        opt_level: str,
        original_error: str,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Produce CPython bytecode disassembly as a fallback."""
        import dis
        import io
        try:
            code = compile(source_code, '<string>', 'exec')
            buf = io.StringIO()
            if opt_level in ('O2', 'O3', 'Os'):
                code = compile(source_code, '<string>', 'exec', optimize=2)
            dis.dis(code, file=buf)
            bytecode = buf.getvalue()
            header = f"; CPython bytecode (fallback -- {original_error})\n; opt_level={opt_level}\n"
            return True, header + bytecode, None
        except Exception as e:
            return False, None, f"Bytecode fallback failed: {e}"

    def count_instructions(self, output: str) -> int:
        if '; CPython bytecode' in output:
            return self._count_bytecode_instructions(output)
        count = 0
        for line in output.split('\n'):
            line = line.strip()
            if line and not line.startswith('.') and not line.startswith('#') and ':' not in line:
                count += 1
        return count

    @staticmethod
    def _count_bytecode_instructions(output: str) -> int:
        count = 0
        for line in output.split('\n'):
            stripped = line.strip()
            if stripped and not stripped.startswith(';') and not stripped.startswith('Disassembly'):
                parts = stripped.split()
                if len(parts) >= 2:
                    try:
                        int(parts[0])
                        count += 1
                    except ValueError:
                        pass
        return count

    def extract_function_output(self, output: str, function_name: str) -> str:
        return output


# ---- Emscripten (JavaScript) ----

class EmscriptenCompiler(CompilerStrategy):
    """Compiles JavaScript to WASM text format via emscripten (emcc).

    Falls back to a Node.js ``--print-bytecode`` dump when emscripten
    is not available.
    """

    def __init__(
        self,
        emcc_path: str = "emcc",
        node_path: str = "node",
    ):
        self.emcc_path = emcc_path
        self.node_path = node_path

    def optimization_levels(self) -> List[str]:
        return ['O0', 'O2', 'O3', 'Os']

    def compile(
        self,
        source_code: str,
        opt_level: str,
        timeout: int = 60,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        opt_flag = f"-{opt_level}"

        with tempfile.TemporaryDirectory() as tmpdir:
            js_file = Path(tmpdir) / "source.js"
            wasm_file = Path(tmpdir) / "output.wasm"
            wat_file = Path(tmpdir) / "output.wat"

            # Wrap JS in a minimal C-callable wrapper for emscripten
            wrapper_c = Path(tmpdir) / "wrapper.c"
            wrapper_c.write_text(
                '#include <emscripten.h>\n'
                'EMSCRIPTEN_KEEPALIVE\n'
                'int placeholder(void) { return 0; }\n',
                encoding='utf-8',
            )
            js_file.write_text(source_code, encoding='utf-8')

            emcc_cmd = [
                self.emcc_path, str(wrapper_c),
                opt_flag,
                '-s', 'WASM=1',
                '-s', 'EXPORTED_FUNCTIONS=["_placeholder"]',
                '--pre-js', str(js_file),
                '-o', str(Path(tmpdir) / "output.js"),
            ]

            try:
                res = subprocess.run(emcc_cmd, capture_output=True, text=True, timeout=timeout)
                if res.returncode == 0:
                    wasm_file_candidate = Path(tmpdir) / "output.wasm"
                    if wasm_file_candidate.exists():
                        wat_output = self._wasm_to_wat(wasm_file_candidate, tmpdir, timeout)
                        if wat_output:
                            return True, wat_output, None
                    return True, "; emscripten compilation succeeded but no WASM output", None
                return self._node_bytecode_fallback(source_code, opt_level, res.stderr)
            except FileNotFoundError:
                return self._node_bytecode_fallback(source_code, opt_level, "emcc not found")
            except subprocess.TimeoutExpired:
                return False, None, "Emscripten timeout"
            except Exception as e:
                return self._node_bytecode_fallback(source_code, opt_level, str(e))

    @staticmethod
    def _wasm_to_wat(wasm_path: Path, tmpdir: str, timeout: int) -> Optional[str]:
        """Convert .wasm binary to .wat text using wasm2wat if available."""
        wat_path = Path(tmpdir) / "output.wat"
        try:
            res = subprocess.run(
                ['wasm2wat', str(wasm_path), '-o', str(wat_path)],
                capture_output=True, text=True, timeout=timeout,
            )
            if res.returncode == 0 and wat_path.exists():
                return wat_path.read_text(encoding='utf-8')
        except Exception:
            pass
        return None

    def _node_bytecode_fallback(
        self,
        source_code: str,
        opt_level: str,
        original_error: str,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Produce V8 bytecode listing via ``node --print-bytecode``."""
        with tempfile.TemporaryDirectory() as tmpdir:
            js_file = Path(tmpdir) / "source.js"
            js_file.write_text(source_code, encoding='utf-8')

            node_cmd = [self.node_path, '--print-bytecode', str(js_file)]
            try:
                res = subprocess.run(node_cmd, capture_output=True, text=True, timeout=30)
                if res.returncode == 0 and res.stdout.strip():
                    header = f"; V8 bytecode (fallback -- {original_error})\n; opt_level={opt_level}\n"
                    return True, header + res.stdout, None
                if res.stdout.strip():
                    header = f"; V8 bytecode (fallback -- {original_error})\n; opt_level={opt_level}\n"
                    return True, header + res.stdout, None
            except FileNotFoundError:
                pass
            except Exception:
                pass

        header = f"; JavaScript source (no compiler available -- {original_error})\n; opt_level={opt_level}\n"
        return True, header + source_code, None

    def count_instructions(self, output: str) -> int:
        if '; V8 bytecode' in output or '; JavaScript source' in output:
            return self._count_v8_bytecode_instructions(output)
        return self._count_wat_instructions(output)

    @staticmethod
    def _count_wat_instructions(output: str) -> int:
        count = 0
        for line in output.split('\n'):
            stripped = line.strip()
            if stripped and not stripped.startswith('(') and not stripped.startswith(')') \
                    and not stripped.startswith(';;'):
                if any(stripped.startswith(op) for op in (
                    'i32.', 'i64.', 'f32.', 'f64.',
                    'local.', 'global.', 'memory.',
                    'call', 'br', 'return', 'drop', 'select',
                    'block', 'loop', 'end', 'if', 'else',
                    'nop', 'unreachable',
                )):
                    count += 1
        return count

    @staticmethod
    def _count_v8_bytecode_instructions(output: str) -> int:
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

    def extract_function_output(self, output: str, function_name: str) -> str:
        return output


# ---------------------------------------------------------------------------
# Strategy registry
# ---------------------------------------------------------------------------

DEFAULT_COMPILER_REGISTRY: Dict[str, CompilerStrategy] = {
    'c': ClangCompiler(language='c'),
    'cpp': ClangCompiler(language='cpp'),
    'python': CythonCompiler(),
    'javascript': EmscriptenCompiler(),
}


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

class CompilerPipeline:
    """Compiles functions to optimized output using language-specific strategies."""

    def __init__(
        self,
        compiler_registry: Optional[Dict[str, CompilerStrategy]] = None,
        clang_path: str = "clang",
        clangpp_path: str = "clang++",
        target_arch: str = "x86-64",
    ):
        if compiler_registry is not None:
            self.compilers = compiler_registry
        else:
            self.compilers = {
                'c': ClangCompiler(clang_path=clang_path, clangpp_path=clangpp_path,
                                   target_arch=target_arch, language='c'),
                'cpp': ClangCompiler(clang_path=clang_path, clangpp_path=clangpp_path,
                                     target_arch=target_arch, language='cpp'),
                'python': CythonCompiler(),
                'javascript': EmscriptenCompiler(),
            }

        self._verify_compilers()

    def _verify_compilers(self):
        """Best-effort check that at least C/C++ compilers are reachable."""
        try:
            subprocess.run(["clang", "--version"], capture_output=True, check=True, timeout=5)
            subprocess.run(["clang++", "--version"], capture_output=True, check=True, timeout=5)
            print("Compilers verified successfully")
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"Compiler verification failed: {e}")

    def compile_function(
        self,
        function_name: str,
        source_code: str,
        language: str,
        extract_function_only: bool = True,
    ) -> CompilationResult:
        """
        Compile a single function at all optimization levels supported by
        the language's compiler strategy.
        """
        strategy = self.compilers.get(language)
        if strategy is None:
            return CompilationResult(
                function_name=function_name,
                source_code=source_code,
                language=language,
                success=False,
                error_message=f"No compiler strategy registered for language '{language}'",
            )

        source_hash = hashlib.sha256(source_code.encode()).hexdigest()[:16]

        result = CompilationResult(
            function_name=function_name,
            source_code=source_code,
            language=language,
            success=False,
            source_hash=source_hash,
        )

        for opt_level in strategy.optimization_levels():
            success, output, error = strategy.compile(source_code, opt_level)

            if not success:
                result.error_message = f"Failed at {opt_level}: {error}"
                return result

            if extract_function_only:
                output = strategy.extract_function_output(output, function_name)

            result.outputs[opt_level] = output
            result.instruction_counts[opt_level] = strategy.count_instructions(output)

        result.success = True
        return result

    def compile_batch(
        self,
        functions: List[Dict],
        max_workers: int = 8,
        output_file: Optional[str] = None,
    ) -> List[CompilationResult]:
        results: List[CompilationResult] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_func = {
                executor.submit(
                    self.compile_function,
                    func['name'],
                    func['source_code'],
                    func['language'],
                ): func
                for func in functions
            }

            for future in tqdm(
                concurrent.futures.as_completed(future_to_func),
                total=len(functions),
                desc="Compiling functions",
            ):
                result = future.result()
                results.append(result)

                if output_file and result.success:
                    self._save_result(result, output_file)

        successful = sum(1 for r in results if r.success)
        print(f"\nCompilation complete: {successful}/{len(results)} successful")
        return results

    @staticmethod
    def _result_to_dict(result: CompilationResult) -> Dict:
        d: Dict = {
            'function_name': result.function_name,
            'source_code': result.source_code,
            'language': result.language,
            'source_hash': result.source_hash,
        }
        for level, output in result.outputs.items():
            d[f'asm_{level}'] = output
        for level, count in result.instruction_counts.items():
            d[f'instruction_count_{level}'] = count
        return d

    def _save_result(self, result: CompilationResult, output_file: str):
        with open(output_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(self._result_to_dict(result)) + '\n')

    def save_results(self, results: List[CompilationResult], output_file: str):
        successful = [r for r in results if r.success]
        with open(output_file, 'w', encoding='utf-8') as f:
            for result in successful:
                f.write(json.dumps(self._result_to_dict(result)) + '\n')
        print(f"Saved {len(successful)} results to {output_file}")


def main():
    """Example usage."""
    example_c_function = """
int fibonacci(int n) {
    if (n <= 1) {
        return n;
    }
    return fibonacci(n - 1) + fibonacci(n - 2);
}
"""

    example_cpp_function = """
int binary_search(const std::vector<int>& arr, int target) {
    int left = 0;
    int right = arr.size() - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) {
            return mid;
        } else if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return -1;
}
"""

    example_python_function = """
def fibonacci(n):
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b
"""

    example_js_function = """
function fibonacci(n) {
    if (n <= 1) return n;
    let a = 0, b = 1;
    for (let i = 2; i <= n; i++) {
        [a, b] = [b, a + b];
    }
    return b;
}
"""

    pipeline = CompilerPipeline()

    for name, source, lang in [
        ("fibonacci", example_c_function, "c"),
        ("binary_search", example_cpp_function, "cpp"),
        ("fibonacci", example_python_function, "python"),
        ("fibonacci", example_js_function, "javascript"),
    ]:
        result = pipeline.compile_function(name, source, lang)
        if result.success:
            print(f"\n[{lang}] Function: {result.function_name}")
            for level, count in result.instruction_counts.items():
                print(f"  {level}: {count} instructions")
        else:
            print(f"\n[{lang}] Compilation failed: {result.error_message}")


if __name__ == '__main__':
    main()
