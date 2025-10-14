"""
Compiler Pipeline

Compiles C/C++ functions to x86-64 assembly at multiple optimization levels
using LLVM/Clang.
"""

import os
import subprocess
import tempfile
import json
from pathlib import Path
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
import concurrent.futures
from tqdm import tqdm
import hashlib


@dataclass
class CompilationResult:
    """Result of compiling a function at various optimization levels."""
    function_name: str
    source_code: str
    language: str
    success: bool
    error_message: Optional[str] = None
    
    # Assembly at different optimization levels
    asm_O0: Optional[str] = None
    asm_O2: Optional[str] = None
    asm_O3: Optional[str] = None
    asm_Os: Optional[str] = None
    
    # Metadata
    source_hash: Optional[str] = None
    instruction_count_O0: Optional[int] = None
    instruction_count_O2: Optional[int] = None
    instruction_count_O3: Optional[int] = None
    instruction_count_Os: Optional[int] = None


class CompilerPipeline:
    """Compiles functions to assembly using LLVM/Clang."""
    
    # Standard includes for common C/C++ headers
    STANDARD_INCLUDES = """
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
"""
    
    STANDARD_CPP_INCLUDES = """
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <memory>
#include <cstdint>
#include <cmath>
"""
    
    def __init__(
        self,
        clang_path: str = "clang",
        clangpp_path: str = "clang++",
        target_arch: str = "x86-64"
    ):
        """
        Initialize the compiler pipeline.
        
        Args:
            clang_path: Path to clang compiler
            clangpp_path: Path to clang++ compiler
            target_arch: Target architecture (default: x86-64)
        """
        self.clang_path = clang_path
        self.clangpp_path = clangpp_path
        self.target_arch = target_arch
        
        # Verify compilers are available
        self._verify_compilers()
    
    def _verify_compilers(self):
        """Verify that clang/clang++ are available."""
        try:
            subprocess.run(
                [self.clang_path, "--version"],
                capture_output=True,
                check=True,
                timeout=5
            )
            subprocess.run(
                [self.clangpp_path, "--version"],
                capture_output=True,
                check=True,
                timeout=5
            )
            print("Compilers verified successfully")
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"Compiler verification failed: {e}")
    
    def _create_compilation_unit(self, source_code: str, language: str) -> str:
        """
        Create a complete compilation unit from a function.
        
        Args:
            source_code: Function source code
            language: 'c' or 'cpp'
            
        Returns:
            Complete source code with includes
        """
        if language == 'c':
            includes = self.STANDARD_INCLUDES
        else:
            includes = self.STANDARD_CPP_INCLUDES
        
        # Add includes before the function
        return includes + "\n" + source_code
    
    def _compile_to_assembly(
        self,
        source_code: str,
        language: str,
        optimization_level: str,
        timeout: int = 30
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Compile source code to assembly.
        
        Args:
            source_code: Complete source code with includes
            language: 'c' or 'cpp'
            optimization_level: '-O0', '-O2', '-O3', or '-Os'
            timeout: Compilation timeout in seconds
            
        Returns:
            Tuple of (success, assembly_output, error_message)
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create source file
            ext = '.c' if language == 'c' else '.cpp'
            source_file = Path(tmpdir) / f"source{ext}"
            asm_file = Path(tmpdir) / "output.s"
            
            with open(source_file, 'w', encoding='utf-8') as f:
                f.write(source_code)
            
            # Compile command
            compiler = self.clang_path if language == 'c' else self.clangpp_path
            cmd = [
                compiler,
                str(source_file),
                '-S',  # Generate assembly
                optimization_level,
                f'-march={self.target_arch}',
                '-masm=intel',  # Intel syntax (more readable)
                '-o', str(asm_file),
                '-fno-asynchronous-unwind-tables',  # Cleaner assembly
                '-fno-exceptions',  # Simpler assembly for C++
                '-fno-rtti',  # No runtime type info
            ]
            
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout
                )
                
                if result.returncode == 0 and asm_file.exists():
                    with open(asm_file, 'r', encoding='utf-8') as f:
                        assembly = f.read()
                    return True, assembly, None
                else:
                    error_msg = result.stderr or "Unknown compilation error"
                    return False, None, error_msg
                    
            except subprocess.TimeoutExpired:
                return False, None, "Compilation timeout"
            except Exception as e:
                return False, None, str(e)
    
    def _count_instructions(self, assembly: str) -> int:
        """
        Count the number of assembly instructions (rough heuristic).
        
        Args:
            assembly: Assembly code
            
        Returns:
            Number of instructions
        """
        count = 0
        for line in assembly.split('\n'):
            line = line.strip()
            # Skip empty lines, comments, and directives
            if line and not line.startswith('.') and not line.startswith('#') and ':' not in line:
                count += 1
        return count
    
    def _extract_function_assembly(self, assembly: str, function_name: str) -> str:
        """
        Extract just the assembly for the target function.
        
        Args:
            assembly: Full assembly output
            function_name: Name of the function to extract
            
        Returns:
            Assembly code for the function only
        """
        lines = assembly.split('\n')
        function_asm = []
        in_function = False
        
        for line in lines:
            # Look for function label
            if f"{function_name}:" in line or f"_{function_name}:" in line:
                in_function = True
            
            if in_function:
                function_asm.append(line)
                
                # Stop at the next function or end
                if line.strip().startswith('.size') or \
                   (line.strip().endswith(':') and function_name not in line):
                    break
        
        return '\n'.join(function_asm) if function_asm else assembly
    
    def compile_function(
        self,
        function_name: str,
        source_code: str,
        language: str,
        extract_function_only: bool = True
    ) -> CompilationResult:
        """
        Compile a single function at all optimization levels.
        
        Args:
            function_name: Name of the function
            source_code: Function source code
            language: 'c' or 'cpp'
            extract_function_only: Extract only the target function's assembly
            
        Returns:
            CompilationResult object
        """
        # Create complete compilation unit
        full_source = self._create_compilation_unit(source_code, language)
        
        # Calculate source hash for deduplication
        source_hash = hashlib.sha256(source_code.encode()).hexdigest()[:16]
        
        result = CompilationResult(
            function_name=function_name,
            source_code=source_code,
            language=language,
            success=False,
            source_hash=source_hash
        )
        
        # Compile at each optimization level
        opt_levels = ['-O0', '-O2', '-O3', '-Os']
        asm_outputs = {}
        
        for opt_level in opt_levels:
            success, assembly, error = self._compile_to_assembly(
                full_source, language, opt_level
            )
            
            if not success:
                result.error_message = f"Failed at {opt_level}: {error}"
                return result
            
            # Extract just the function if requested
            if extract_function_only:
                assembly = self._extract_function_assembly(assembly, function_name)
            
            asm_outputs[opt_level] = assembly
        
        # Store results
        result.success = True
        result.asm_O0 = asm_outputs['-O0']
        result.asm_O2 = asm_outputs['-O2']
        result.asm_O3 = asm_outputs['-O3']
        result.asm_Os = asm_outputs['-Os']
        
        # Count instructions
        result.instruction_count_O0 = self._count_instructions(result.asm_O0)
        result.instruction_count_O2 = self._count_instructions(result.asm_O2)
        result.instruction_count_O3 = self._count_instructions(result.asm_O3)
        result.instruction_count_Os = self._count_instructions(result.asm_Os)
        
        return result
    
    def compile_batch(
        self,
        functions: List[Dict],
        max_workers: int = 8,
        output_file: Optional[str] = None
    ) -> List[CompilationResult]:
        """
        Compile a batch of functions in parallel.
        
        Args:
            functions: List of function dictionaries with 'name', 'source_code', 'language'
            max_workers: Number of parallel compilation workers
            output_file: Optional output file to save results incrementally
            
        Returns:
            List of CompilationResult objects
        """
        results = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all compilation jobs
            future_to_func = {
                executor.submit(
                    self.compile_function,
                    func['name'],
                    func['source_code'],
                    func['language']
                ): func
                for func in functions
            }
            
            # Process results as they complete
            for future in tqdm(
                concurrent.futures.as_completed(future_to_func),
                total=len(functions),
                desc="Compiling functions"
            ):
                result = future.result()
                results.append(result)
                
                # Save incrementally if output file specified
                if output_file and result.success:
                    self._save_result(result, output_file)
        
        # Print statistics
        successful = sum(1 for r in results if r.success)
        print(f"\nCompilation complete: {successful}/{len(results)} successful")
        
        return results
    
    def _save_result(self, result: CompilationResult, output_file: str):
        """Save a single compilation result to file."""
        result_dict = {
            'function_name': result.function_name,
            'source_code': result.source_code,
            'language': result.language,
            'source_hash': result.source_hash,
            'asm_O0': result.asm_O0,
            'asm_O2': result.asm_O2,
            'asm_O3': result.asm_O3,
            'asm_Os': result.asm_Os,
            'instruction_count_O0': result.instruction_count_O0,
            'instruction_count_O2': result.instruction_count_O2,
            'instruction_count_O3': result.instruction_count_O3,
            'instruction_count_Os': result.instruction_count_Os,
        }
        
        with open(output_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result_dict) + '\n')
    
    def save_results(self, results: List[CompilationResult], output_file: str):
        """
        Save compilation results to a JSONL file.
        
        Args:
            results: List of CompilationResult objects
            output_file: Output filename
        """
        successful_results = [r for r in results if r.success]
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for result in successful_results:
                result_dict = {
                    'function_name': result.function_name,
                    'source_code': result.source_code,
                    'language': result.language,
                    'source_hash': result.source_hash,
                    'asm_O0': result.asm_O0,
                    'asm_O2': result.asm_O2,
                    'asm_O3': result.asm_O3,
                    'asm_Os': result.asm_Os,
                    'instruction_count_O0': result.instruction_count_O0,
                    'instruction_count_O2': result.instruction_count_O2,
                    'instruction_count_O3': result.instruction_count_O3,
                    'instruction_count_Os': result.instruction_count_Os,
                }
                f.write(json.dumps(result_dict) + '\n')
        
        print(f"Saved {len(successful_results)} results to {output_file}")


def main():
    """Example usage."""
    # Example C function
    example_c_function = """
int fibonacci(int n) {
    if (n <= 1) {
        return n;
    }
    return fibonacci(n - 1) + fibonacci(n - 2);
}
"""
    
    # Example C++ function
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
    
    pipeline = CompilerPipeline()
    
    # Compile single function
    result = pipeline.compile_function("fibonacci", example_c_function, "c")
    
    if result.success:
        print(f"Function: {result.function_name}")
        print(f"Instructions O0: {result.instruction_count_O0}")
        print(f"Instructions O3: {result.instruction_count_O3}")
        print(f"Reduction: {result.instruction_count_O0 - result.instruction_count_O3} instructions")
        print("\nO3 Assembly (first 20 lines):")
        print('\n'.join(result.asm_O3.split('\n')[:20]))
    else:
        print(f"Compilation failed: {result.error_message}")


if __name__ == '__main__':
    main()

