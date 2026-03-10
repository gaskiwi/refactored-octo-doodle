# Refactor Reference: Expand Input Languages to Python & JavaScript

> Target repo: [gaskiwi/refactored-octo-doodle](https://github.com/gaskiwi/refactored-octo-doodle)
> Current state: C/C++ only, compiled to x86-64 assembly via Clang

---

## 1. Scope & Strategy

**Core challenge:** The existing pipeline assumes compiled languages (C/C++ -> native assembly). Python and JavaScript are interpreted/JIT-compiled, so the "optimization target" changes fundamentally.

**Recommended approach:** Refactor only the modules touched by the new functionality rather than rewriting the whole codebase. Use feature flags to toggle new language support so it can be rolled out and rolled back independently.

### Target representation per language

| Language | Compilation path | Target output |
|----------|-----------------|---------------|
| C/C++ (existing) | Clang -O0 through -O3 | x86-64 assembly |
| Python (new) | Cython -> GCC/Clang, or Nuitka | x86-64 assembly or CPython bytecode (`dis`) |
| JavaScript (new) | V8 `--print-code` / `--print-opt-code`, or emscripten -> WASM | V8 IR / WASM text format |

**Decision needed:** Decide whether the optimization target for Python/JS is native assembly (via transpilation) or language-specific IR (bytecode / V8 turbofan output). This affects every downstream module.

---

## 2. Files to Change (ordered by dependency)

### 2.1 `dataset_generation/code_collector.py`

**What to change:**
- Add file extensions: `.py` for Python, `.js` / `.mjs` / `.ts` for JavaScript
- Add tree-sitter parsers: `tree-sitter-python`, `tree-sitter-javascript`
- Expand `search_repositories()` to query `language:python` and `language:javascript`
- Update `extract_functions_from_file()` node types: Python uses `function_definition`, JS uses `function_declaration` / `arrow_function` / `method_definition`
- Update the `CodeFunction.language` field to accept `'python'` and `'javascript'`

**Gotcha:** Python function extraction must handle decorators and nested defs. JS extraction must handle arrow functions, async functions, and class methods. The tree-sitter node types differ significantly from C/C++.

**Snippet pattern:**

```python
LANGUAGE_CONFIG = {
    'c':    {'extensions': {'.c', '.h'},       'parser': c_parser,    'func_node': 'function_definition'},
    'cpp':  {'extensions': {'.cpp', '.cc', ...}, 'parser': cpp_parser,  'func_node': 'function_definition'},
    'python': {'extensions': {'.py'},          'parser': py_parser,   'func_node': 'function_definition'},
    'javascript': {'extensions': {'.js', '.mjs'}, 'parser': js_parser, 'func_node': 'function_declaration'},
}
```

This replaces the current hardcoded `C_EXTENSIONS` / `CPP_EXTENSIONS` with a registry so adding future languages is a config change, not a code change.

### 2.2 `dataset_generation/compiler_pipeline.py`

**What to change:**
- Abstract `_compile_to_assembly()` into a strategy per language
- For Python: compile via Cython (`cython -3 --embed file.py && gcc -O3 ...`) or Nuitka, or disassemble with `dis.dis()` for bytecode
- For JavaScript: use `node --print-bytecode` or compile via emscripten for WASM output
- `STANDARD_INCLUDES` / `STANDARD_CPP_INCLUDES` have no equivalent for Python/JS -- guard these behind language checks
- Optimization levels differ: Python has no `-O3`; use `python -O` vs unoptimized bytecode, or Cython `-O0` vs `-O3` for the transpiled C

**Gotcha:** The current `_extract_function_assembly()` relies on C-style function labels in assembly output. Python/JS compiled output won't have clean labels. You'll need language-specific extraction or skip extraction and use the full output.

**Implementation pattern:**

```python
class CompilerStrategy:
    def compile(self, source: str, opt_level: str) -> Tuple[bool, Optional[str], Optional[str]]:
        raise NotImplementedError

class ClangCompiler(CompilerStrategy): ...   # existing logic
class CythonCompiler(CompilerStrategy): ...  # new
class EmscriptenCompiler(CompilerStrategy): ... # new

COMPILERS = {'c': ClangCompiler, 'cpp': ClangCompiler, 'python': CythonCompiler, 'javascript': EmscriptenCompiler}
```

### 2.3 `dataset_generation/dataset_formatter.py`

**What to change:**
- Update `INSTRUCTION_TEMPLATES` to be language-aware (currently hardcodes "x86-64 assembly")
- Update `_create_training_example()` language mapping: currently maps `'c'` -> `'C'` and defaults to `'C++'`; add Python and JavaScript
- Instruction reduction metrics may not apply to bytecode -- add conditional metric handling

### 2.4 `inference/api_server.py`

**What to change:**
- `OptimizeRequest.language` validation: currently accepts `'c'` or `'cpp'`; expand to `'python'` and `'javascript'`
- `OptimizeRequest.target_arch`: may need to accept `'bytecode'` or `'wasm'` in addition to `'x86-64'`
- Update prompt template in `/optimize` endpoint to match the new instruction templates
- Route to the correct compiler strategy based on language

### 2.5 `evaluation/metrics.py`

**What to change:**
- Assembly analysis methods (`count_instructions`, `analyze_register_usage`, `count_branches`, `count_memory_accesses`) are all x86-64-specific
- Add evaluator variants for bytecode instruction counting (Python `dis`) and WASM instruction counting
- Semantic equivalence testing needs language-specific runners (Python subprocess, Node subprocess)

### 2.6 `training/config.yaml`

**What to change:**
- Dataset paths may need per-language splits or a combined multi-language dataset
- Consider whether to fine-tune one model for all languages or separate models
- `max_seq_length` may need increasing -- Python source + bytecode can be verbose

### 2.7 `requirements.txt`

**New dependencies:**
- `tree-sitter-python`
- `tree-sitter-javascript`
- `cython` (if using Cython path)
- `nuitka` (if using Nuitka path)

---

## 3. Key Gotchas

1. **"Optimization" means different things per language.** For C/C++ it's instruction count reduction. For Python bytecode, it might be fewer frame operations. For JS, it might be whether V8 produces optimized (Turbofan) vs unoptimized (Ignition) code. Define the optimization metric per language before writing code.

2. **Tree-sitter node types vary wildly.** Don't assume `function_definition` is universal. Python uses it, but JS has `function_declaration`, `arrow_function`, `method_definition`, and `generator_function`. Build a per-language list.

3. **Large refactors are harder to debug and rollback.** Refactor one language at a time (Python first, then JS). Get the full pipeline working end-to-end for Python before starting JavaScript.

4. **Feature flags.** Gate new language support behind a config flag so you can deploy without activating it:

```yaml
languages:
  c: { enabled: true }
  cpp: { enabled: true }
  python: { enabled: true, compiler: "cython" }
  javascript: { enabled: false, compiler: "emscripten" }
```

5. **The API contract changes.** Adding new languages changes valid values for `language` and potentially the response shape (e.g., `gcc_o3_assembly` makes no sense for Python). Use a response envelope that's language-aware.

6. **Test often.** Add integration tests per language early. The existing `evaluation/test_suite.py` should be extended with Python/JS fixtures before the refactor proceeds.

7. **Compilation environment.** C/C++ needs Clang. Python compilation needs Cython + GCC or Nuitka. JS compilation needs Node.js or emscripten. The `scripts/setup.sh` and `inference/Dockerfile` must be updated to install these toolchains.

---

## 4. Recommended Execution Order

1. **Add tree-sitter parsers and extend `code_collector.py`** -- lowest risk, no behavior change to existing flow
2. **Abstract `compiler_pipeline.py` into strategies** -- refactor existing C/C++ into `ClangCompiler` first, verify nothing breaks, then add new strategies
3. **Add Python compilation path** -- get one new language working end-to-end
4. **Update `dataset_formatter.py` templates** -- adjust for multi-language
5. **Update `api_server.py`** -- expand accepted languages and routing
6. **Extend evaluation metrics** -- add language-specific evaluators
7. **Add JavaScript compilation path** -- second new language
8. **Update config, Dockerfile, setup scripts** -- infrastructure last, once the code works

---

## 5. Testing Checklist

- [ ] Tree-sitter correctly extracts Python functions (including decorated, async, nested)
- [ ] Tree-sitter correctly extracts JS functions (declarations, arrows, methods, async)
- [ ] Python functions compile through Cython/Nuitka to assembly or bytecode
- [ ] JS functions compile through Node/emscripten to target representation
- [ ] Dataset formatter produces valid training examples for all languages
- [ ] API accepts and correctly processes Python and JS requests
- [ ] Evaluation metrics produce meaningful scores for non-C/C++ targets
- [ ] Existing C/C++ pipeline is completely unaffected (regression test)
- [ ] Docker image builds with all new toolchain dependencies
