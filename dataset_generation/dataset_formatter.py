"""
Dataset Formatter

Formats compiled output data into instruction fine-tuning format
and uploads to S3 for training.  Supports C, C++, Python, and JavaScript.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import gzip

import boto3
from tqdm import tqdm


@dataclass
class TrainingExample:
    """A single training example for fine-tuning."""
    input_text: str
    output_text: str
    metadata: Dict


LANGUAGE_DISPLAY = {
    'c': 'C',
    'cpp': 'C++',
    'python': 'Python',
    'javascript': 'JavaScript',
}

TARGET_DESCRIPTION = {
    'c': 'x86-64 assembly',
    'cpp': 'x86-64 assembly',
    'python': 'optimized output (Cython assembly or CPython bytecode)',
    'javascript': 'optimized output (WASM text or V8 bytecode)',
}


class DatasetFormatter:
    """Formats compilation results into training datasets."""

    INSTRUCTION_TEMPLATES = {
        'assembly': [
            "Optimize this {language} function to {target}:\n\n{source_code}\n\nCurrent unoptimized output:\n{baseline}\n\nGenerate optimized output:",
            "Given the following {language} code:\n{source_code}\n\nAnd its unoptimized {target}:\n{baseline}\n\nProduce highly optimized output:",
            "Task: Convert this {language} function into optimized {target}.\n\nSource code:\n{source_code}\n\nBaseline (O0):\n{baseline}\n\nOptimized output:",
            "Compile and optimize the following {language} function for {target}:\n\nCode:\n{source_code}\n\nUnoptimized version:\n{baseline}\n\nYour optimized output:",
        ],
    }

    def __init__(
        self,
        s3_bucket: Optional[str] = None,
        s3_prefix: str = "code-optimizer/datasets",
        region: str = "us-west-2",
    ):
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix

        if s3_bucket:
            self.s3_client = boto3.client('s3', region_name=region)
        else:
            self.s3_client = None

    def _get_opt_levels(self, compilation_result: Dict) -> List[str]:
        """Discover which optimization levels are present in a result dict."""
        levels: List[str] = []
        for key in compilation_result:
            if key.startswith('asm_') and compilation_result[key] is not None:
                levels.append(key[4:])
        return levels

    def _create_training_example(
        self,
        compilation_result: Dict,
        optimization_target: str = 'O3',
        template_idx: Optional[int] = None,
    ) -> TrainingExample:
        lang_key = compilation_result['language']
        lang_display = LANGUAGE_DISPLAY.get(lang_key, lang_key)
        target_desc = TARGET_DESCRIPTION.get(lang_key, 'optimized output')

        templates = self.INSTRUCTION_TEMPLATES['assembly']
        if template_idx is None:
            template_idx = random.randint(0, len(templates) - 1)
        template = templates[template_idx]

        baseline_key = 'asm_O0'
        target_key = f'asm_{optimization_target}'

        baseline = compilation_result.get(baseline_key, '')
        target_output = compilation_result.get(target_key, '')

        input_text = template.format(
            language=lang_display,
            target=target_desc,
            source_code=compilation_result['source_code'],
            baseline=baseline,
        )
        output_text = target_output

        baseline_count = compilation_result.get('instruction_count_O0', 0) or 0
        target_count = compilation_result.get(f'instruction_count_{optimization_target}', 0) or 0

        reduction = 0.0
        if baseline_count > 0:
            reduction = (baseline_count - target_count) / baseline_count * 100

        metadata = {
            'function_name': compilation_result['function_name'],
            'language': lang_key,
            'source_hash': compilation_result.get('source_hash', ''),
            'optimization_target': optimization_target,
            'instruction_count_O0': baseline_count,
            'instruction_count_target': target_count,
            'reduction_percentage': reduction,
        }

        return TrainingExample(
            input_text=input_text,
            output_text=output_text,
            metadata=metadata,
        )

    def load_compilation_results(self, input_file: str) -> List[Dict]:
        results = []
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
        return results

    def create_dataset(
        self,
        compilation_results: List[Dict],
        optimization_targets: Optional[List[str]] = None,
        filter_min_reduction: float = 10.0,
        deduplicate: bool = True,
    ) -> List[TrainingExample]:
        print(f"Creating dataset from {len(compilation_results)} compilation results...")

        examples: List[TrainingExample] = []
        seen_hashes: set = set()

        for result in tqdm(compilation_results, desc="Formatting examples"):
            if deduplicate:
                source_hash = result.get('source_hash', '')
                if source_hash in seen_hashes:
                    continue
                seen_hashes.add(source_hash)

            available_levels = self._get_opt_levels(result)
            targets = optimization_targets or (['O3'] if 'O3' in available_levels else available_levels[:1])

            for opt_target in targets:
                if opt_target not in available_levels:
                    continue

                baseline_count = result.get('instruction_count_O0', 0) or 0
                target_count = result.get(f'instruction_count_{opt_target}', 0) or 0

                if baseline_count > 0:
                    reduction = (baseline_count - target_count) / baseline_count * 100
                    if reduction >= filter_min_reduction:
                        example = self._create_training_example(result, opt_target)
                        examples.append(example)

        print(f"Created {len(examples)} training examples")
        return examples

    def split_dataset(
        self,
        examples: List[TrainingExample],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        shuffle: bool = True,
    ) -> Tuple[List[TrainingExample], List[TrainingExample], List[TrainingExample]]:
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"

        if shuffle:
            examples = examples.copy()
            random.shuffle(examples)

        total = len(examples)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)

        train_examples = examples[:train_end]
        val_examples = examples[train_end:val_end]
        test_examples = examples[val_end:]

        print(f"Dataset split: {len(train_examples)} train, "
              f"{len(val_examples)} val, {len(test_examples)} test")

        return train_examples, val_examples, test_examples

    def save_dataset(
        self,
        examples: List[TrainingExample],
        output_file: str,
        format: str = 'jsonl',
        compress: bool = True,
    ):
        if compress and not output_file.endswith('.gz'):
            output_file += '.gz'

        open_fn = gzip.open if compress else open
        mode = 'wt' if compress else 'w'

        with open_fn(output_file, mode, encoding='utf-8') as f:
            if format == 'jsonl':
                for example in tqdm(examples, desc=f"Writing {output_file}"):
                    data = {
                        'input': example.input_text,
                        'output': example.output_text,
                        'metadata': example.metadata,
                    }
                    f.write(json.dumps(data) + '\n')
            elif format == 'json':
                data = [
                    {
                        'input': example.input_text,
                        'output': example.output_text,
                        'metadata': example.metadata,
                    }
                    for example in examples
                ]
                json.dump(data, f, indent=2)

        file_size_mb = Path(output_file).stat().st_size / (1024 * 1024)
        print(f"Saved {len(examples)} examples to {output_file} ({file_size_mb:.2f} MB)")

    def upload_to_s3(self, local_file: str, s3_key: Optional[str] = None):
        if not self.s3_client:
            raise ValueError("S3 client not initialized. Provide s3_bucket in constructor.")

        if s3_key is None:
            s3_key = f"{self.s3_prefix}/{Path(local_file).name}"

        print(f"Uploading {local_file} to s3://{self.s3_bucket}/{s3_key}...")
        self.s3_client.upload_file(local_file, self.s3_bucket, s3_key)
        print(f"Upload complete: s3://{self.s3_bucket}/{s3_key}")

    def generate_statistics(self, examples: List[TrainingExample]) -> Dict:
        if not examples:
            return {}

        reductions = [ex.metadata['reduction_percentage'] for ex in examples]
        input_lengths = [len(ex.input_text) for ex in examples]
        output_lengths = [len(ex.output_text) for ex in examples]

        languages: Dict[str, int] = {}
        for ex in examples:
            lang = ex.metadata['language']
            languages[lang] = languages.get(lang, 0) + 1

        return {
            'total_examples': len(examples),
            'average_reduction_percentage': sum(reductions) / len(reductions),
            'median_reduction_percentage': sorted(reductions)[len(reductions) // 2],
            'max_reduction_percentage': max(reductions),
            'min_reduction_percentage': min(reductions),
            'average_input_length': sum(input_lengths) / len(input_lengths),
            'average_output_length': sum(output_lengths) / len(output_lengths),
            'language_distribution': languages,
        }

    def print_statistics(self, examples: List[TrainingExample]):
        stats = self.generate_statistics(examples)

        print("\n" + "=" * 60)
        print("Dataset Statistics")
        print("=" * 60)
        print(f"Total examples: {stats['total_examples']:,}")
        print(f"\nInstruction Reduction:")
        print(f"  Average: {stats['average_reduction_percentage']:.2f}%")
        print(f"  Median:  {stats['median_reduction_percentage']:.2f}%")
        print(f"  Min:     {stats['min_reduction_percentage']:.2f}%")
        print(f"  Max:     {stats['max_reduction_percentage']:.2f}%")
        print(f"\nText Lengths:")
        print(f"  Average input:  {stats['average_input_length']:,.0f} chars")
        print(f"  Average output: {stats['average_output_length']:,.0f} chars")
        print(f"\nLanguage Distribution:")
        for lang, count in stats['language_distribution'].items():
            pct = count / stats['total_examples'] * 100
            display = LANGUAGE_DISPLAY.get(lang, lang)
            print(f"  {display}: {count:,} ({pct:.1f}%)")
        print("=" * 60 + "\n")


def main():
    """Example usage."""
    formatter = DatasetFormatter(s3_bucket=None, s3_prefix="code-optimizer/datasets")

    example_result = {
        'function_name': 'example_func',
        'source_code': 'int add(int a, int b) { return a + b; }',
        'language': 'c',
        'source_hash': 'abc123',
        'asm_O0': '  push rbp\n  mov rbp, rsp\n  ...',
        'asm_O3': '  lea eax, [rdi+rsi]\n  ret',
        'instruction_count_O0': 10,
        'instruction_count_O3': 2,
    }

    compilation_results = [example_result]

    examples = formatter.create_dataset(
        compilation_results,
        optimization_targets=['O3'],
        filter_min_reduction=0.0,
    )

    train, val, test = formatter.split_dataset(examples)
    formatter.print_statistics(train)

    formatter.save_dataset(train, 'train.jsonl.gz')
    formatter.save_dataset(val, 'val.jsonl.gz')
    formatter.save_dataset(test, 'test.jsonl.gz')

    print("Dataset creation complete!")


if __name__ == '__main__':
    main()
