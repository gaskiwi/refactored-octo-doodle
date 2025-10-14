"""
Dataset Formatter

Formats compiled assembly data into instruction fine-tuning format
and uploads to S3 for training.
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


class DatasetFormatter:
    """Formats compilation results into training datasets."""
    
    # Instruction templates for variety
    INSTRUCTION_TEMPLATES = [
        "Optimize this {language} function to x86-64 assembly:\n\n{source_code}\n\nCurrent unoptimized assembly:\n{asm_O0}\n\nGenerate optimized assembly:",
        "Given the following {language} code:\n{source_code}\n\nAnd its unoptimized x86-64 assembly:\n{asm_O0}\n\nProduce highly optimized assembly code:",
        "Task: Convert this {language} function into optimized x86-64 assembly.\n\nSource code:\n{source_code}\n\nBaseline assembly (O0):\n{asm_O0}\n\nOptimized assembly:",
        "Compile and optimize the following {language} function for x86-64:\n\nCode:\n{source_code}\n\nUnoptimized version:\n{asm_O0}\n\nYour optimized assembly:",
    ]
    
    def __init__(
        self,
        s3_bucket: Optional[str] = None,
        s3_prefix: str = "code-optimizer/datasets",
        region: str = "us-west-2"
    ):
        """
        Initialize the dataset formatter.
        
        Args:
            s3_bucket: S3 bucket name for uploading datasets
            s3_prefix: S3 prefix/folder for datasets
            region: AWS region
        """
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix
        
        if s3_bucket:
            self.s3_client = boto3.client('s3', region_name=region)
        else:
            self.s3_client = None
    
    def _create_training_example(
        self,
        compilation_result: Dict,
        optimization_target: str = 'O3',
        template_idx: Optional[int] = None
    ) -> TrainingExample:
        """
        Create a training example from a compilation result.
        
        Args:
            compilation_result: Dictionary with compilation results
            optimization_target: Target optimization level ('O2', 'O3', 'Os')
            template_idx: Instruction template index (random if None)
            
        Returns:
            TrainingExample object
        """
        # Select template
        if template_idx is None:
            template_idx = random.randint(0, len(self.INSTRUCTION_TEMPLATES) - 1)
        template = self.INSTRUCTION_TEMPLATES[template_idx]
        
        # Get target assembly
        target_asm = compilation_result[f'asm_{optimization_target}']
        
        # Format input
        input_text = template.format(
            language='C' if compilation_result['language'] == 'c' else 'C++',
            source_code=compilation_result['source_code'],
            asm_O0=compilation_result['asm_O0']
        )
        
        # Output is the optimized assembly
        output_text = target_asm
        
        # Metadata for analysis
        metadata = {
            'function_name': compilation_result['function_name'],
            'language': compilation_result['language'],
            'source_hash': compilation_result['source_hash'],
            'optimization_target': optimization_target,
            'instruction_count_O0': compilation_result['instruction_count_O0'],
            'instruction_count_target': compilation_result[f'instruction_count_{optimization_target}'],
            'reduction_percentage': (
                (compilation_result['instruction_count_O0'] - 
                 compilation_result[f'instruction_count_{optimization_target}']) /
                compilation_result['instruction_count_O0'] * 100
            ) if compilation_result['instruction_count_O0'] > 0 else 0
        }
        
        return TrainingExample(
            input_text=input_text,
            output_text=output_text,
            metadata=metadata
        )
    
    def load_compilation_results(self, input_file: str) -> List[Dict]:
        """
        Load compilation results from JSONL file.
        
        Args:
            input_file: Path to JSONL file with compilation results
            
        Returns:
            List of compilation result dictionaries
        """
        results = []
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
        return results
    
    def create_dataset(
        self,
        compilation_results: List[Dict],
        optimization_targets: List[str] = ['O3'],
        filter_min_reduction: float = 10.0,
        deduplicate: bool = True
    ) -> List[TrainingExample]:
        """
        Create a complete training dataset from compilation results.
        
        Args:
            compilation_results: List of compilation result dictionaries
            optimization_targets: List of optimization levels to target
            filter_min_reduction: Minimum instruction reduction percentage to include
            deduplicate: Remove duplicate source hashes
            
        Returns:
            List of TrainingExample objects
        """
        print(f"Creating dataset from {len(compilation_results)} compilation results...")
        
        examples = []
        seen_hashes = set()
        
        for result in tqdm(compilation_results, desc="Formatting examples"):
            # Deduplicate by source hash
            if deduplicate:
                source_hash = result.get('source_hash', '')
                if source_hash in seen_hashes:
                    continue
                seen_hashes.add(source_hash)
            
            # Create examples for each optimization target
            for opt_target in optimization_targets:
                # Filter by instruction reduction
                inst_O0 = result['instruction_count_O0']
                inst_target = result[f'instruction_count_{opt_target}']
                
                if inst_O0 > 0:
                    reduction = (inst_O0 - inst_target) / inst_O0 * 100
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
        shuffle: bool = True
    ) -> Tuple[List[TrainingExample], List[TrainingExample], List[TrainingExample]]:
        """
        Split dataset into train/val/test sets.
        
        Args:
            examples: List of TrainingExample objects
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
            shuffle: Shuffle before splitting
            
        Returns:
            Tuple of (train_examples, val_examples, test_examples)
        """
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
        compress: bool = True
    ):
        """
        Save dataset to file.
        
        Args:
            examples: List of TrainingExample objects
            output_file: Output filename
            format: Output format ('jsonl' or 'json')
            compress: Gzip compress the output
        """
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
                        'metadata': example.metadata
                    }
                    f.write(json.dumps(data) + '\n')
            elif format == 'json':
                data = [
                    {
                        'input': example.input_text,
                        'output': example.output_text,
                        'metadata': example.metadata
                    }
                    for example in examples
                ]
                json.dump(data, f, indent=2)
        
        file_size_mb = Path(output_file).stat().st_size / (1024 * 1024)
        print(f"Saved {len(examples)} examples to {output_file} ({file_size_mb:.2f} MB)")
    
    def upload_to_s3(self, local_file: str, s3_key: Optional[str] = None):
        """
        Upload dataset file to S3.
        
        Args:
            local_file: Local file path
            s3_key: S3 key (uses filename if None)
        """
        if not self.s3_client:
            raise ValueError("S3 client not initialized. Provide s3_bucket in constructor.")
        
        if s3_key is None:
            s3_key = f"{self.s3_prefix}/{Path(local_file).name}"
        
        print(f"Uploading {local_file} to s3://{self.s3_bucket}/{s3_key}...")
        
        self.s3_client.upload_file(
            local_file,
            self.s3_bucket,
            s3_key
        )
        
        print(f"Upload complete: s3://{self.s3_bucket}/{s3_key}")
    
    def generate_statistics(self, examples: List[TrainingExample]) -> Dict:
        """
        Generate statistics about the dataset.
        
        Args:
            examples: List of TrainingExample objects
            
        Returns:
            Dictionary of statistics
        """
        if not examples:
            return {}
        
        # Collect metrics
        reductions = [ex.metadata['reduction_percentage'] for ex in examples]
        input_lengths = [len(ex.input_text) for ex in examples]
        output_lengths = [len(ex.output_text) for ex in examples]
        
        languages = {}
        for ex in examples:
            lang = ex.metadata['language']
            languages[lang] = languages.get(lang, 0) + 1
        
        stats = {
            'total_examples': len(examples),
            'average_reduction_percentage': sum(reductions) / len(reductions),
            'median_reduction_percentage': sorted(reductions)[len(reductions) // 2],
            'max_reduction_percentage': max(reductions),
            'min_reduction_percentage': min(reductions),
            'average_input_length': sum(input_lengths) / len(input_lengths),
            'average_output_length': sum(output_lengths) / len(output_lengths),
            'language_distribution': languages,
        }
        
        return stats
    
    def print_statistics(self, examples: List[TrainingExample]):
        """Print dataset statistics."""
        stats = self.generate_statistics(examples)
        
        print("\n" + "="*60)
        print("Dataset Statistics")
        print("="*60)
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
            print(f"  {lang}: {count:,} ({pct:.1f}%)")
        print("="*60 + "\n")


def main():
    """Example usage."""
    # Example: Load compiled results and create training dataset
    
    # Initialize formatter
    formatter = DatasetFormatter(
        s3_bucket=None,  # Set to your S3 bucket name
        s3_prefix="code-optimizer/datasets"
    )
    
    # Load compilation results
    # compilation_results = formatter.load_compilation_results("compiled_functions.jsonl")
    
    # For demo, create a minimal example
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
    
    # Create dataset
    examples = formatter.create_dataset(
        compilation_results,
        optimization_targets=['O3'],
        filter_min_reduction=0.0  # No filtering for demo
    )
    
    # Split dataset
    train, val, test = formatter.split_dataset(examples)
    
    # Print statistics
    formatter.print_statistics(train)
    
    # Save datasets
    formatter.save_dataset(train, 'train.jsonl.gz')
    formatter.save_dataset(val, 'val.jsonl.gz')
    formatter.save_dataset(test, 'test.jsonl.gz')
    
    print("Dataset creation complete!")


if __name__ == '__main__':
    main()

