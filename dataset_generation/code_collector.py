"""
GitHub Code Collector

Scrapes high-quality repositories from GitHub and extracts individual functions
for training data generation. Supports C, C++, Python, and JavaScript.
"""

import os
import re
import time
from pathlib import Path
from typing import List, Dict, Optional, Set
from dataclasses import dataclass
import json

from github import Github, GithubException
from tree_sitter import Language, Parser
import tree_sitter_c as tsc
import tree_sitter_cpp as tscpp
import tree_sitter_python as tspy
import tree_sitter_javascript as tsjs


@dataclass
class CodeFunction:
    """Represents an extracted function with metadata."""
    name: str
    source_code: str
    language: str  # 'c', 'cpp', 'python', or 'javascript'
    file_path: str
    repo_name: str
    repo_stars: int
    line_start: int
    line_end: int


LANGUAGE_CONFIG = {
    'c': {
        'extensions': {'.c', '.h'},
        'ts_module': tsc,
        'func_nodes': ['function_definition'],
        'github_language': 'c',
        'topics': [
            'algorithms', 'data-structures', 'computer-graphics',
            'game-engine', 'database', 'compiler', 'operating-system',
            'embedded', 'numerical-computing', 'scientific-computing',
            'high-performance-computing',
        ],
    },
    'cpp': {
        'extensions': {'.cpp', '.cc', '.cxx', '.hpp', '.hh', '.hxx'},
        'ts_module': tscpp,
        'func_nodes': ['function_definition'],
        'github_language': 'cpp',
        'topics': [
            'algorithms', 'data-structures', 'computer-graphics',
            'game-engine', 'database', 'compiler', 'operating-system',
            'embedded', 'numerical-computing', 'scientific-computing',
            'high-performance-computing',
        ],
    },
    'python': {
        'extensions': {'.py'},
        'ts_module': tspy,
        'func_nodes': ['function_definition'],
        'github_language': 'python',
        'topics': [
            'machine-learning', 'data-science', 'web-framework',
            'algorithms', 'scientific-computing', 'deep-learning',
            'natural-language-processing', 'computer-vision',
            'automation', 'numerical-computing',
        ],
    },
    'javascript': {
        'extensions': {'.js', '.mjs'},
        'ts_module': tsjs,
        'func_nodes': ['function_declaration', 'arrow_function', 'method_definition'],
        'github_language': 'javascript',
        'topics': [
            'web-framework', 'algorithms', 'data-structures',
            'nodejs', 'runtime', 'compiler', 'bundler',
            'graphics', 'game-engine', 'performance',
        ],
    },
}

# Precompute a mapping from file extension to language key
_EXT_TO_LANG: Dict[str, str] = {}
for _lang, _cfg in LANGUAGE_CONFIG.items():
    for _ext in _cfg['extensions']:
        _EXT_TO_LANG[_ext] = _lang


def _extract_function_name(node, language: str) -> Optional[str]:
    """
    Extract the function name from a tree-sitter node, handling
    language-specific AST shapes.
    """
    if language in ('c', 'cpp'):
        for child in node.children:
            if child.type == 'function_declarator':
                for sub in child.children:
                    if sub.type == 'identifier':
                        return sub.text.decode('utf-8')
        return None

    if language == 'python':
        for child in node.children:
            if child.type == 'identifier':
                return child.text.decode('utf-8')
        return None

    if language == 'javascript':
        if node.type == 'function_declaration':
            for child in node.children:
                if child.type == 'identifier':
                    return child.text.decode('utf-8')
            return None
        if node.type == 'method_definition':
            for child in node.children:
                if child.type == 'property_identifier':
                    return child.text.decode('utf-8')
            return None
        if node.type == 'arrow_function':
            # Arrow functions are typically assigned: const foo = () => ...
            # The name lives in the parent variable_declarator, not in the
            # arrow_function node itself, so we look at the parent.
            parent = node.parent
            if parent and parent.type == 'variable_declarator':
                for child in parent.children:
                    if child.type == 'identifier':
                        return child.text.decode('utf-8')
            return None

    return None


class GitHubCodeCollector:
    """Collects functions from high-quality GitHub repositories."""

    def __init__(
        self,
        github_token: str,
        output_dir: str = "./collected_code",
        languages: Optional[List[str]] = None,
    ):
        """
        Initialize the collector.

        Args:
            github_token: GitHub personal access token
            output_dir: Directory to save collected functions
            languages: List of language keys to collect (default: all)
        """
        self.github = Github(github_token)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.active_languages = languages or list(LANGUAGE_CONFIG.keys())

        self.parsers: Dict[str, Parser] = {}
        for lang_key in self.active_languages:
            cfg = LANGUAGE_CONFIG[lang_key]
            ts_lang = Language(cfg['ts_module'].language())
            self.parsers[lang_key] = Parser(ts_lang)

        self.processed_repos: Set[str] = set()

    def search_repositories(
        self,
        min_stars: int = 1000,
        max_repos: int = 100,
        topics: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Search for high-quality repositories across all active languages.

        Args:
            min_stars: Minimum number of stars
            max_repos: Maximum number of repositories to fetch
            topics: List of topics to search for (uses per-language defaults if None)

        Returns:
            List of repository metadata dictionaries
        """
        repos: List[Dict] = []

        for lang_key in self.active_languages:
            cfg = LANGUAGE_CONFIG[lang_key]
            lang_topics = topics or cfg['topics']
            gh_lang = cfg['github_language']

            for topic in lang_topics:
                print(f"Searching {lang_key} repositories with topic: {topic}")

                query = f"language:{gh_lang} topic:{topic} stars:>={min_stars}"
                try:
                    found = self.github.search_repositories(query=query, sort='stars')
                    per_topic_limit = max(1, max_repos // (len(lang_topics) * len(self.active_languages)))
                    for repo in found[:per_topic_limit]:
                        if repo.full_name not in self.processed_repos:
                            repos.append({
                                'name': repo.full_name,
                                'stars': repo.stargazers_count,
                                'language': lang_key,
                                'url': repo.clone_url,
                                'default_branch': repo.default_branch,
                            })
                            self.processed_repos.add(repo.full_name)
                except GithubException as e:
                    print(f"Error searching {lang_key} repos for {topic}: {e}")

                time.sleep(2)

                if len(repos) >= max_repos:
                    break

            if len(repos) >= max_repos:
                break

        print(f"Found {len(repos)} repositories")
        return repos[:max_repos]

    def extract_functions_from_file(
        self,
        file_content: bytes,
        language: str,
        file_path: str,
        repo_name: str,
        repo_stars: int,
    ) -> List[CodeFunction]:
        """
        Extract functions from a source file using tree-sitter.

        Args:
            file_content: File content as bytes
            language: Language key ('c', 'cpp', 'python', 'javascript')
            file_path: Path to the file in the repository
            repo_name: Repository name
            repo_stars: Number of stars

        Returns:
            List of extracted CodeFunction objects
        """
        parser = self.parsers[language]
        tree = parser.parse(file_content)
        cfg = LANGUAGE_CONFIG[language]
        target_node_types = set(cfg['func_nodes'])

        functions: List[CodeFunction] = []

        def traverse(node):
            if node.type in target_node_types:
                identifier = _extract_function_name(node, language)
                if identifier:
                    source_code = node.text.decode('utf-8')
                    line_count = source_code.count('\n')
                    if 5 <= line_count <= 200:
                        functions.append(CodeFunction(
                            name=identifier,
                            source_code=source_code,
                            language=language,
                            file_path=file_path,
                            repo_name=repo_name,
                            repo_stars=repo_stars,
                            line_start=node.start_point[0],
                            line_end=node.end_point[0],
                        ))

            for child in node.children:
                traverse(child)

        traverse(tree.root_node)
        return functions

    def collect_from_repository(
        self,
        repo_name: str,
        max_files: int = 100,
        max_functions: int = 500,
    ) -> List[CodeFunction]:
        """
        Collect functions from a single repository.

        Args:
            repo_name: Repository name (e.g., 'torvalds/linux')
            max_files: Maximum number of files to process
            max_functions: Maximum number of functions to extract

        Returns:
            List of CodeFunction objects
        """
        print(f"Processing repository: {repo_name}")

        try:
            repo = self.github.get_repo(repo_name)
            repo_stars = repo.stargazers_count

            all_functions: List[CodeFunction] = []
            files_processed = 0

            contents = repo.get_contents("")

            while contents and files_processed < max_files and len(all_functions) < max_functions:
                file_content = contents.pop(0)

                if file_content.type == "dir":
                    try:
                        contents.extend(repo.get_contents(file_content.path))
                    except GithubException:
                        continue
                else:
                    file_path = file_content.path
                    ext = Path(file_path).suffix

                    language = _EXT_TO_LANG.get(ext)
                    if language is None or language not in self.active_languages:
                        continue

                    try:
                        file_data = repo.get_contents(file_path)
                        if file_data.size > 1_000_000:
                            continue

                        file_bytes = file_data.decoded_content
                        functions = self.extract_functions_from_file(
                            file_bytes, language, file_path, repo_name, repo_stars
                        )

                        all_functions.extend(functions)
                        files_processed += 1

                        if files_processed % 10 == 0:
                            print(f"  Processed {files_processed} files, found {len(all_functions)} functions")

                    except Exception as e:
                        print(f"  Error processing {file_path}: {e}")
                        continue

                time.sleep(0.5)

            print(f"  Total functions collected: {len(all_functions)}")
            return all_functions[:max_functions]

        except GithubException as e:
            print(f"Error accessing repository {repo_name}: {e}")
            return []

    def save_functions(self, functions: List[CodeFunction], output_file: str = "functions.jsonl"):
        """
        Save collected functions to a JSONL file.

        Args:
            functions: List of CodeFunction objects
            output_file: Output filename
        """
        output_path = self.output_dir / output_file

        with open(output_path, 'a', encoding='utf-8') as f:
            for func in functions:
                json_obj = {
                    'name': func.name,
                    'source_code': func.source_code,
                    'language': func.language,
                    'file_path': func.file_path,
                    'repo_name': func.repo_name,
                    'repo_stars': func.repo_stars,
                    'line_start': func.line_start,
                    'line_end': func.line_end,
                }
                f.write(json.dumps(json_obj) + '\n')

        print(f"Saved {len(functions)} functions to {output_path}")

    def collect_dataset(
        self,
        target_functions: int = 100000,
        min_stars: int = 1000,
        max_repos: int = 200,
    ):
        """
        Main method to collect a complete dataset.

        Args:
            target_functions: Target number of functions to collect
            min_stars: Minimum repository stars
            max_repos: Maximum repositories to process
        """
        print(f"Starting dataset collection (target: {target_functions} functions)")

        repos = self.search_repositories(min_stars=min_stars, max_repos=max_repos)

        total_functions = 0
        for repo_info in repos:
            if total_functions >= target_functions:
                break

            functions = self.collect_from_repository(
                repo_info['name'],
                max_files=100,
                max_functions=1000,
            )

            if functions:
                self.save_functions(functions)
                total_functions += len(functions)
                print(f"Progress: {total_functions}/{target_functions} functions collected")

            time.sleep(5)

        print(f"Dataset collection complete! Collected {total_functions} functions")


def main():
    """Example usage."""
    github_token = os.environ.get('GITHUB_TOKEN')
    if not github_token:
        print("ERROR: Please set GITHUB_TOKEN environment variable")
        return

    collector = GitHubCodeCollector(
        github_token=github_token,
        output_dir="./collected_code",
    )

    collector.collect_dataset(
        target_functions=100000,
        min_stars=1000,
        max_repos=200,
    )


if __name__ == '__main__':
    main()
