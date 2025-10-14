"""
GitHub Code Collector

Scrapes high-quality C/C++ repositories from GitHub and extracts individual functions
for training data generation.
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


@dataclass
class CodeFunction:
    """Represents an extracted function with metadata."""
    name: str
    source_code: str
    language: str  # 'c' or 'cpp'
    file_path: str
    repo_name: str
    repo_stars: int
    line_start: int
    line_end: int


class GitHubCodeCollector:
    """Collects C/C++ functions from high-quality GitHub repositories."""
    
    # Target topics for performance-critical code
    TARGET_TOPICS = [
        'algorithms',
        'data-structures',
        'computer-graphics',
        'game-engine',
        'database',
        'compiler',
        'operating-system',
        'embedded',
        'numerical-computing',
        'scientific-computing',
        'high-performance-computing',
    ]
    
    # File extensions to process
    C_EXTENSIONS = {'.c', '.h'}
    CPP_EXTENSIONS = {'.cpp', '.cc', '.cxx', '.hpp', '.hh', '.hxx'}
    
    def __init__(self, github_token: str, output_dir: str = "./collected_code"):
        """
        Initialize the collector.
        
        Args:
            github_token: GitHub personal access token
            output_dir: Directory to save collected functions
        """
        self.github = Github(github_token)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize tree-sitter parsers
        self.c_language = Language(tsc.language())
        self.cpp_language = Language(tscpp.language())
        
        self.c_parser = Parser(self.c_language)
        self.cpp_parser = Parser(self.cpp_language)
        
        # Track processed repositories to avoid duplicates
        self.processed_repos: Set[str] = set()
        
    def search_repositories(
        self, 
        min_stars: int = 1000,
        max_repos: int = 100,
        topics: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        Search for high-quality C/C++ repositories.
        
        Args:
            min_stars: Minimum number of stars
            max_repos: Maximum number of repositories to fetch
            topics: List of topics to search for (uses TARGET_TOPICS if None)
            
        Returns:
            List of repository metadata dictionaries
        """
        repos = []
        topics = topics or self.TARGET_TOPICS
        
        for topic in topics:
            print(f"Searching repositories with topic: {topic}")
            
            # Search for C repositories
            query = f"language:c topic:{topic} stars:>={min_stars}"
            try:
                c_repos = self.github.search_repositories(query=query, sort='stars')
                for repo in c_repos[:max_repos // len(topics)]:
                    if repo.full_name not in self.processed_repos:
                        repos.append({
                            'name': repo.full_name,
                            'stars': repo.stargazers_count,
                            'language': 'c',
                            'url': repo.clone_url,
                            'default_branch': repo.default_branch
                        })
                        self.processed_repos.add(repo.full_name)
            except GithubException as e:
                print(f"Error searching C repos for {topic}: {e}")
            
            # Search for C++ repositories
            query = f"language:cpp topic:{topic} stars:>={min_stars}"
            try:
                cpp_repos = self.github.search_repositories(query=query, sort='stars')
                for repo in cpp_repos[:max_repos // len(topics)]:
                    if repo.full_name not in self.processed_repos:
                        repos.append({
                            'name': repo.full_name,
                            'stars': repo.stargazers_count,
                            'language': 'cpp',
                            'url': repo.clone_url,
                            'default_branch': repo.default_branch
                        })
                        self.processed_repos.add(repo.full_name)
            except GithubException as e:
                print(f"Error searching C++ repos for {topic}: {e}")
            
            # Rate limiting
            time.sleep(2)
            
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
        repo_stars: int
    ) -> List[CodeFunction]:
        """
        Extract functions from a source file using tree-sitter.
        
        Args:
            file_content: File content as bytes
            language: 'c' or 'cpp'
            file_path: Path to the file in the repository
            repo_name: Repository name
            repo_stars: Number of stars
            
        Returns:
            List of extracted CodeFunction objects
        """
        parser = self.c_parser if language == 'c' else self.cpp_parser
        tree = parser.parse(file_content)
        
        functions = []
        
        def traverse(node):
            """Recursively traverse the syntax tree to find function definitions."""
            if node.type == 'function_definition':
                # Extract function name
                declarator = None
                for child in node.children:
                    if child.type == 'function_declarator':
                        declarator = child
                        break
                
                if declarator:
                    # Get the identifier (function name)
                    identifier = None
                    for child in declarator.children:
                        if child.type == 'identifier':
                            identifier = child.text.decode('utf-8')
                            break
                    
                    if identifier:
                        # Extract the full function source code
                        source_code = node.text.decode('utf-8')
                        
                        # Filter out very short or very long functions
                        line_count = source_code.count('\n')
                        if 5 <= line_count <= 200:  # Reasonable function size
                            functions.append(CodeFunction(
                                name=identifier,
                                source_code=source_code,
                                language=language,
                                file_path=file_path,
                                repo_name=repo_name,
                                repo_stars=repo_stars,
                                line_start=node.start_point[0],
                                line_end=node.end_point[0]
                            ))
            
            # Recursively process children
            for child in node.children:
                traverse(child)
        
        traverse(tree.root_node)
        return functions
    
    def collect_from_repository(
        self, 
        repo_name: str,
        max_files: int = 100,
        max_functions: int = 500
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
            
            all_functions = []
            files_processed = 0
            
            # Get repository contents
            contents = repo.get_contents("")
            
            while contents and files_processed < max_files and len(all_functions) < max_functions:
                file_content = contents.pop(0)
                
                if file_content.type == "dir":
                    # Add directory contents to queue
                    try:
                        contents.extend(repo.get_contents(file_content.path))
                    except GithubException:
                        continue
                else:
                    # Process file if it's C/C++
                    file_path = file_content.path
                    ext = Path(file_path).suffix
                    
                    if ext in self.C_EXTENSIONS:
                        language = 'c'
                    elif ext in self.CPP_EXTENSIONS:
                        language = 'cpp'
                    else:
                        continue
                    
                    # Download and parse file
                    try:
                        file_data = repo.get_contents(file_path)
                        if file_data.size > 1_000_000:  # Skip very large files (>1MB)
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
                
                # Rate limiting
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
                    'line_end': func.line_end
                }
                f.write(json.dumps(json_obj) + '\n')
        
        print(f"Saved {len(functions)} functions to {output_path}")
    
    def collect_dataset(
        self,
        target_functions: int = 100000,
        min_stars: int = 1000,
        max_repos: int = 200
    ):
        """
        Main method to collect a complete dataset.
        
        Args:
            target_functions: Target number of functions to collect
            min_stars: Minimum repository stars
            max_repos: Maximum repositories to process
        """
        print(f"Starting dataset collection (target: {target_functions} functions)")
        
        # Search for repositories
        repos = self.search_repositories(min_stars=min_stars, max_repos=max_repos)
        
        total_functions = 0
        for repo_info in repos:
            if total_functions >= target_functions:
                break
            
            functions = self.collect_from_repository(
                repo_info['name'],
                max_files=100,
                max_functions=1000
            )
            
            if functions:
                self.save_functions(functions)
                total_functions += len(functions)
                print(f"Progress: {total_functions}/{target_functions} functions collected")
            
            # Rate limiting between repositories
            time.sleep(5)
        
        print(f"Dataset collection complete! Collected {total_functions} functions")


def main():
    """Example usage."""
    # Get GitHub token from environment
    github_token = os.environ.get('GITHUB_TOKEN')
    if not github_token:
        print("ERROR: Please set GITHUB_TOKEN environment variable")
        return
    
    collector = GitHubCodeCollector(
        github_token=github_token,
        output_dir="./collected_code"
    )
    
    # Collect dataset
    collector.collect_dataset(
        target_functions=100000,
        min_stars=1000,
        max_repos=200
    )


if __name__ == '__main__':
    main()

