"""Check that dataset tools can import the public LLM helpers without loading the trainer."""

import subprocess
import sys
from pathlib import Path


def test_public_llm_imports_are_lightweight():
    # Other tests may have already imported PyTorch, so start a fresh Python process.
    code = """
import sys
from orrery.llm import Batch, Example, Models, TrainingSequence, build_training_sequence, load_tokenizer

assert "torch" not in sys.modules
assert "transformers" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)
