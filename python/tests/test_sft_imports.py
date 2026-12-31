"""Check that dataset tools can import the public SFT helpers without loading the trainer."""

import subprocess
import sys
from pathlib import Path


def test_public_sft_imports_are_lightweight():
    # Other tests may have already imported PyTorch, so start a fresh Python process.
    code = """
import sys
from orrery.sft import Batch, Example, Models, TrainingSequence, build_training_sequence, load_tokenizer

assert "torch" not in sys.modules
assert "transformers" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)
