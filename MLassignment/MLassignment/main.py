"""
Example driver script for training and sampling from TrigramModel.

Usage (from project root):
    python main.py --book data/book.txt --length 80 --seed 42 --unk 1

The script:
- reads the book file,
- trains the trigram model,
- prints a few generated samples.
"""

import argparse
from pathlib import Path
from model import TrigramModel

def read_book(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Book file not found: {path}")
    return path.read_text(encoding="utf-8")

def main(book_path: str, length: int, seed: int, unk_threshold: int, samples: int):
    raw = read_book(Path(book_path))
    model = TrigramModel(unk_threshold=unk_threshold, seed=seed)
    print("Training trigram model...")
    model.fit(raw)
    print("Done. Vocabulary size (approx):", len(model.vocab))

    print("\nGenerated samples:")
    for i in range(samples):
        sample = model.generate(length=length)
        print(f"\nSample {i+1}:\n{sample}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", type=str, default="data/book.txt", help="Path to text file")
    parser.add_argument("--length", type=int, default=60, help="Number of words to generate per sample")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed")
    parser.add_argument("--unk", type=int, default=1, help="UNK threshold (words with freq <= this become <UNK>)")
    parser.add_argument("--samples", type=int, default=3, help="Number of generated samples to print")
    args = parser.parse_args()

    main(args.book, args.length, args.seed, args.unk, args.samples)
