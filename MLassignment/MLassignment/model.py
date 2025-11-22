"""
Trigram language model (N=3) implemented from scratch.

Features:
- Text cleaning and sentence splitting
- Two-pass training to replace rare words with <UNK>
- Padding sentences with two <s> start tokens and one </s> end token
- Nested counts: counts[w1][w2][w3] = integer
- Probabilistic sampling from counts -> probabilities using random.choices
- Unigram fallback when (w1,w2) context is unseen
- Simple, readable API: fit(raw_text), generate(length, start_words=None)
"""

import re
import random
from collections import defaultdict, Counter
from typing import List, Tuple, Optional

START = "<s>"
END = "</s>"
UNK = "<UNK>"

class TrigramModel:
    def __init__(self, unk_threshold: int = 1, seed: Optional[int] = None):
        """
        unk_threshold: words with frequency <= unk_threshold become <UNK>
        seed: optional random seed for reproducible generation
        """
        self.unk_threshold = unk_threshold
        self.seed = seed
        if seed is not None:
            random.seed(seed)

        # nested counts: counts[w1][w2] is a Counter mapping w3 -> count
        self.counts = defaultdict(lambda: defaultdict(Counter))
        self.unigram_counts = Counter()
        self.vocab = set()
        self.unigram_dist = Counter()  # unigram distribution used as fallback

    # -------------------------
    # Cleaning & tokenization
    # -------------------------
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Lowercase, normalize whitespace, remove undesirable chars but keep sentence punctuation (.?!)
        so we can split sentences.
        """
        text = text.lower()
        # keep letters, numbers, basic punctuation . ? ! and apostrophes for contractions
        text = re.sub(r"[^a-z0-9\.\?\!\'\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        """
        Simple sentence splitter using punctuation . ? !
        Keeps things compact; smaller corpora may require better splitting but this suffices.
        """
        sentences = re.split(r'(?<=[\.\?\!])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    @staticmethod
    def tokenize(sentence: str) -> List[str]:
        """
        Extracts word tokens, keeping contractions like don't as single tokens.
        """
        tokens = re.findall(r"\b[a-z0-9']+\b", sentence)
        return tokens

    # -------------------------
    # Training
    # -------------------------
    def fit(self, raw_text: str):
        """
        Fit model on raw text:
        1) clean and split sentences
        2) first pass: count unigrams
        3) determine vocabulary (apply unk_threshold)
        4) second pass: replace rare words with <UNK>, pad sentences, build trigram counts
        5) build unigram distribution for fallback sampling
        """
        cleaned = self.clean_text(raw_text)
        sentences = self.split_sentences(cleaned)

        # 1st pass: count unigrams and collect tokenized sentences
        tokenized_sentences = []
        unigram_counter = Counter()
        for s in sentences:
            toks = self.tokenize(s)
            if not toks:
                continue
            tokenized_sentences.append(toks)
            unigram_counter.update(toks)

        self.unigram_counts = unigram_counter

        # Determine vocabulary: keep words with count > unk_threshold
        self.vocab = set(w for w, c in unigram_counter.items() if c > self.unk_threshold)
        # Always keep special tokens
        self.vocab.update({START, END, UNK})

        # 2nd pass: replace rare words with UNK and build trigram counts with padding
        for toks in tokenized_sentences:
            toks = [w if w in self.vocab else UNK for w in toks]
            padded = [START, START] + toks + [END]
            for i in range(len(padded) - 2):
                w1, w2, w3 = padded[i], padded[i+1], padded[i+2]
                self.counts[w1][w2][w3] += 1

        # Build unigram distribution for fallback: include UNK bucket with counts of rare words
        unk_count = sum(c for w, c in unigram_counter.items() if w not in self.vocab and w not in {START, END})
        self.unigram_dist = Counter({w: unigram_counter[w] for w in self.vocab if w not in {START, END}})
        if unk_count > 0:
            self.unigram_dist[UNK] += unk_count

        # If unigram_dist is empty (very small corpora), fall back to counts observed in trigrams
        if not self.unigram_dist:
            fallback = Counter()
            for w1 in self.counts:
                for w2 in self.counts[w1]:
                    fallback.update(self.counts[w1][w2])
            self.unigram_dist = fallback

    # -------------------------
    # Utilities
    # -------------------------
    def next_word_distribution(self, w1: str, w2: str) -> Tuple[List[str], List[int]]:
        """
        Return candidate words and weights for p(w3 | w1, w2).
        If (w1,w2) unseen, return unigram fallback.
        """
        if w1 in self.counts and w2 in self.counts[w1]:
            counter = self.counts[w1][w2]
            words = list(counter.keys())
            weights = [counter[w] for w in words]
            return words, weights

        # fallback to unigram distribution
        words = list(self.unigram_dist.keys())
        weights = [self.unigram_dist[w] for w in words]
        return words, weights

    # -------------------------
    # Generation
    # -------------------------
    def generate(self, length: int = 50, start_words: Optional[Tuple[str, str]] = None) -> str:
        """
        Generate up to `length` tokens (excluding START tokens). Sampling is probabilistic.
        - If start_words is None, start from (START, START).
        - start_words are mapped to UNK if they are not in vocab.
        - Generation stops early if END token is sampled.
        """
        if start_words:
            w1, w2 = start_words
            w1 = w1 if w1 in self.vocab else UNK
            w2 = w2 if w2 in self.vocab else UNK
        else:
            w1, w2 = START, START

        output = []
        for _ in range(length):
            candidates, weights = self.next_word_distribution(w1, w2)
            if not candidates:
                break
            # probabilistic sampling (weights are counts -> proportional probability)
            choice = random.choices(candidates, weights=weights, k=1)[0]
            if choice == END:
                break
            output.append(choice)
            w1, w2 = w2, choice

        return " ".join(output)

    # -------------------------
    # Optional helpers for debugging / inspection
    # -------------------------
    def top_continuations(self, w1: str, w2: str, top_k: int = 10) -> List[Tuple[str, int]]:
        """
        Return top_k (word, count) continuations for context (w1,w2).
        """
        if w1 in self.counts and w2 in self.counts[w1]:
            return self.counts[w1][w2].most_common(top_k)
        return []
