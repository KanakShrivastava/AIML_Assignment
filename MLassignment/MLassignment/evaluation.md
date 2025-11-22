# Evaluation — Trigram Language Model (N=3)

**Goal & approach:**  
I implemented a trigram model from scratch to learn conditional probabilities p(w3 | w1, w2) and generate new text by probabilistic sampling. The implementation is plain Python and emphasizes clarity and reproducibility.

**Data cleaning & tokenization:**  
Text is lowercased and normalized. Sentences are split using punctuation (`.` `?` `!`). Tokenization keeps alphanumeric tokens and apostrophes (so contractions like "don't" remain one token). This reduces noise while preserving useful tokens.

**Padding & sentence boundaries:**  
Each sentence is padded with two `<s>` tokens at the start and a `</s>` token at the end. Padding enables the model to learn distributions for sentence starts and to model the first two words properly.

**Handling unknown words:**  
Training uses a two-pass approach. First, unigram frequencies are counted. Words with frequency <= `unk_threshold` are replaced with `<UNK>` before building trigram counts. This reduces sparsity and produces a bounded vocabulary: common words + special tokens.

**Storage of counts:**  
Trigram counts are stored as nested dictionaries using `defaultdict` and `Counter`: `counts[w1][w2][w3] = count`. This structure supports efficient lookups and straightforward conversion from counts to sampling weights.

**Generation & probabilistic sampling:**  
Given context `(w1,w2)`, candidate next words and their counts are retrieved. Sampling uses `random.choices(candidates, weights=counts)` which respects the relative probabilities derived from counts. If `(w1,w2)` is unseen, the model falls back to a unigram distribution built from training data.

**Design trade-offs & extensions:**  
This model is compact and interpretable. It does not include smoothing (e.g., add-k or Kneser-Ney) or interpolation beyond the unigram fallback; these are natural improvements. The `unk_threshold` is tunable. The code is documented and ready to run on any Project Gutenberg text; larger corpora produce more fluent and varied samples.
