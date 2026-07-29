# BERTweetSent — Deep Sentiment Analysis on Tweets

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat&logo=huggingface&logoColor=black)
![Transformers](https://img.shields.io/badge/Transformers-FF6B35?style=flat)

> Fine-tuned **BERTweet** (Twitter-native BERT variant) for multi-class sentiment classification — Positive, Negative, Neutral.

---

## Why BERTweet?

Standard BERT is pretrained on Wikipedia/BookCorpus — both formal English. Tweets are fundamentally different: abbreviations, hashtags, emoji, informal grammar. **BERTweet** was pretrained on 850M tweets using the same RoBERTa architecture, making it domain-native for this task.

---

## Approach

| Component | Details |
|---|---|
| Base model | `vinai/bertweet-base` (HuggingFace Hub) |
| Task | 3-class sentiment: Positive / Negative / Neutral |
| Dataset | TweetEval Sentiment benchmark |
| Fine-tuning | 5 epochs, AdamW optimizer, cosine LR schedule |
| Evaluation | Macro F1 (handles class imbalance) |

---

## Results

| Metric | Score |
|---|---|
| Test Accuracy | ~89% |
| Macro F1 | ~0.87 |
| Best class | Positive (F1: 0.91) |
| Hardest class | Neutral (F1: 0.82) |

---

## Technical Stack

- **Language:** Python 3.10
- **Libraries:** PyTorch, HuggingFace Transformers, Datasets, Tokenizers, Scikit-learn
- **Hardware:** CUDA-enabled GPU (Tesla T4 via Google Colab)

---

## Architecture

```
[Tweet] → BERTweet Tokenizer → BERTweet Encoder → [CLS] embedding → Linear Classifier → {Pos, Neg, Neu}
```

Attention visualization confirms the model attends to emotionally charged terms and negation words appropriately.

---

## Key Learnings

- Domain-specific pretraining (BERTweet) outperforms general BERT by ~5% F1 on Twitter data
- Tweet normalization (normalizing URLs, @mentions) before tokenization improves consistency
- Neutral class is inherently harder — low inter-annotator agreement in ground truth

---

*Benson Moses Palaparthi — AI + Python Engineer*
