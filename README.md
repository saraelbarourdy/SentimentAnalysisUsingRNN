# Tweet Sentiment Analysis with a Vanilla RNN (PyTorch)

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-RNN-red)
![NLP](https://img.shields.io/badge/NLP-Sentiment%20Analysis-green)

A from-scratch NLP pipeline that classifies tweets as **positive** or **negative** with a vanilla Recurrent Neural Network. The notebook covers text cleaning, tokenisation, an embedding and RNN model, training and single-sentence inference.

## Dataset

[Sentiment Analysis Dataset](https://www.kaggle.com/datasets/abhi8923shriv/sentiment-analysis-dataset?resource=download&select=train.csv) (Kaggle). `train.csv` is included. Neutral tweets are dropped, leaving a binary task.

## Pipeline

1. **Clean**: lower-case, strip URLs, mentions and non-letters, remove stop words, lemmatise (NLTK)
2. **Tokenise and pad**: Keras `Tokenizer` (10,000-word vocabulary), sequences padded or truncated to 50 tokens
3. **Model**: `Embedding(100)`, then `nn.RNN(hidden=128)`, then `Linear`, then `Sigmoid`
4. **Train**: Adam (lr 1e-3), BCE loss, batch size 64, 5 epochs, 80/20 split
5. **Predict**: `predict_sentiment(text)` returns Positive or Negative for a new sentence

## Results and known limitations

This is a **baseline that did not learn well**: the training loss stays near 0.69 (the value for random guessing on two balanced classes) and test accuracy is about **51 %**. I kept it in the repo because the failure is instructive. Likely causes, to be tested:

- The classifier reads the RNN output at the **last time step**, but sequences are **post-padded**, so the final state comes from padding tokens rather than the tweet
- A vanilla RNN suffers from vanishing gradients on longer sequences
- Only 5 epochs, with no gradient clipping and no hyper-parameter tuning

## Planned improvements

- [ ] Pre-pad sequences or use packed sequences so the last state reflects the real text
- [ ] Swap the vanilla RNN for an LSTM or GRU (bidirectional), and compare
- [ ] Add precision/recall/F1 and a confusion matrix
- [ ] Try pretrained embeddings (GloVe) and a transformer baseline (DistilBERT)

## Run it

```bash
pip install -r requirements.txt
jupyter notebook task.ipynb
```

NLTK data (`punkt`, `stopwords`, `wordnet`) is downloaded by the first cell.
