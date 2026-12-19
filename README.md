# TinyStories GPT

Repositery implementing a LM from scratch on the TinyStories dataset. May also work for any other dataset. 

Evaluation cross-entropy loss of current parameters: 1.30

# How to use

The notebook `run.ipynb` gives an example on how to use it. 

### Downloading datasets

```sh
mkdir data tokenizer
cd data
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
cd ..
```

### Tokenizing

Training a Tokenizer can be done the following:

```python
from src.bpe import train_bpe, save_bpe
from src.tokenizer import Tokenizer

special_tokens = ["<|endoftext|>"]
vocab, merges = train_bpe(
    input_path=train_filepath,
    vocab_size=10000,
    special_tokens=special_tokens,
    num_processes=8
)

vocab_file = "tokenizer/tinystories_bpe_vocab.pkl"
merges_file = "tokenizer/tinystories_bpe_merges.pkl"
save_bpe(
    vocab_filepath=vocab_file,
    merges_filepath=merges_file,
    vocab=vocab,
    merges=merges
)
```

Tokenizing a dataset is done the following:
```python
tokenizer = Tokenizer.from_files(vocab_file, merges_file, special_tokens, cache=True)
tokenizer.encode_file(input_filepath=train_filepath, output_filepath="data/TinyStoriesV2-GPT4-train.tks", n_subdivisions=100)
```

### Training the language Model

To train the language model, simply run:
```python
from src.training import TrainingArgs, Trainer

args = TrainingArgs()
trainer = Trainer(args)
trainer.train()
```
All the relevant parameters are in TrainingArgs, one can change them as they please. The default one are made it so that it works out of the box and gives a model with relatively good performances.

### Decoding

```python
prompt = "Lily was sad"
print(complete_prompt(model, tokenizer, prompt, temperature=0.01, top_p_sampling=0.9))
```

# Credits

This repository was created following the instruction from the Assignement 1 of CS336 [https://github.com/stanford-cs336/assignment1-basics]
