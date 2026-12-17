import pickle
import regex as re
from typing import Iterable, Iterator
import numpy as np
from src.bpe import find_chunk_boundaries
from tqdm import tqdm

class Tokenizer():

    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None=None, cache: bool=False):
        self.vocab = vocab
        self.merges = merges
        self.cache = {} if cache else None

        #Add special tokens in the vocabulary
        assert(isinstance(special_tokens, list) or (special_tokens is None))
        if special_tokens:
            for special_token in special_tokens:
                vocab[len(vocab)] = special_token.encode("utf-8")
        self.special_tokens = special_tokens

        #Ranks merges (used for tokenization efficiency)
        self.rank = {}
        for i, merge in enumerate(merges):
            self.rank[merge] = i

        #Creates a reverse vocab
        self.reverse_vocab = {}
        for token, value in vocab.items():
            self.reverse_vocab[value] = token
        

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None=None, cache: bool=False):
        with open(vocab_filepath, "rb") as f:
            vocab  = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        
        return cls(vocab, merges, special_tokens, cache)
        
    def encode(self, text: str) -> list[int]:
        return self._tokenize_chunk(text)

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)

    def encode_file(self, input_filepath: str, output_filepath: str, n_subdivisions: int):
        tokens = []
        with open(input_filepath, "rb") as f:
            boundaries = find_chunk_boundaries(f, n_subdivisions, b"<|endoftext|>")  #TODO: change the subdivisor to something generic

            for start, end in tqdm(zip(boundaries[:-1], boundaries[1:]), total=len(boundaries)-1):
                f.seek(start)
                chunk = f.read(end - start).decode("utf-8", errors="ignore")
                tokens += self.encode(chunk)

            nb_tokens = len(tokens)
            fp = np.memmap(output_filepath, dtype=np.int16, mode='w+', shape=(nb_tokens,))
            fp[:] = tokens[:]

    def decode(self, ids: list[int]) -> str:
        byte_text = bytes()
        for id in ids:
            byte_text += self.vocab[id]
        
        text = byte_text.decode("utf-8", errors="replace")
        return text
    
    def _pretokenize_chunk(self, chunk: str) -> list[tuple[bytes]]:
        """
        Pre-tokenize a chunk of text into a list of tokens.
        """
        # Split on the special tokens
        if self.special_tokens:
            pattern = "|".join(
                re.escape(tok)
                for tok in sorted(self.special_tokens, key=len, reverse=True)
            )
            subchunks = re.split(f"({pattern})", chunk)
        else:
            subchunks = [chunk]

        # Remove empty tokens and strip whitespace
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        pretokens = []
        for subchunk in subchunks:
            if (self.special_tokens is not None) and (subchunk in self.special_tokens):
                pretokens.append((subchunk.encode('utf-8'),))
            else:
                matches = re.finditer(PAT, subchunk)
                for match in matches:
                    pretokens.append(tuple([bytes([byte]) for byte in match.group(0).encode('utf-8')]))
  
        return pretokens
    
    def _merge_pretokens(self, pretokens: list[tuple[bytes]]) -> list[bytes]:
        merged_pretokens = []
        for pretoken in pretokens:

            pretoken_copy = pretoken

            # Check if the pretoken is in the cache
            if self.cache is not None:
                if pretoken in self.cache:
                    merged_pretokens += self.cache[pretoken]
                    continue
                else:
                    self.cache[pretoken_copy] = []

            while (True):

                # Find the merge with lowest rank
                rank = np.inf
                merge = None
                for word1, word2 in zip(pretoken[:-1], pretoken[1:]):
                    if (word1, word2) in self.rank:
                        if self.rank[(word1, word2)] < rank:
                            rank = self.rank[(word1, word2)]
                            merge = (word1, word2)

                #Either perform the merge or add the pretoken to the merged_pretokens list
                if merge is None:
                    for merged_token in pretoken:
                        merged_pretokens.append(merged_token)
                        if self.cache is not None:
                            self.cache[pretoken_copy].append(merged_token)
                    break
                else:
                    i = 0
                    while i < len(pretoken) - 1:
                        if (pretoken[i], pretoken[i + 1]) == merge:
                            pretoken = pretoken[:i] + (b''.join(merge),) + pretoken[i + 2:]
                        else:
                            i += 1

        return merged_pretokens
    
    def _tokenize_chunk(self, chunk: str) -> list[int]:
        pretokens = self._pretokenize_chunk(chunk)
        merged_pretokens = self._merge_pretokens(pretokens)

        tokens = []
        for pretoken in merged_pretokens:
            tokens.append(self.reverse_vocab[pretoken])

        return tokens



        
