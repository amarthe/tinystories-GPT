import os
import regex as re
from typing import BinaryIO
from multiprocessing import Pool
from collections import Counter
from functools import partial
from tqdm import tqdm
import pickle
from src.tokenizer import Tokenizer

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.

    Function extracted from CS336's assignement 1.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pretokenize_chunk(chunk: str, split_special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    """
    Transforms a chunk of text into pretokens, and outputs the frequency of each one. pretokens are of the form of tuple of bytes.
    """
    # Split on the special tokens
    pattern = "|".join(
        re.escape(tok)
        for tok in sorted(split_special_tokens, key=len, reverse=True)
    )
    subchunks = re.split(pattern, chunk)

    # Remove empty tokens and strip whitespace #TODO : Compile the regex?
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    res = [re.finditer(PAT, subchunk) for subchunk in subchunks]

    #Compute the frequency of each pre-token
    pretokens = {}
    for matches in res:
        for match in matches:
            key = tuple([bytes([byte]) for byte in match.group(0).encode('utf-8')])
            pretokens[key] = pretokens.get(key, 0) + 1

    return pretokens

def read_chunk(input_path: str, boundary: tuple[int, int]) -> str:
    """
    Reads a chunk of text from a file given start and end byte positions.
    """
    start, end = boundary
    with open(input_path, "rb") as file:
        file.seek(start)
        chunk = file.read(end - start).decode("utf-8", errors="ignore")
    return chunk


def pretokenize_file(input_path: str, split_special_tokens: list[str], num_processes: int) -> dict[tuple[bytes, ...], int]:
    """
    Transforms a file into pretokens, and outputs the frequency of each one. pretokens are of the form of tuple of bytes.
    The file is divided into chunks on separated processes. 
    """

    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    read_worker = partial(read_chunk, input_path)
    pretokenize_worker = partial(
        pretokenize_chunk,
        split_special_tokens=split_special_tokens,
    )

    boundary_pairs = zip(boundaries[:-1], boundaries[1:])

    with Pool(processes=num_processes) as pool:
        chunks = pool.map(read_worker, boundary_pairs)
        partial_counts = pool.map(pretokenize_worker, chunks)

    pretokens = Counter()
    for count in partial_counts:
        pretokens.update(count)
    
    pretokens = dict(pretokens)
    return pretokens


def create_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    """
    Initializes a vocabulary with every bytes and special tokens.
    """
    assert(isinstance(special_tokens, list))

    vocab = {}
    for i in range(256):
        vocab[i] = bytes([i])
    for i, token in enumerate(special_tokens):
        vocab[256 + i] = token.encode('utf-8')
    return vocab

def compute_most_frequent_pair(pretokens: dict[tuple[bytes, ...], int]) -> tuple[tuple[bytes, bytes] | None, int]:
    """For a dictionnary of Pretokens (tuple of bytes) and their frequency, outputs the most frequent pair of bytes and its frequency."""
    #Initializes pair_freq, max_pair and max_freq
    pair_freq = {}
    max_freq = 0
    exists_pair = False
    for pretoken in pretokens.keys():
        if len(pretoken) > 1:
            max_pair = (pretoken[0], pretoken[1])
            exists_pair = True

    #If there are no pair left, exit
    if not exists_pair:
        return None, 0

    for pretoken, freq in pretokens.items():
        for i in range(len(pretoken)-1):
            #Update the frequency of the pair
            pair = (pretoken[i], pretoken[i+1])
            pair_freq[pair] = pair_freq.get(pair, 0) + freq

            #Update the most frequent pair
            if pair_freq[pair] > max_freq or (pair_freq[pair] == max_freq and pair > max_pair):
                max_pair, max_freq = pair, pair_freq[pair]

    return max_pair, max_freq

def update_pretokens(pretokens: dict[tuple[bytes,...], int], max_pair: tuple[bytes, bytes]) -> dict[tuple[bytes,...], int]:
    """Fuses the elements of max_pairs in the pretokens."""
    keys_to_remove = []
    keys_to_add = {}

    new_token = max_pair[0] + max_pair[1]
    for pretoken, freq in pretokens.items():
        #Fuse previous tokens into new token
        i=0
        while i < len(pretoken)-1:
            if (pretoken[i], pretoken[i+1]) == max_pair:
                new_pretoken = pretoken[:i] + (new_token,) + pretoken[i+2:]
                keys_to_add[new_pretoken] = pretokens.get(new_pretoken, 0) + freq
                keys_to_add.pop(pretoken, None)
                keys_to_remove.append(pretoken)
                pretoken = new_pretoken
            i += 1
    for key, freq in keys_to_add.items():
        pretokens[key] = freq
    for key in keys_to_remove:
        pretokens.pop(key, None)
    
    return pretokens

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str], num_processes: int) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    vocab = create_vocab(special_tokens)
    merges = []

    print(f"Training BPE on {input_path} with vocab size {vocab_size} and special tokens {special_tokens}")

    print(f"Pre-tokenizing input file {input_path}...", end="\r")
    pretokens = pretokenize_file(input_path, special_tokens, num_processes)
    print(f"Pre-tokenizing input file {input_path}... done. Found {len(pretokens)} unique pre-tokens.")

    print(f"computing BPE merges...", end="")
    for i in tqdm(range(vocab_size - len(vocab))):
        max_pair, _ = compute_most_frequent_pair(pretokens)
        if max_pair is None:
            break
        new_token = max_pair[0] + max_pair[1]

        merges.append(max_pair)
        vocab[len(vocab)] = new_token
        
        pretokens = update_pretokens(pretokens, max_pair)

    return vocab, merges

def save_bpe(vocab_filepath: str, merges_filepath: str, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]]):
    with open(vocab_filepath, "wb") as f:
        pickle.dump(vocab, f)
    with open(merges_filepath, "wb") as f:
        pickle.dump(merges, f)

    return None

if __name__ == "__main__":

    num_processes=8
    tiny_story_path = "data/TinyStoriesV2-GPT4-valid.txt"
    vocab_size = 1000
    special_tokens = ["<|endoftext|>"]

    vocab, merges = train_bpe(tiny_story_path, vocab_size, special_tokens, num_processes)
