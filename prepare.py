import os
from tqdm import tqdm
import numpy as np
import tiktoken
from datasets import load_dataset # pip install datasets

# Number of worker processes to use for data mapping and downloading
num_proc = 8

# Number of validation split rows to create
# OpenWebText doesn't have an official validation split, so we carve a tiny fraction out
TEST_SIZE = 0.0005 # ~4,000 documents out of 8M

if __name__ == '__main__':
    # 1. Load the OpenWebText dataset from Hugging Face
    # Note: This downloads/caches roughly ~40-54GB of data
    print("Loading openwebtext dataset from Hugging Face...")
    dataset = load_dataset("openwebtext", num_proc=num_proc)

    # 2. Create train/validation splits
    print(f"Splitting dataset into train and validation (test_size={TEST_SIZE})...")
    split_dataset = dataset["train"].train_test_split(
        test_size=TEST_SIZE, 
        seed=2357, 
        shuffle=True
    )
    split_dataset['val'] = split_dataset.pop('test') # Rename 'test' split to 'val'

    # 3. Initialize the GPT-2 tokenizer via tiktoken
    enc = tiktoken.get_encoding("gpt2")

    # 4. Define a tokenization mapping function
    def process(example):
        # Encode text to integers using GPT-2 BPE tokenizer
        # Add the special end-of-text (<|endoftext|>) token ID at the end (token id: 50256)
        ids = enc.encode_ordinary(example['text'])
        ids.append(enc.eot_token)
        return {'ids': ids, 'len': len(ids)}

    # 5. Tokenize the dataset using multiprocessing (.map)
    print("Tokenizing dataset across worker processes...")
    tokenized = split_dataset.map(
        process,
        remove_columns=['text'],
        desc="tokenizing the splits",
        num_proc=num_proc,
    )

    # 6. Save the tokenized tokens into binary files (.bin) for fast loading
    os.makedirs(os.path.dirname(__file__), exist_ok=True)
    
    for split, dset in tokenized.items():
        # Compute total tokens to pre-allocate memory efficiently
        total_batch_size = np.sum(dset['len'])
        filename = os.path.join(os.path.dirname(__file__), f'{split}.bin')
        
        print(f"Writing {filename} with {total_batch_size:,} tokens...")
        
        # Using uint16 because GPT-2 vocab size (50,257) fits nicely inside 16-bit unsigned integers (< 65,535)
        array = np.memmap(filename, dtype=np.uint16, mode='w+', shape=(total_batch_size,))
        
        idx = 0
        batch_size = 1024
        for i in tqdm(range(0, len(dset), batch_size)):
            # Batch data to prevent memory overflow
            chunk = dset.select(range(i, min(i + batch_size, len(dset))))
            for example_ids in chunk['ids']:
                arr = np.array(example_ids, dtype=np.uint16)
                array[idx : idx + len(arr)] = arr
                idx += len(arr)
        array.flush()

    print("Data preparation complete! Generated train.bin and val.bin.")