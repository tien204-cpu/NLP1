import os
import gzip
from collections import Counter
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader


PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"


class Vocab:
    def __init__(self, tokens: List[List[str]], min_freq: int = 2, max_size: int = 20000):
        counter = Counter()
        for sent in tokens:
            counter.update(sent)

        self.itos = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
        for word, freq in counter.most_common():
            if freq < min_freq:
                break
            if word in self.itos:
                continue
            if len(self.itos) >= max_size:
                break
            self.itos.append(word)

        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def numericalize(self, tokens: List[str]) -> List[int]:
        ids = [self.stoi.get(tok, self.stoi[UNK_TOKEN]) for tok in tokens]
        return [self.stoi[SOS_TOKEN]] + ids + [self.stoi[EOS_TOKEN]]

    def decode(self, ids: List[int]) -> List[str]:
        tokens = []
        for idx in ids:
            if idx == self.stoi.get(EOS_TOKEN):
                break
            if idx in (self.stoi.get(SOS_TOKEN), self.stoi.get(PAD_TOKEN)):
                continue
            tokens.append(self.itos[idx])
        return tokens


def _read_gzip_lines(path: str) -> List[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [line.strip() for line in f]


def simple_tokenize(text: str) -> List[str]:
    return text.lower().strip().split()


class TranslationDataset(Dataset):
    def __init__(self, src_sents: List[List[str]], trg_sents: List[List[str]],
                 src_vocab: Vocab, trg_vocab: Vocab):
        assert len(src_sents) == len(trg_sents)
        self.src_sents = src_sents
        self.trg_sents = trg_sents
        self.src_vocab = src_vocab
        self.trg_vocab = trg_vocab

    def __len__(self) -> int:
        return len(self.src_sents)

    def __getitem__(self, idx: int):
        src_tokens = self.src_sents[idx]
        trg_tokens = self.trg_sents[idx]
        src_ids = self.src_vocab.numericalize(src_tokens)
        trg_ids = self.trg_vocab.numericalize(trg_tokens)
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(trg_ids, dtype=torch.long)


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
    batch.sort(key=lambda x: len(x[0]), reverse=True)
    src_seqs, trg_seqs = zip(*batch)

    src_lengths = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
    trg_lengths = torch.tensor([len(s) for s in trg_seqs], dtype=torch.long)

    pad_idx = 0
    src_padded = torch.nn.utils.rnn.pad_sequence(src_seqs, batch_first=True, padding_value=pad_idx)
    trg_padded = torch.nn.utils.rnn.pad_sequence(trg_seqs, batch_first=True, padding_value=pad_idx)

    return src_padded, src_lengths, trg_padded, trg_lengths


def load_multi30k(root_dir: str, batch_size: int = 64, min_freq: int = 2,
                  max_vocab_size: int = 20000, num_workers: int = 0):
    train_en = os.path.join(root_dir, "train.en.gz")
    train_fr = os.path.join(root_dir, "train.fr.gz")
    val_en = os.path.join(root_dir, "val.en.gz")
    val_fr = os.path.join(root_dir, "val.fr.gz")
    test_en = os.path.join(root_dir, "test_2016_flickr.en.gz")
    test_fr = os.path.join(root_dir, "test_2016_flickr.fr.gz")

    train_src_raw = _read_gzip_lines(train_en)
    train_trg_raw = _read_gzip_lines(train_fr)
    val_src_raw = _read_gzip_lines(val_en)
    val_trg_raw = _read_gzip_lines(val_fr)
    test_src_raw = _read_gzip_lines(test_en)
    test_trg_raw = _read_gzip_lines(test_fr)

    train_src_tok = [simple_tokenize(x) for x in train_src_raw]
    train_trg_tok = [simple_tokenize(x) for x in train_trg_raw]
    val_src_tok = [simple_tokenize(x) for x in val_src_raw]
    val_trg_tok = [simple_tokenize(x) for x in val_trg_raw]
    test_src_tok = [simple_tokenize(x) for x in test_src_raw]
    test_trg_tok = [simple_tokenize(x) for x in test_trg_raw]

    src_vocab = Vocab(train_src_tok, min_freq=min_freq, max_size=max_vocab_size)
    trg_vocab = Vocab(train_trg_tok, min_freq=min_freq, max_size=max_vocab_size)

    train_ds = TranslationDataset(train_src_tok, train_trg_tok, src_vocab, trg_vocab)
    val_ds = TranslationDataset(val_src_tok, val_trg_tok, src_vocab, trg_vocab)
    test_ds = TranslationDataset(test_src_tok, test_trg_tok, src_vocab, trg_vocab)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, collate_fn=collate_fn)

    return train_loader, val_loader, test_loader, src_vocab, trg_vocab
