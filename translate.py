import os
from dataclasses import dataclass
from typing import List, Tuple

import torch

from data import simple_tokenize, PAD_TOKEN, SOS_TOKEN, EOS_TOKEN
from model import Encoder, Attention, Decoder, Seq2Seq


MODELS_DIR = "models"


@dataclass
class TranslationResult:
    translation: str
    source_tokens: List[str]
    unknown_tokens: List[str]

    @property
    def has_unknowns(self) -> bool:
        return len(self.unknown_tokens) > 0


def load_model(device: torch.device) -> Tuple[Seq2Seq, object, object]:
    model_path = os.path.join(MODELS_DIR, "best_model.pth")
    vocab_path = os.path.join(MODELS_DIR, "vocab.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError("best_model.pth not found. Hãy chạy train.py trước.")
    if not os.path.exists(vocab_path):
        raise FileNotFoundError("vocab.pt not found. Hãy chạy train.py trước.")

    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint["config"]
    vocabs = torch.load(vocab_path, map_location=device,weights_only=False)
    src_vocab = vocabs["src_vocab"]
    trg_vocab = vocabs["trg_vocab"]

    encoder = Encoder(
        config["input_dim"],
        config["enc_emb_dim"],
        config["enc_hidden_dim"],
        config["enc_layers"],
        config["enc_dropout"],
        config["pad_idx"],
    )
    attention = Attention(config["enc_hidden_dim"], config["dec_hidden_dim"])
    decoder = Decoder(
        config["output_dim"],
        config["dec_emb_dim"],
        config["enc_hidden_dim"],
        config["dec_hidden_dim"],
        config["dec_layers"],
        config["dec_dropout"],
        attention,
        config["pad_idx"],
    )

    model = Seq2Seq(
        encoder,
        decoder,
        config["pad_idx"],
        config["sos_idx"],
        config["eos_idx"],
        device,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, src_vocab, trg_vocab


def translate_sentence(
    sentence_en: str,
    model: Seq2Seq,
    src_vocab,
    trg_vocab,
    device: torch.device,
    max_len: int = 50,
) -> TranslationResult:
    """Translate an English sentence and keep track of tokens the vocab does not know."""

    model.eval()
    tokens = simple_tokenize(sentence_en)
    if len(tokens) == 0:
        return TranslationResult("", [], [])

    seen = []
    for tok in tokens:
        if tok not in src_vocab.stoi and tok not in seen:
            seen.append(tok)
    unknown_tokens = seen
    ids = src_vocab.numericalize(tokens)
    src = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    src_len = torch.tensor([len(ids)], dtype=torch.long, device=device)

    with torch.no_grad():
        outputs = model.greedy_decode(src, src_len, max_len=max_len)[0]
    words = trg_vocab.decode(outputs)
    translation = " ".join(words).strip()
    return TranslationResult(translation, tokens, unknown_tokens)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, trg_vocab = load_model(device)
    while True:
        s = input("Enter English sentence (or 'quit'): ")
        if s.strip().lower() == "quit":
            break
        result = translate_sentence(s, model, src_vocab, trg_vocab, device)
        print("French:", result.translation or "[câu rỗng]")
        if result.has_unknowns:
            print("  Cảnh báo: từ ngoài từ vựng ->", ", ".join(result.unknown_tokens))
