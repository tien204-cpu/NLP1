import math
import os
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from nltk.translate.bleu_score import corpus_bleu

from data import load_multi30k, PAD_TOKEN, SOS_TOKEN, EOS_TOKEN
from model import Encoder, Attention, Decoder, Seq2Seq


DATA_ROOT = os.path.join("dataset-master", "dataset-master", "data", "task1", "raw")
MODELS_DIR = "models"
PLOTS_DIR = "plots"


def train_epoch(model, iterator, optimizer, criterion, clip, teacher_forcing_ratio, device):
    model.train()
    epoch_loss = 0.0
    for src, src_len, trg, trg_len in iterator:
        src = src.to(device)
        trg = trg.to(device)
        src_len = src_len.to(device)
        optimizer.zero_grad()
        output = model(src, src_len, trg, teacher_forcing_ratio=teacher_forcing_ratio)
        output_dim = output.shape[-1]
        output = output[:, 1:, :].contiguous().view(-1, output_dim)
        trg = trg[:, 1:].contiguous().view(-1)
        loss = criterion(output, trg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / max(len(iterator), 1)


def evaluate(model, iterator, criterion, device):
    model.eval()
    epoch_loss = 0.0
    with torch.no_grad():
        for src, src_len, trg, trg_len in iterator:
            src = src.to(device)
            trg = trg.to(device)
            src_len = src_len.to(device)
            output = model(src, src_len, trg, teacher_forcing_ratio=0.0)
            output_dim = output.shape[-1]
            output = output[:, 1:, :].contiguous().view(-1, output_dim)
            trg = trg[:, 1:].contiguous().view(-1)
            loss = criterion(output, trg)
            epoch_loss += loss.item()
    return epoch_loss / max(len(iterator), 1)


def epoch_time(start_time, end_time):
    elapsed = end_time - start_time
    return int(elapsed // 60), int(elapsed % 60)


def compute_bleu(model, iterator, trg_vocab, device, max_len: int = 50):
    model.eval()
    references = []
    hypotheses = []
    with torch.no_grad():
        for src, src_len, trg, trg_len in iterator:
            src = src.to(device)
            src_len = src_len.to(device)
            batch_outputs = model.greedy_decode(src, src_len, max_len=max_len)
            for i in range(trg.size(0)):
                ref_ids = trg[i].tolist()
                hyp_ids = batch_outputs[i]
                ref_tokens = trg_vocab.decode(ref_ids)
                hyp_tokens = trg_vocab.decode(hyp_ids)
                references.append([ref_tokens])
                hypotheses.append(hyp_tokens)
    if len(hypotheses) == 0:
        return 0.0
    score = corpus_bleu(references, hypotheses) * 100.0
    return score


def plot_losses(train_losses, val_losses, out_path):
    plt.figure()
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, src_vocab, trg_vocab = load_multi30k(
        root_dir=DATA_ROOT,
        batch_size=64,
        min_freq=2,
        max_vocab_size=30000,
        num_workers=0,
    )

    input_dim = len(src_vocab)
    output_dim = len(trg_vocab)

    enc_emb_dim = 512
    dec_emb_dim = 512
    enc_hidden_dim = 512
    dec_hidden_dim = 512
    enc_layers = 2
    dec_layers = 2
    enc_dropout = 0.3
    dec_dropout = 0.3

    pad_idx = src_vocab.stoi[PAD_TOKEN]
    sos_idx = trg_vocab.stoi[SOS_TOKEN]
    eos_idx = trg_vocab.stoi[EOS_TOKEN]

    encoder = Encoder(input_dim, enc_emb_dim, enc_hidden_dim, enc_layers, enc_dropout, pad_idx)
    attention = Attention(enc_hidden_dim, dec_hidden_dim)
    decoder = Decoder(output_dim, dec_emb_dim, enc_hidden_dim, dec_hidden_dim, dec_layers, dec_dropout, attention, pad_idx)

    model = Seq2Seq(encoder, decoder, pad_idx, sos_idx, eos_idx, device).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    n_epochs = 15
    clip = 1.0
    patience = 5
    best_val_loss = float("inf")
    best_epoch = -1
    train_losses = []
    val_losses = []

    start_training = time.time()

    for epoch in range(1, n_epochs + 1):
        start_time = time.time()
        # Gradually anneal teacher forcing so the decoder learns to rely on its own predictions.
        teacher_forcing_ratio = max(0.3, 1.0 - (epoch - 1) * 0.03)
        train_loss = train_epoch(model, train_loader, optimizer, criterion, clip, teacher_forcing_ratio, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        end_time = time.time()
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            checkpoint = {
                "model_state": model.state_dict(),
                "config": {
                    "input_dim": input_dim,
                    "output_dim": output_dim,
                    "enc_emb_dim": enc_emb_dim,
                    "dec_emb_dim": dec_emb_dim,
                    "enc_hidden_dim": enc_hidden_dim,
                    "dec_hidden_dim": dec_hidden_dim,
                    "enc_layers": enc_layers,
                    "dec_layers": dec_layers,
                    "enc_dropout": enc_dropout,
                    "dec_dropout": dec_dropout,
                    "pad_idx": pad_idx,
                    "sos_idx": sos_idx,
                    "eos_idx": eos_idx,
                },
            }
            torch.save(checkpoint, os.path.join(MODELS_DIR, "best_model.pth"))
            torch.save({"src_vocab": src_vocab, "trg_vocab": trg_vocab}, os.path.join(MODELS_DIR, "vocab.pt"))

        # Early stop once validation has not improved for `patience` epochs.
        if epoch - best_epoch >= patience:
            break

    total_mins, total_secs = epoch_time(start_training, time.time())

    plot_losses(train_losses, val_losses, os.path.join(PLOTS_DIR, "loss_curve.png"))

    checkpoint = torch.load(os.path.join(MODELS_DIR, "best_model.pth"), map_location=device)
    config = checkpoint["config"]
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
    vocabs = torch.load(os.path.join(MODELS_DIR, "vocab.pt"), map_location=device)
    trg_vocab = vocabs["trg_vocab"]

    bleu = compute_bleu(model, test_loader, trg_vocab, device, max_len=50)
    print(f"Training finished in {total_mins}m {total_secs}s")
    print(f"Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}")
    print(f"Test BLEU: {bleu:.2f}")


if __name__ == "__main__":
    main()
