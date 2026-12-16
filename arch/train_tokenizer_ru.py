"""
ByteLevel BPE 32k ТОЛЬКО на русской Википедии — те же настройки, что у основного токенайзера
(../../train_tokenizer.py: ByteLevel без prefix space, min_frequency=2, те же спецтокены id 0..3),
отличается только корпус. Каждая 3-я строка danasone_wikipedia_ru.txt.

Запуск из nanoGPT/:  .venv/bin/python arch/train_tokenizer_ru.py
Результат: ../tokenizer_ru/tokenizer.json
"""
import os
import sys

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "nanoGPT"))
from chat_format import SPECIAL_TOKENS  # noqa: E402

SRC = os.path.join(ROOT, "data", "pretrain", "danasone_wikipedia_ru.txt")
OUT = os.path.join(ROOT, "tokenizer_ru")


def lines():
    with open(SRC, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 3 == 0 and line.strip():
                yield line.rstrip("\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=32768, special_tokens=SPECIAL_TOKENS, show_progress=False,
                             min_frequency=2, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(lines(), trainer=tr)
    tok.save(os.path.join(OUT, "tokenizer.json"))
    s = "Привет, мир! Столица Японии — Токио."
    assert tok.decode(tok.encode(s).ids) == s
    print("vocab", tok.get_vocab_size(), [tok.token_to_id(t) for t in SPECIAL_TOKENS])


if __name__ == "__main__":
    main()
