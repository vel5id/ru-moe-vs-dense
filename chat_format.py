"""
Единый источник правды для формата диалога и спецтокенов.
Используется и при подготовке SFT-данных (data/instruction/prepare.py),
и на инференсе (chat_server.py, sample_custom.py), чтобы обучение и
генерация никогда не расходились.

Формат одного хода:
    <|user|>\n{вопрос}\n<|assistant|>\n{ответ}<|endoftext|>
Loss считается ТОЛЬКО по токенам ответа ассистента и по завершающему
<|endoftext|> — так модель учится и отвечать, и вовремя останавливаться.
"""

# Канонический список спецтокенов (порядок важен — задаёт их id при обучении токенайзера)
SPECIAL_TOKENS = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|pad|>"]
EOS_TOKEN = "<|endoftext|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
PAD_TOKEN = "<|pad|>"

IGNORE_INDEX = -1  # label, по которому cross_entropy не считается


def encode_chat(tokenizer, messages, add_generation_prompt=False):
    """Токенизирует диалог в (input_ids, labels) с loss-маской.

    messages: list[{"role": "user"|"assistant"|"system", "content": str}]
    add_generation_prompt: если True, в конце добавляется заголовок ассистента
                           (<|assistant|>\n) без ответа — для инференса.

    Возвращает (input_ids: list[int], labels: list[int]).
    labels = IGNORE_INDEX везде, кроме токенов ответа ассистента и его EOS.
    Если add_generation_prompt=True, labels возвращается как None (не нужны).
    """
    eos_id = _tok_id(tokenizer, EOS_TOKEN)
    user_id = _tok_id(tokenizer, USER_TOKEN)
    asst_id = _tok_id(tokenizer, ASSISTANT_TOKEN)

    input_ids = []
    labels = []

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role in ("user", "system"):
            input_ids.append(user_id)
            labels.append(IGNORE_INDEX)
            body = _enc(tokenizer, "\n" + content + "\n")
            input_ids.extend(body)
            labels.extend([IGNORE_INDEX] * len(body))
        elif role == "assistant":
            input_ids.append(asst_id)
            labels.append(IGNORE_INDEX)  # сам заголовок не предсказываем
            body = _enc(tokenizer, "\n" + content)
            input_ids.extend(body)
            labels.extend(body)            # ответ — учим
            input_ids.append(eos_id)
            labels.append(eos_id)          # и учим ставить EOS (останавливаться)
        else:
            raise ValueError(f"unknown role: {role}")

    if add_generation_prompt:
        input_ids.append(asst_id)
        body = _enc(tokenizer, "\n")
        input_ids.extend(body)
        return input_ids, None

    return input_ids, labels


def build_inference_prompt_ids(tokenizer, messages):
    """Удобная обёртка для инференса: ids диалога + заголовок ассистента."""
    ids, _ = encode_chat(tokenizer, messages, add_generation_prompt=True)
    return ids


def _enc(tokenizer, text):
    """Кодирует обычный текст без спецтокенов. Поддерживает HF-tokenizers и transformers."""
    if hasattr(tokenizer, "encode") and hasattr(tokenizer, "token_to_id"):
        # это объект tokenizers.Tokenizer
        return tokenizer.encode(text, add_special_tokens=False).ids
    # это transformers.PreTrainedTokenizer
    return tokenizer.encode(text, add_special_tokens=False)


def _tok_id(tokenizer, token):
    if hasattr(tokenizer, "token_to_id"):
        tid = tokenizer.token_to_id(token)
    else:
        tid = tokenizer.convert_tokens_to_ids(token)
    if tid is None or tid < 0:
        raise ValueError(f"special token {token!r} not in tokenizer vocab")
    return tid
