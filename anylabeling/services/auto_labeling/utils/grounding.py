"""Decode Grounding DINO text scores shared by DINO, SAM and SAM2."""


def decode_phrases(tokenizer, caption, logits, threshold, with_logits):
    ids = tokenizer.encode(caption).ids[: logits.shape[1]]
    # BERT padding, [CLS], [SEP], period and question mark delimit prompts.
    ranges = []
    start = 0
    for i, token in enumerate(ids):
        if token in (0, 101, 102, 1012, 1029):
            if start < i:
                ranges.append((start, i))
            start = i + 1
    if start < len(ids):
        ranges.append((start, len(ids)))

    phrases = []
    for scores in logits:
        phrase = ""
        if ranges:
            # A high-scoring WordPiece suffix alone (e.g. ##ack) is not a
            # class name. Recover its full prompt without joining neighbors.
            left, right = max(
                ranges, key=lambda span: scores[slice(*span)].max()
            )
            selected = [
                ids[i] for i in range(left, right) if scores[i] > threshold
            ]
            phrase = tokenizer.decode(selected)
            if not phrase or "##" in phrase:
                phrase = tokenizer.decode(ids[left:right])
        phrases.append([phrase, scores.max() if with_logits else 1.0])
    return phrases
