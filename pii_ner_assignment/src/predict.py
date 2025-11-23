import json
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii
import os
import re


# -------------------------------------------------------------
# EMAIL Regex
# -------------------------------------------------------------
EMAIL_REGEX = re.compile(
    r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
)

def extract_email_regex(text):
    """Extracts email spans using regex."""
    matches = []
    for m in EMAIL_REGEX.finditer(text):
        matches.append((m.start(), m.end()))
    return matches


# -------------------------------------------------------------
# IMPROVED BIO DECODER
# -------------------------------------------------------------
def bio_to_spans(text, offsets, logits, id2label, prob_threshold=0.60):
    """
    Robust BIO→span decoder with:
      • probability thresholding
      • BIO legality rules
      • prevention of illegal I-* transitions
      • improved PII precision
    """

    probs = torch.softmax(logits, dim=-1)
    confs, pred_ids = torch.max(probs, dim=-1)
    pred_ids = pred_ids.cpu().tolist()
    confs = confs.cpu().tolist()

    spans = []
    current_label = None
    current_start = None
    current_end = None

    prev = "O"

    for (start, end), lid, conf in zip(offsets, pred_ids, confs):

        # Skip special tokens (CLS/SEP/PAD)
        if start == 0 and end == 0:
            continue

        # Apply probability threshold
        label = id2label.get(int(lid), "O")
        if conf < prob_threshold:
            label = "O"

        # Handle O
        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            prev = "O"
            continue

        prefix, ent = label.split("-", 1)

        # BIO legality: I-X cannot follow O or a different entity
        if prefix == "I":
            if prev not in [f"B-{ent}", f"I-{ent}"]:
                prefix = "B"  # Fix illegal I → B

        # Start new span
        if prefix == "B":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            current_label = ent
            current_start = start
            current_end = end

        # Continue span
        elif prefix == "I":
            current_end = end

        prev = f"{prefix}-{ent}"

    # Close final span
    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    return spans


# -------------------------------------------------------------
# MAIN PREDICTION LOGIC
# -------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    # Load tokenizer + model
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir if args.model_name is None else args.model_name
    )
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(args.device)
    model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )

            offsets = enc["offset_mapping"][0].tolist()
            input_ids = enc["input_ids"].to(args.device)
            attention_mask = enc["attention_mask"].to(args.device)

            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits[0]  # shape: [seq_len, num_labels]

            # Decode spans (improved)
            spans = bio_to_spans(
                text=text,
                offsets=offsets,
                logits=logits,
                id2label=ID2LABEL,
                prob_threshold=0.60
            )

            # ---------------------------------------------------------
            # ADD EMAIL REGEX BOOSTING
            # ---------------------------------------------------------
            regex_emails = extract_email_regex(text)

            for s, e in regex_emails:
                # Avoid adding duplicates
                already = False
                for (ss, ee, lab) in spans:
                    if lab == "EMAIL" and abs(ss - s) < 2 and abs(ee - e) < 2:
                        already = True
                        break
                if not already:
                    spans.append((s, e, "EMAIL"))

            # ---------------------------------------------------------
            # Save final entities
            # ---------------------------------------------------------
            ents = []
            for s, e, lab in spans:
                ents.append({
                    "start": int(s),
                    "end": int(e),
                    "label": lab,
                    "pii": bool(label_is_pii(lab)),
                })

            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote predictions for {len(results)} utterances to {args.output}")


if __name__ == "__main__":
    main()


# import json
# import argparse
# import torch
# from transformers import AutoTokenizer, AutoModelForTokenClassification
# from labels import ID2LABEL, label_is_pii
# import os


# # def bio_to_spans(text, offsets, label_ids):
# #     spans = []
# #     current_label = None
# #     current_start = None
# #     current_end = None

# #     for (start, end), lid in zip(offsets, label_ids):
# #         if start == 0 and end == 0:
# #             continue
# #         label = ID2LABEL.get(int(lid), "O")
# #         if label == "O":
# #             if current_label is not None:
# #                 spans.append((current_start, current_end, current_label))
# #                 current_label = None
# #             continue

# #         prefix, ent_type = label.split("-", 1)
# #         if prefix == "B":
# #             if current_label is not None:
# #                 spans.append((current_start, current_end, current_label))
# #             current_label = ent_type
# #             current_start = start
# #             current_end = end
# #         elif prefix == "I":
# #             if current_label == ent_type:
# #                 current_end = end
# #             else:
# #                 if current_label is not None:
# #                     spans.append((current_start, current_end, current_label))
# #                 current_label = ent_type
# #                 current_start = start
# #                 current_end = end

# #     if current_label is not None:
# #         spans.append((current_start, current_end, current_label))

# #     return spans

# import re

# EMAIL_REGEX = re.compile(
#     r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
# )

# def bio_to_spans(text, offsets, logits, id2label, prob_threshold=0.60):
#     """
#     Robust BIO→span decoder with:
#       • probability thresholding
#       • BIO legality rules
#       • prevention of illegal I-* transitions
#       • improved PII precision
#     """

#     probs = torch.softmax(logits, dim=-1)
#     confs, pred_ids = torch.max(probs, dim=-1)
#     pred_ids = pred_ids.cpu().tolist()
#     confs = confs.cpu().tolist()

#     spans = []
#     current_label = None
#     current_start = None
#     current_end = None

#     prev = "O"

#     for (start, end), lid, conf in zip(offsets, pred_ids, confs):

#         # Skip special tokens
#         if start == 0 and end == 0:
#             continue

#         # Apply probability cutoff
#         label = id2label.get(int(lid), "O")
#         if conf < prob_threshold:
#             label = "O"

#         if label == "O":
#             if current_label is not None:
#                 spans.append((current_start, current_end, current_label))
#                 current_label = None
#             prev = "O"
#             continue

#         prefix, ent = label.split("-", 1)

#         # BIO legality enforcement
#         if prefix == "I":
#             # Illegal I → convert to B
#             if prev not in [f"B-{ent}", f"I-{ent}"]:
#                 prefix = "B"

#         # Start new entity
#         if prefix == "B":
#             if current_label is not None:
#                 spans.append((current_start, current_end, current_label))
#             current_label = ent
#             current_start = start
#             current_end = end

#         # Continue entity
#         elif prefix == "I":
#             current_end = end

#         prev = f"{prefix}-{ent}"

#     # Close final entity
#     if current_label is not None:
#         spans.append((current_start, current_end, current_label))

#     return spans

# def extract_email_regex(text):
#     """
#     Returns list of (start, end) spans matching email regex.
#     Handles duplicates and overlapping matches.
#     """
#     matches = []
#     for m in EMAIL_REGEX.finditer(text):
#         matches.append((m.start(), m.end()))
#     return matches


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--model_dir", default="out")
#     ap.add_argument("--model_name", default=None)
#     ap.add_argument("--input", default="data/dev.jsonl")
#     ap.add_argument("--output", default="out/dev_pred.json")
#     ap.add_argument("--max_length", type=int, default=256)
#     ap.add_argument(
#         "--device", default="cuda" if torch.cuda.is_available() else "cpu")
#     args = ap.parse_args()

#     tokenizer = AutoTokenizer.from_pretrained(
#         args.model_dir if args.model_name is None else args.model_name)
#     model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
#     model.to(args.device)
#     model.eval()

#     results = {}

#     with open(args.input, "r", encoding="utf-8") as f:
#         for line in f:
#             obj = json.loads(line)
#             text = obj["text"]
#             uid = obj["id"]

#             enc = tokenizer(
#                 text,
#                 return_offsets_mapping=True,
#                 truncation=True,
#                 max_length=args.max_length,
#                 return_tensors="pt",
#             )
#             offsets = enc["offset_mapping"][0].tolist()
#             input_ids = enc["input_ids"].to(args.device)
#             attention_mask = enc["attention_mask"].to(args.device)

#             with torch.no_grad():
#                 out = model(input_ids=input_ids, attention_mask=attention_mask)
#                 logits = out.logits[0]
#                 pred_ids = logits.argmax(dim=-1).cpu().tolist()

#             # spans = bio_to_spans(text, offsets, pred_ids)
#             spans = bio_to_spans(
#                 text=text,
#                 offsets=offsets,
#                 logits=logits,
#                 id2label=ID2LABEL,
#                 prob_threshold=0.60
#             )
#             ents = []
#             for s, e, lab in spans:
#                 ents.append(
#                     {
#                         "start": int(s),
#                         "end": int(e),
#                         "label": lab,
#                         "pii": bool(label_is_pii(lab)),
#                     }
#                 )
#             results[uid] = ents

#     os.makedirs(os.path.dirname(args.output), exist_ok=True)
#     with open(args.output, "w", encoding="utf-8") as f:
#         json.dump(results, f, ensure_ascii=False, indent=2)

#     print(f"Wrote predictions for {len(results)} utterances to {args.output}")


# if __name__ == "__main__":
#     main()
