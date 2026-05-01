"""Fine-tuning dataset — Alpaca instruction format."""
from torch.utils.data import Dataset
from typing import Dict
import torch


ALPACA_TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""


class AlpacaDataset(Dataset):
    def __init__(self, data, tokenizer, max_length: int = 512):
        self.data       = data
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        text = ALPACA_TEMPLATE.format(
            instruction=item.get("instruction", ""),
            input=item.get("input", ""),
            output=item.get("output", ""),
        )
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids      = encoded["input_ids"].squeeze()
        attention_mask = encoded["attention_mask"].squeeze()
        labels         = input_ids.clone()
        labels[attention_mask == 0] = -100   # ignore padding in loss
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
