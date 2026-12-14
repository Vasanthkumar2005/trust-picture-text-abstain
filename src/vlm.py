"""Yes/no probability scoring for small vision-language models on CPU.

Each probe returns P(yes) for a yes/no question, read from the logits of the
first answer token. No text is generated, so a probe is one forward pass.
"""
import torch
from PIL import Image

torch.set_num_threads(4)


class YesNoVLM:
    def __init__(self, name, path, max_pixels=448 * 448):
        self.name = name
        if "Qwen2.5-VL" in name:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16)
            self.proc = AutoProcessor.from_pretrained(path, min_pixels=128 * 28 * 28, max_pixels=max_pixels)
            self.kind = "qwen"
        else:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16)
            self.proc = AutoProcessor.from_pretrained(path)
            self.proc.image_processor.size = {"longest_edge": 512}
            self.kind = "smol"
        self.model.eval()
        tok = self.proc.tokenizer
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", "yes", " Yes", " yes"]})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["No", "no", " No", " no"]})

    def _messages(self, image, text_parts):
        """text_parts: list of ('image', None) or ('text', str) in the desired order."""
        content = []
        for kind, val in text_parts:
            if kind == "image":
                content.append({"type": "image"})
            else:
                content.append({"type": "text", "text": val})
        return [{"role": "user", "content": content}]

    @torch.no_grad()
    def p_yes(self, image, parts):
        """parts: ordered list of ('image', None) / ('text', str). image may be None."""
        msgs = self._messages(image, parts)
        prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        has_img = any(k == "image" for k, _ in parts)
        if has_img:
            inputs = self.proc(text=[prompt], images=[image.convert("RGB")], return_tensors="pt")
        else:
            inputs = self.proc(text=[prompt], return_tensors="pt")
        logits = self.model(**inputs).logits[0, -1].float()
        ly = torch.logsumexp(logits[self.yes_ids], 0)
        ln = torch.logsumexp(logits[self.no_ids], 0)
        return torch.sigmoid(ly - ln).item()


def load(name):
    paths = {"qwen3b": ("Qwen2.5-VL-3B", "models/Qwen2.5-VL-3B-Instruct"),
             "smol500m": ("SmolVLM-500M", "models/SmolVLM-500M-Instruct")}
    n, p = paths[name]
    return YesNoVLM(n, p)
