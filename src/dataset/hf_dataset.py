import logging
import re
from typing import Any

import numpy as np
import torch
import torchaudio
from datasets import load_dataset
from torch.utils.data import Dataset
from trl.data_utils import maybe_apply_chat_template


def _resample_audio(audio_array, orig_sr, target_sr=16000):
    """Resample audio to target sample rate."""
    if orig_sr == target_sr:
        return audio_array

    if isinstance(audio_array, np.ndarray):
        waveform = torch.from_numpy(audio_array).float()
    else:
        waveform = audio_array.float()

    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=target_sr)
    resampled = resampler(waveform)
    return resampled[0].numpy()


def _parse_hf_question(question_text):
    """
    Parse the HF dataset question format.
    Input: "How many animals are there in the video?\nChoices:\nA. 3\nB. One\nC. 4\nD. 2"
    Returns: (question, choices_list)
    """
    parts = question_text.split("\nChoices:\n")
    if len(parts) == 2:
        question = parts[0]
        choices = []
        for line in parts[1].strip().split("\n"):
            line = line.strip()
            if line:
                match = re.match(r'^[A-Z]\.\s*(.+)$', line)
                choices.append(match.group(1) if match else line)
        return question, choices
    return question_text, []


def _handle_hf_item(item, sample_rate=16000):
    """
    Convert a HF dataset item to the format expected by the trainer.

    Returns:
        audio: numpy array (resampled)
        prompt: conversation format for chat template
        solution: answer wrapped in <answer> tags
    """
    # Extract and resample audio
    audio_data = item['audio']
    audio = _resample_audio(audio_data['array'], audio_data['sampling_rate'], sample_rate)

    # Parse question and build prompt
    question, choices = _parse_hf_question(item['question'])
    question = question.replace('video', 'audio')
    question_template = f"{question} Please choose the answer from the following options: {choices}. Output the final answer in <answer> </answer>."

    prompt = [{
        "role": "user",
        "content": [
            {"type": "audio", "audio_url": item['file_name']},
            {"type": "text", "text": question_template}
        ]
    }]

    # Build solution
    answer = item['answer']
    answer_match = re.match(r'^[A-Z]\.\s*(.+)$', answer)
    if answer_match:
        answer = answer_match.group(1)
    solution = f"<answer>{answer}</answer>"

    return {
        "audio": audio,
        "prompt": prompt,
        "solution": solution,
        "file_name": item['file_name']
    }


class HFAudioDataset(Dataset):
    """
    Dataset class that loads audio data from a HuggingFace dataset.

    Args:
        dataset_path: Path to the HF dataset
        processor: The audio processor (AutoProcessor) for tokenization and feature extraction
        sample_rate: Target sample rate for audio (default: 16000)
        split: Dataset split to use
        max_prompt_length: Maximum length for prompt tokens (truncates from left if exceeded)
    """

    def __init__(self, dataset_path, processor, sample_rate=16000, split=None, max_prompt_length=None):
        super().__init__()
        self.sample_rate = sample_rate
        self.processor = processor
        self.max_prompt_length = max_prompt_length

        self.dataset = load_dataset(dataset_path, split=split)
        if split is not None and isinstance(self.dataset, dict):
            self.dataset = self.dataset[split]

        logging.info(f"Loaded HF dataset from {dataset_path}, len: {len(self.dataset)}, sample_rate: {sample_rate}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        return _handle_hf_item(item, self.sample_rate)

    def collate_fn(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Collate function that processes a batch of items into model inputs.

        Returns a dict containing:
            - input_ids, attention_mask, input_features, feature_attention_mask (tensors)
            - prompts, solutions, etc. (raw data for reward functions)
        """
        # Extract raw data (needed for reward functions)
        prompts = [item["prompt"] for item in batch]
        audios = [item["audio"] for item in batch]
        solutions = [item["solution"] for item in batch]

        # Apply chat template to get text prompts
        prompts_text = [maybe_apply_chat_template(item, self.processor)["prompt"] for item in batch]

        # Process with processor (tokenization + audio features)
        processed = self.processor(
            text=prompts_text,
            audios=audios,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=True,
        )

        # check attention_mask is left padded, so the last seq is all 1
        assert processed["attention_mask"][:, -1].all() == 1, "Attention mask is not left padded"

        input_ids = processed["input_ids"]
        attention_mask = processed["attention_mask"]

        # Truncate prompts from left if needed
        if self.max_prompt_length is not None:
            input_ids = input_ids[:, -self.max_prompt_length:]
            attention_mask = attention_mask[:, -self.max_prompt_length:]

        return {
            # Tensor inputs for model
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "input_features": processed["input_features"],
            "feature_attention_mask": processed["feature_attention_mask"],
            # Raw data for reward functions, e.g. could put label here
            "meta_data": [prompts, solutions],
        }


if __name__ == "__main__":
    from transformers import AutoProcessor

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    HF_DATASET_PATH = "/workspace_yuekai/HF/avqa-processed"
    MODEL_PATH = "/workspace_yuekai/HF/Qwen2-Audio-7B-Instruct"

    print("=" * 60)
    print("Testing HFAudioDataset with processor")
    print("=" * 60)

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    dataset = HFAudioDataset(HF_DATASET_PATH, processor=processor, split='train')

    print(f"Dataset length: {len(dataset)}")

    # Test single item
    item = dataset[0]
    print(f"Single item keys: {item.keys()}")
    print(f"prompt: {item['prompt']}")
    print(f"solution: {item['solution']}")

    # Test collate_fn
    batch = [dataset[i] for i in range(2)]
    collated = dataset.collate_fn(batch)
    print(f"Collated keys: {collated.keys()}")
    print(f"input_ids shape: {collated['input_ids'].shape}")
    print(f"input_features shape: {collated['input_features'].shape}")
    print(f"prompts count: {len(collated['meta_data'][0])}")

    breakpoint()