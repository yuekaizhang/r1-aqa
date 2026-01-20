import logging
import re

import numpy as np
import torch
import torchaudio
from datasets import load_from_disk, load_dataset
from torch.utils.data import Dataset


def _resample_audio(audio_array, orig_sr, target_sr=16000):
    """
    Resample audio to target sample rate.
    Args:
        audio_array: numpy array of audio samples
        orig_sr: original sample rate
        target_sr: target sample rate
    Returns:
        resampled audio as numpy array
    """
    if orig_sr == target_sr:
        return audio_array

    # Convert to tensor for resampling
    if isinstance(audio_array, np.ndarray):
        waveform = torch.from_numpy(audio_array).float()
    else:
        waveform = audio_array.float()

    # Ensure 2D tensor (1, num_samples)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=target_sr)
    resampled = resampler(waveform)

    return resampled[0].numpy()


def _parse_hf_question(question_text):
    """
    Parse the HF dataset question format.
    Input format:
        "How many animals are there in the video?\nChoices:\nA. 3\nB. One\nC. 4\nD. 2"
    Returns:
        question: str (the main question)
        choices: list of str (the choice options)
    """
    parts = question_text.split("\nChoices:\n")
    if len(parts) == 2:
        question = parts[0]
        choices_str = parts[1]
        # Parse choices like "A. 3\nB. One\nC. 4\nD. 2"
        choices = []
        for line in choices_str.strip().split("\n"):
            line = line.strip()
            if line:
                # Extract the choice text after "X. "
                match = re.match(r'^[A-Z]\.\s*(.+)$', line)
                if match:
                    choices.append(match.group(1))
                else:
                    choices.append(line)
        return question, choices
    else:
        # Fallback: return original question and empty choices
        return question_text, []


def _handle_hf_item(item, sample_rate=16000):
    """
    Convert a HF dataset item to the format expected by the trainer.

    HF item format:
        audio: {'path': None, 'array': array([...]), 'sampling_rate': 48000}
        file_name: '06GyG4-wONQ_000006.wav'
        question: 'How many animals are there in the video?\nChoices:\nA. 3\nB. One\nC. 4\nD. 2'
        answer: 'D. 2'

    Output format:
        audio: numpy array (resampled to target sample_rate)
        prompt: [{"role": "user", "content": [{"type": "audio", "audio_url": file_name}, {"type": "text", "text": question_template}]}]
        solution: '<answer>D. 2</answer>'
    """
    # Extract audio data
    audio_data = item['audio']
    audio_array = audio_data['array']
    orig_sr = audio_data['sampling_rate']

    # Resample audio to target sample rate
    audio = _resample_audio(audio_array, orig_sr, sample_rate)

    # Parse question and choices
    question, choices = _parse_hf_question(item['question'])

    # Build the question template (replace 'video' with 'audio' as in original code)
    question = question.replace('video', 'audio')
    choice_str = f"Please choose the answer from the following options: {choices}."
    question_template = f"{question} {choice_str} Output the final answer in <answer> </answer>."
    # If you want to improve the thinking process, uncomment the next line and design your strategy.
    # question_template = f"{question} {choice_str} Output the thinking process in <think> </think> and final answer in <answer> </answer>."

    # Build prompt in the expected format
    prompt = [{
        "role": "user",
        "content": [
            {"type": "audio", "audio_url": item['file_name']},
            {"type": "text", "text": question_template}
        ]
    }]

    # Build solution - extract the choice text after "X. " (e.g., "D. 2" -> "2")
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
        dataset_path: Path to the HF dataset (loaded via load_from_disk)
        sample_rate: Target sample rate for audio (default: 16000)
        split: Dataset split to use (default: None, uses the dataset as-is)
    """
    def __init__(self, dataset_path, sample_rate=16000, split=None):
        super().__init__()
        self.sample_rate = sample_rate

        # Load dataset from disk
        # self.dataset = load_from_disk(dataset_path)
        self.dataset = load_dataset(dataset_path, split=split)

        # If the dataset has splits and a specific split is requested
        if split is not None and hasattr(self.dataset, '__getitem__') and isinstance(self.dataset, dict):
            self.dataset = self.dataset[split]

        logging.info(f"Loaded HF dataset from {dataset_path}, len: {len(self.dataset)}, target rate: {sample_rate}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        return _handle_hf_item(item, self.sample_rate)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    HF_DATASET_PATH = "/workspace_yuekai/HF/avqa-processed"

    print("=" * 60)
    print(f"Loading real HF dataset from: {HF_DATASET_PATH}")
    print("=" * 60)

    # Load the real dataset
    dataset = load_dataset(HF_DATASET_PATH, split='train')
    print(f"Dataset info: {dataset}")
    print(f"Dataset length: {len(dataset)}")
    print(f"Columns: {dataset.column_names}")

    # Test with first few items
    for i in range(min(3, len(dataset))):
        print("=" * 60)
        print(f"Item {i}:")
        item = dataset[i]

        print(f"  file_name: {item['file_name']}")
        print(f"  audio sampling_rate: {item['audio']['sampling_rate']}")
        print(f"  audio array shape: {np.array(item['audio']['array']).shape}")
        print(f"  question: {item['question']}")
        print(f"  answer: {item['answer']}")

        # Test _parse_hf_question
        question, choices = _parse_hf_question(item['question'])
        print(f"  Parsed question: {question}")
        print(f"  Parsed choices: {choices}")

        # Test _handle_hf_item
        result = _handle_hf_item(item, sample_rate=16000)
        print(f"  Processed audio shape: {result['audio'].shape}")
        print(f"  Processed solution: {result['solution']}")
        print(f"  Processed prompt text: {result['prompt'][0]['content'][1]['text']}")

    print("=" * 60)
    print("Testing HFAudioDataset class:")
    hf_dataset = HFAudioDataset(HF_DATASET_PATH, split='train', sample_rate=16000)
    print(f"  Dataset length: {len(hf_dataset)}")

    # Get first item via Dataset class
    first_item = hf_dataset[0]
    print(f"  First item prompt: {first_item['prompt']}")
    print(f"  First item keys: {first_item.keys()}")
    print(f"  First item solution: {first_item['solution']}")
