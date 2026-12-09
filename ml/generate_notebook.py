import json
import os

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Halluci: Claim Verification ML Pipeline\n",
    "\n",
    "This notebook demonstrates how to build the core Machine Learning pipeline for the **Halluci** extension. Our goal is to classify whether an AI-generated **claim** (hypothesis) is supported by retrieved **evidence** (premise).\n",
    "\n",
    "We will:\n",
    "1. Load a pre-trained **DeBERTa-v3-base** model.\n",
    "2. Apply **LoRA** (Low-Rank Adaptation) using Hugging Face's `peft` library to make fine-tuning highly efficient.\n",
    "3. Train the model on an NLI (Natural Language Inference) dataset.\n",
    "\n",
    "> *Note: For immediate execution without needing to download massive Wikipedia dumps (required by raw FEVER), this notebook uses the standard SNLI dataset to represent our (Evidence, Claim) pairs. In production, you will swap this with your pre-processed FEVER and SciFact datasets.*"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!pip install -q transformers peft datasets torch evaluate accelerate scikit-learn"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Setup & Data Loading\n",
    "\n",
    "We will load our dataset and initialize the tokenizer. DeBERTa-v3 requires the `sentencepiece` tokenizer."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import torch\n",
    "from datasets import load_dataset\n",
    "from transformers import AutoTokenizer, AutoModelForSequenceClassification\n",
    "\n",
    "model_name = \"microsoft/deberta-v3-base\"\n",
    "tokenizer = AutoTokenizer.from_pretrained(model_name)\n",
    "\n",
    "# Load SNLI as a proxy for our Claim/Evidence data\n",
    "# SNLI labels: 0 (entailment/supported), 1 (neutral/uncertain), 2 (contradiction)\n",
    "dataset = load_dataset(\"snli\")\n",
    "\n",
    "# Filter out invalid labels (-1)\n",
    "dataset = dataset.filter(lambda x: x['label'] != -1)\n",
    "\n",
    "# Take a small subset for quick training demonstration\n",
    "train_data = dataset['train'].select(range(5000))\n",
    "val_data = dataset['validation'].select(range(1000))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Tokenization\n",
    "We need to tokenize the premise (evidence) and hypothesis (claim) pairs together. The model will look at both and predict the relationship."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def tokenize_function(examples):\n",
    "    # DeBERTa expects pairs of sentences separated by a special token\n",
    "    return tokenizer(\n",
    "        examples[\"premise\"], \n",
    "        examples[\"hypothesis\"], \n",
    "        padding=\"max_length\", \n",
    "        truncation=True, \n",
    "        max_length=128\n",
    "    )\n",
    "\n",
    "tokenized_train = train_data.map(tokenize_function, batched=True)\n",
    "tokenized_val = val_data.map(tokenize_function, batched=True)\n",
    "\n",
    "# Format for PyTorch\n",
    "tokenized_train.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])\n",
    "tokenized_val.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Applying LoRA (Low-Rank Adaptation)\n",
    "Instead of fine-tuning all 86M+ parameters of DeBERTa-v3, LoRA freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture. This drastically reduces the number of trainable parameters."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from peft import LoraConfig, get_peft_model, TaskType\n",
    "\n",
    "# Load base model for sequence classification (3 labels for NLI)\n",
    "model = AutoModelForSequenceClassification.from_pretrained(\n",
    "    model_name, \n",
    "    num_labels=3\n",
    ")\n",
    "\n",
    "# Configure LoRA\n",
    "lora_config = LoraConfig(\n",
    "    task_type=TaskType.SEQ_CLS, # Sequence Classification\n",
    "    r=8,                        # Rank of the low-rank matrices\n",
    "    lora_alpha=16,              # Scaling factor\n",
    "    lora_dropout=0.1,           # Dropout probability\n",
    "    target_modules=[\"query_proj\", \"value_proj\"] # Target attention modules (names vary by model)\n",
    ")\n",
    "\n",
    "# Wrap model with PEFT\n",
    "peft_model = get_peft_model(model, lora_config)\n",
    "peft_model.print_trainable_parameters()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Training\n",
    "We use Hugging Face's `Trainer` API to handle the training loop."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import evaluate\n",
    "from transformers import TrainingArguments, Trainer\n",
    "\n",
    "metric = evaluate.load(\"accuracy\")\n",
    "\n",
    "def compute_metrics(eval_pred):\n",
    "    logits, labels = eval_pred\n",
    "    predictions = np.argmax(logits, axis=-1)\n",
    "    return metric.compute(predictions=predictions, references=labels)\n",
    "\n",
    "training_args = TrainingArguments(\n",
    "    output_dir=\"./halluci_nli_lora\",\n",
    "    learning_rate=2e-4,             # Higher LR is typical for LoRA\n",
    "    per_device_train_batch_size=16,\n",
    "    per_device_eval_batch_size=16,\n",
    "    num_train_epochs=3,\n",
    "    weight_decay=0.01,\n",
    "    evaluation_strategy=\"epoch\",\n",
    "    save_strategy=\"epoch\",\n",
    "    load_best_model_at_end=True,\n",
    ")\n",
    "\n",
    "trainer = Trainer(\n",
    "    model=peft_model,\n",
    "    args=training_args,\n",
    "    train_dataset=tokenized_train,\n",
    "    eval_dataset=tokenized_val,\n",
    "    compute_metrics=compute_metrics,\n",
    ")\n",
    "\n",
    "# Uncomment to start training!\n",
    "# trainer.train()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Inference / Testing\n",
    "Let's test our setup with a mock claim and some retrieved evidence."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def verify_claim(evidence, claim):\n",
    "    inputs = tokenizer(evidence, claim, return_tensors=\"pt\", truncation=True, max_length=128)\n",
    "    \n",
    "    # Move inputs to the same device as model\n",
    "    device = peft_model.device\n",
    "    inputs = {k: v.to(device) for k, v in inputs.items()}\n",
    "    \n",
    "    with torch.no_grad():\n",
    "        outputs = peft_model(**inputs)\n",
    "        logits = outputs.logits\n",
    "        probabilities = torch.nn.functional.softmax(logits, dim=-1)\n",
    "        predicted_class_id = logits.argmax().item()\n",
    "        \n",
    "    label_map = {0: \"Supported\", 1: \"Uncertain / Neutral\", 2: \"Contradicted\"}\n",
    "    confidence = probabilities[0][predicted_class_id].item()\n",
    "    \n",
    "    return label_map[predicted_class_id], confidence\n",
    "\n",
    "# Example Usage:\n",
    "evidence_text = \"The Apollo 11 moon landing occurred on July 20, 1969, with Neil Armstrong and Buzz Aldrin becoming the first humans to walk on the lunar surface.\"\n",
    "ai_claim = \"Humans first walked on the moon in 1969.\"\n",
    "ai_false_claim = \"The first moon landing happened in 1975.\"\n",
    "\n",
    "print(\"Testing true claim:\")\n",
    "status, conf = verify_claim(evidence_text, ai_claim)\n",
    "print(f\"Claim: '{ai_claim}' -> Status: {status} (Confidence: {conf:.2f})\")\n",
    "\n",
    "print(\"\\nTesting false claim:\")\n",
    "status, conf = verify_claim(evidence_text, ai_false_claim)\n",
    "print(f\"Claim: '{ai_false_claim}' -> Status: {status} (Confidence: {conf:.2f})\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_nli_lora.ipynb')

with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)
print("Notebook created successfully.")
