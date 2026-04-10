import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM , AutoTokenizer 
from peft import LoraConfig , get_peft_model
from trl import SFTTrainer , SFTConfig

def format_prompt(example):
    """Formats the data for the trainer."""
    text = f"User: {example['instruction']} {example['input']} \nAgent: {example['output']}"
    return {"text" : text}

def run_lora_finetuning():
    print("---1. Loading Dataset ---")
    dataset = load_dataset("gbharti/finance-alpaca" , split='train').select(range(500))
    dataset = dataset.map(format_prompt)


    print("---2. Loading Base Model (TinyLlama)")
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    # Check if Apple Silicon GPU (MPS) is available, otherwise use CPU
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map = device
    )

    print("---3. Configuring LoRA Adapter ---")
    peft_config = LoraConfig(
        r=8, # Size of the adapter matrices
        lora_alpha=16, # Scaling factor
        target_modules=["q_proj" , "v_proj"], # Specific layers we are modifying
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # Attach adapters to the model
    model = get_peft_model(model , peft_config)
    model.print_trainable_parameters()

    print("---4. Start Training Loop ---")
    training_args = SFTConfig(
        output_dir="./financial_agent_model",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_steps=15,
        learning_rate=2e-4,
        logging_steps=5,
        optim="adamw_torch",
        dataset_text_field="text",
        max_length = 256,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args
    )

    trainer.train()

    print("---5. Saving the Fine Tune Model ---")
    trainer.model.save_pretrained("./financial_agent_model/final_adapters")
    print("Success! Your financial AI expert is born.")

if __name__ == '__main__':
    run_lora_finetuning()