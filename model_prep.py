from datasets import load_dataset

def prepare_financial_data():
    print("--- Downloading Financial QA Dataset ---")

    dataset = load_dataset("gbharti/finance-alpaca" , split="train")

    print(f"Success! Downloaded {len(dataset)} financial examples")

    # We only need a small subset for our LoRA fine-tuning proof-of-concept
    small_dataset = dataset.select(range(500))

    # Let's look at the first example to understand the structure
    sample = small_dataset[0]

    print("\n--- Raw Data Structure ---")
    print(f"Instruction: {sample['instruction']}")
    print(f"Input Context: {sample['input']}")
    print(f"Expert Output: {sample['output']}")

    # Function to format data into a single prompt for the LLM
    def format_prompt(example):
        text = f"User: {example['instruction']} {example['input']} \nAgent: {example['output']}"
        return {"formatted_prompt" : text}
    
    formatted_dataset = small_dataset.map(format_prompt)

    print("\n--- How AI will see it ---")
    print(formatted_dataset[0]['formatted_prompt'])

    return formatted_dataset

if __name__ == '__main__':
    prepare_financial_data()