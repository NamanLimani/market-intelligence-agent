import torch 
from transformers import AutoModelForCausalLM , AutoTokenizer
from peft import PeftModel

def chat():
    print("---1. Loading Base Model and Tokenizer ---")
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id , device_map = device)

    print("---2. Attaching Financial LoRA Adapter ---")
    adapter_path = "./financial_agent_model/final_adapters"

    # This combines the base model with your custom financial training
    model = PeftModel.from_pretrained(base_model , adapter_path)

    print("\n=================================================")
    print(" Financial AI Agent Ready! Type 'exit' to quit.")
    print("=================================================\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Shutting down agent ...")
            break

        # We must format the prompt exactly how we trained it!
        prompt = f"User: {user_input}\nAgent:"
        inputs = tokenizer(prompt , return_tensors = "pt").to(device)

        print("Agent Thinking...")

        # Generate the response
        outputs = model.generate(
            **inputs ,
            max_new_tokens = 100,# Limit response to 100 words so it's fast
            temperature = 0.7, # 0.0 is robotic, 1.0 is highly creative
            do_sample = True,
            pad_token_id = tokenizer.eos_token_id
        )

        # Decode the output from AI numbers back to English text
        response = tokenizer.decode(outputs[0] , skip_special_tokens=True)

        # Clean up the output so it only shows the new generated text
        agent_reply = response.replace(prompt , "").strip()
        print(f"Agent: {agent_reply}\n")

if __name__ == '__main__':
    chat()