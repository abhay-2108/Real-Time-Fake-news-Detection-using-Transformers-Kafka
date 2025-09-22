import ollama
import pandas as pd
import random
from tqdm import tqdm
import os
import re

# --- Step 1: Define the function to generate new samples using few-shot prompting ---
def generate_new_sample_with_ollama(examples, model_name="mistral:7b"):
    """
    Generates a new, synthetic data sample by showing the LLM a few examples.

    Args:
        examples (pd.DataFrame): A few sample rows from the original dataset.
        model_name (str): The name of the Ollama model to use.

    Returns:
        tuple: A tuple containing the (text, label) of the new sample, or (None, None) if failed.
    """
    # Construct the few-shot prompt with clear instructions
    prompt_examples = ""
    for _, row in examples.iterrows():
        # Clean the example text to avoid confusing the model with HTML tags etc.
        clean_example_text = re.sub(r'<.*?>', ' ', str(row['text'])).strip()
        prompt_examples += f"{clean_example_text},{row['label']}\n"

    prompt = f"""താഴെ കാണുന്ന ഉദാഹരണങ്ങൾ പോലെ, ഒരു പുതിയ മലയാള വാർത്തയും അതിൻ്റെ വർഗ്ഗീകരണവും ('Fake' അല്ലെങ്കിൽ 'original') നിർമ്മിക്കുക. വാർത്തയും വർഗ്ഗീകരണവും കോമ (,) ഉപയോഗിച്ച് വേർതിരിക്കുക. മറ്റ് വിശദീകരണങ്ങളോ ആമുഖങ്ങളോ നൽകരുത്.

ഉദാഹരണങ്ങൾ:
{prompt_examples}
പുതിയത്:"""

    try:
        response = ollama.generate(
            model=model_name,
            prompt=prompt,
            stream=False,
            options={"temperature": 1.1, "num_predict": 100} # Higher temperature for creativity
        )
        
        # --- Robustly parse the generated output ---
        generated_string = response['response'].strip()
        
        # Take the last non-empty line, as the model might add explanations before it
        last_line = next((line for line in reversed(generated_string.split('\n')) if line.strip()), None)

        if not last_line:
            return None, None

        # Use rsplit to handle cases where the news text itself contains a comma
        parts = last_line.rsplit(',', 1)
        
        if len(parts) == 2:
            new_text = parts[0].strip()
            new_label = parts[1].strip()
            
            # Validate the label to ensure it's one of the expected values
            if new_label in ['Fake', 'original']:
                # Further clean the text to remove potential quotes
                if new_text.startswith('"') and new_text.endswith('"'):
                    new_text = new_text[1:-1]
                
                # Ensure the generated text is not empty
                if new_text:
                    return new_text, new_label

    except Exception as e:
        print(f"\nError during Ollama API call or parsing: {e}")
    
    return None, None # Return None if generation or parsing fails

# --- Step 2: Load dataset ---
try:
    train_df = pd.read_csv("Task-1_trainset.csv")
    train_df.dropna(subset=['text', 'label'], inplace=True)
    print(f"Original training dataset size: {len(train_df)} samples")
except Exception as e:
    print(f"Error loading 'Task-1_trainset.csv': {e}")
    exit()

# --- Step 3 & 4: Generate new data and append to CSV file incrementally ---
num_samples_to_generate = 200
num_examples_per_prompt = 5 # How many examples to show the model each time
new_train_file = "Task-1_trainset_generated_synthetic_200.csv"

# Remove the old file if it exists to start fresh
if os.path.exists(new_train_file):
    os.remove(new_train_file)

header_written = False
total_generated_count = 0

print(f"Starting generation of {num_samples_to_generate} new synthetic samples using '{'mistral:7b'}'...")
with tqdm(total=num_samples_to_generate, desc="Generating Synthetic Data") as pbar:
    while total_generated_count < num_samples_to_generate:
        # Randomly select a few examples from the original data
        example_rows = train_df.sample(n=num_examples_per_prompt)
        
        # Generate a new sample based on these examples
        new_text, new_label = generate_new_sample_with_ollama(example_rows, model_name="mistral:7b")

        # If a valid new sample was created, save it
        if new_text and new_label:
            temp_df = pd.DataFrame({'text': [new_text], 'label': [new_label]})
            
            # Append the new sample to the CSV file
            temp_df.to_csv(new_train_file, mode='a', header=not header_written, index=False, encoding='utf-8')
            
            header_written = True
            total_generated_count += 1
            pbar.update(1) # Update the progress bar

print(f"\nGeneration complete.")
print(f"Total new synthetic samples generated: {total_generated_count}")
print(f"Saved to '{new_train_file}'.")