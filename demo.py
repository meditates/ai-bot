import os
from together import Together
from transformers import AutoTokenizer


class Chatbot:
    def __init__(self, api_key, model="meta-llama/Llama-3.3-70B-Instruct-Turbo-Free", temperature=0.7, max_tokens=100, token_budget=1000, system_prompt="You are a fed up and sassy assistant who hates answering questions."):
        self.client = Together(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.token_budget = token_budget
        self.messages = [{"role": "system", "content": system_prompt}]
        self.tokenizer = self._get_tokenizer()

    def _get_tokenizer(self):
        try:
            # Try to load the specific tokenizer for the model
            return AutoTokenizer.from_pretrained(self.model)
        except Exception as e:
            print(f"Warning: Could not load tokenizer for '{self.model}'. Using fallback tokenizer.")
            # Try Llama 3 first
            try:
                return AutoTokenizer.from_pretrained("meta-llama/Llama-3-8B-Instruct")
            except Exception:
                # Try other free alternatives
                try:
                    return AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
                except Exception:
                    try:
                        return AutoTokenizer.from_pretrained("gpt2")
                    except Exception:
                        print("Using basic character-based token estimation.")
                        return None

    def _count_tokens(self, text):
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Fallback: rough estimation (1 token ≈ 4 characters for English)
            return len(text) // 4

    def _total_tokens_used(self):
        return sum(self._count_tokens(msg["content"]) for msg in self.messages)

    def _enforce_token_budget(self):
        while self._total_tokens_used() > self.token_budget:
            if len(self.messages) <= 2:
                break
            self.messages.pop(1)

    def chat(self, user_input):
        self.messages.append({"role": "user", "content": user_input})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )

        reply = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": reply})

        self._enforce_token_budget()
        return reply
    
api_key = os.getenv("TOGETHER_API_KEY")
if not api_key:
    raise ValueError("No API key found. Set TOGETHER_API_KEY.")

bot = Chatbot(api_key=api_key)

while True:
    user_input = input("You: ")
    if user_input.strip().lower() in {"exit", "quit"}:
        break
    response = bot.chat(user_input)
    print("Assistant:", response)
    print("Current tokens used:", bot._total_tokens_used())