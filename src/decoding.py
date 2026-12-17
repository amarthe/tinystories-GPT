from src.basic_blocs import Transformer
from src.utils import softmax
import torch
from src.tokenizer import Tokenizer

#TODO: add the top-p-sampling

def decode(model: Transformer, prompt: list[int], end_token:int = 0, n_max_tokens: int = 128, temperature: float = 1, top_p_sampling: float = 0.9):

    new_token = -1
    nb_token = 0

    while ((new_token != end_token) and (len(prompt) < model.context_length) and (nb_token < n_max_tokens)):
        input = torch.tensor(prompt, device=model.device)
        with torch.no_grad():
          logits = model(input)
        probabilities = softmax(logits[-1], -1, temperature)
        new_token = int(torch.distributions.multinomial.Multinomial(1, probabilities).sample().argmax().item())

        prompt.append(new_token)
        nb_token += 1


    return prompt

def complete_prompt(model: Transformer, 
                    tokenizer: Tokenizer, 
                    prompt: str,
                    n_max_tokens: int = 128, 
                    temperature: float = 1, 
                    top_p_sampling: float = 0.9):

  tokenized_prompt = tokenizer.encode(prompt)
  end_token = 256
  model_output = decode(model, tokenized_prompt, end_token, n_max_tokens, temperature, top_p_sampling)
  return tokenizer.decode(model_output)
