from src.architecture_blocs import Transformer
from src.utils import softmax
import torch
from src.tokenizer import Tokenizer

#TODO: add a batched version

def sample_token(model: Transformer, prompt: torch.Tensor, temperature: float = 1., top_p: float = 0.9) -> torch.Tensor:
    """Given a prompt, samples the following token."""

    # Compute initial probabilities
    with torch.no_grad():
       logits = model(prompt.to(model.device))    
    probs = softmax(logits[-1], -1, temperature)

    # Top p sampling
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    prob_sum = sorted_probs.cumsum(-1)
    prob_sum[0] = -torch.inf #Ensure the first token is selected

    new_probs = torch.where(prob_sum < top_p, sorted_probs, 0.)
    new_token = sorted_idx[torch.multinomial(new_probs, 1)]

    return new_token
   

def infer_model(model: Transformer, prompt: torch.Tensor, end_token:int = 0, n_max_tokens: int = 128, temperature: float = 1, top_p: float = 0.9):
    """Complete the prompt until the context_length is reached, n_max_tokens has been generated, or the end_totken has been sampled."""

    new_token = torch.tensor([-1], device=model.device)
    nb_token = 0

    while ((new_token.item() != end_token) and (prompt.size(0) < model.context_length) and (nb_token < n_max_tokens)):
        new_token = sample_token(model, prompt, temperature, top_p)
        prompt = torch.cat([prompt, new_token])
        nb_token += 1

    return prompt

def complete_prompt(model: Transformer, 
                    tokenizer: Tokenizer, 
                    prompt: str,
                    n_max_tokens: int = 128, 
                    temperature: float = 1, 
                    top_p_sampling: float = 0.9):

  tokenized_prompt = torch.tensor(tokenizer.encode(prompt), device=model.device)
  end_token = 256
  model_output = infer_model(model, tokenized_prompt, end_token, n_max_tokens, temperature, top_p_sampling)
  return tokenizer.decode(model_output.tolist())