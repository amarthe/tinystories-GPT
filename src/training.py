from src.parsing import parse_args
import argparse
import numpy as np
from src.architecture_blocs import Transformer
from src.utils import cosine_schedule, get_batch, cross_entropy, save_checkpoint, gradient_clipping, load_checkpoint
from src.optimizer import AdamW
import torch
from tqdm.auto import tqdm
from dataclasses import dataclass
import json
import logging
import sys
import pathlib
from typing import Optional
import wandb

#TODO: resume from checkpoint

@dataclass
class TrainingArgs:
    # Data parameters
    train_dataset: str = "data/TinyStoriesV2-GPT4-train.tks"
    eval_dataset: str = "data/TinyStoriesV2-GPT4-valid.tks"

    # Model parameters
    d_model: int = 512
    num_heads: int = 16
    d_ff: int = 1344
    num_layers: int = 4
    rope_theta: float = 10000.0
    context_length: int = 256
    vocab_size: int = 10000

    # Optimizer parameters
    lr: float = 1e-2
    lr_min: float = 1e-4
    t_cosine: int | None = 10000
    t_warmup: int = 100
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.1
    gradient_clip: float | None = None

    # Training Parameters
    total_tokens: int = 327680000
    batch_size: int = 128

    # Eval Parameters
    eval_interval: int = 100
    eval_steps: int = 20

    # Load from checkpoint
    from_checkpoint:  Optional[str] = None

    # Logging and saving parameters
    checkpoint_interval: int = 10000
    run_name: str = "default_run"
    save_folder: str = "./checkpoints"

    # Wandb parameters
    use_wandb: bool = False
    wandb_project: str = "Transformer-Tinystories"
    wandb_run_name: Optional[str] = None

    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def from_json(cls, json_path: str) -> "TrainingArgs":
        with open(json_path, 'r') as f:
            data = json.load(f)
        return cls(**data)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "TrainingArgs":
        return cls(
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            rope_theta=args.rope_theta,
            context_length=args.context_length,
            vocab_size=args.vocab_size,
            train_dataset=args.train_dataset,
            eval_dataset=args.eval_dataset,
            total_tokens=args.total_tokens,
            batch_size=args.batch_size,
            run_name=args.run_name,
            save_folder=args.save_folder
        )

    def to_json(self, json_path: str) -> None:
        with open(json_path, 'w') as f:
            json.dump(self.__dict__, f, indent=4)

class Trainer:

    def __init__(self, args: TrainingArgs):
        self.args = args

        self.train_dataset = np.memmap(args.train_dataset, dtype=np.uint16)
        self.eval_dataset = np.memmap(args.eval_dataset, dtype=np.uint16)

        self.model = Transformer(vocab_size=args.vocab_size,
                            context_length=args.context_length,
                            d_model=args.d_model, 
                            num_heads= args.num_heads,
                            d_ff= args.d_ff,
                            num_layers=args.num_layers,
                            rope_theta=args.rope_theta,
                            device=args.device,
                            dtype=torch.float32)

        self.optimizer = AdamW(self.model.parameters(),
                        lr=args.lr,
                        betas=(args.beta1, args.beta2),
                        weight_decay=args.weight_decay,
                        eps=1e-8)

        self.start_step = load_checkpoint(args.from_checkpoint, self.model, self.optimizer) if args.from_checkpoint is not None else 0

        self.train_losses = []
        self.eval_losses = []
        self.lr_history = []

        # save_folder
        pathlib.Path(args.save_folder).mkdir(parents=True, exist_ok=True)

        # Setup logging
        self.logger = self._setup_logging()

        # Setup Wandb
        self.use_wandb = args.use_wandb
        if self.use_wandb:
          self.wandb_project = args.wandb_project
          self.wandb_run_name = args.wandb_run_name
          if self.wandb_run_name is None:
            self.wandb_run_name = args.run_name
          self.wandb_config = {
              "lr_max": args.lr,
              "lr_min": args.lr_min,
              "t_warmup": args.t_warmup,
              "t_cosine": args.t_cosine,
              "batch_size": args.batch_size,
              "total_tokens": args.total_tokens,
              "eval_interval": args.eval_interval,
              "eval_steps": args.eval_steps,
          }

    def _setup_logging(self) -> logging.Logger:

        logger = logging.getLogger("Trainer")
        logger.setLevel(logging.INFO)

        # Clear existing handlers
        logger.handlers.clear()

        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        filename = f"{self.args.run_name}_training.log"
        self.log_file_path = f"{self.args.save_folder}/{filename}"

        file_handler = logging.FileHandler(self.log_file_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        return logger

    def train(self):
        # Get important parameters
        total_tokens = self.args.total_tokens
        batch_size = self.args.batch_size
        context_length = self.args.context_length
        number_passes = (total_tokens // (batch_size*context_length)) + 1
        t_cosine = number_passes if self.args.t_cosine is None else self.args.t_cosine    
        gradient_clip = self.args.gradient_clip

        # Debug tool
        torch.autograd.set_detect_anomaly(True, check_nan=False)

        # Wandb
        if self.use_wandb:
          run = wandb.init(project=self.wandb_project, name=self.wandb_run_name, config=self.wandb_config) #TODO : modify for the resume from checkpoint?

        progress_bar = tqdm(range(self.start_step, number_passes))
        for i in progress_bar:

            # Update lr according to the scheduler
            lr = cosine_schedule(i, self.args.lr, self.args.lr_min, self.args.t_warmup, t_cosine)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            self.lr_history.append(lr)

            # Fetch a batch of data
            inputs, targets = get_batch(self.train_dataset, batch_size, context_length, device=self.args.device)

            # Forward pass
            logits = self.model(inputs)
            loss = cross_entropy(logits, targets)

            # Optimization step
            loss.backward()
            if gradient_clip is not None:
                gradient_clipping(self.model.parameters(), gradient_clip)
            self.optimizer.step()
            self.optimizer.zero_grad()

            progress_bar.set_postfix({'loss': f"{loss.item():.4f}", 'lr': f"{lr:.2e}"})

            # Eval and Logging
            if i% self.args.eval_interval == 0:

                with torch.no_grad():
                    self.model.eval()

                    eval_loss_samples = []
                    train_loss_samples = []

                    for j in range(self.args.eval_steps):

                        # Eval loss
                        inputs, targets = get_batch(self.eval_dataset, batch_size, context_length, self.args.device)
                        eval_loss_samples.append(cross_entropy(self.model(inputs), targets))

                        # Train loss
                        inputs, targets = get_batch(self.train_dataset, batch_size, context_length, self.args.device)
                        train_loss_samples.append(cross_entropy(self.model(inputs), targets))

                    # Record 
                    eval_loss = torch.mean(torch.tensor(eval_loss_samples))
                    self.eval_losses.append(eval_loss.item())
                    train_loss = torch.mean(torch.tensor(train_loss_samples))
                    self.train_losses.append(train_loss.item())
                    perplexity = torch.exp(eval_loss)

                    self.logger.info(f"Step {i}: train_loss={train_loss:.4f}, eval_loss={eval_loss:.4f}, lr={lr:.2e}")
                    if self.use_wandb:
                      run.log({"train_loss": train_loss, "eval_loss": eval_loss, "perplexity": perplexity.item()})

                    self.model.train()

            # Checkpointing
            if i % self.args.checkpoint_interval == 0:
                run_name = "" if len(self.args.run_name) == 0 else "_" + self.args.run_name + "_"
                save_checkpoint(self.model, self.optimizer, i, self.args.save_folder + run_name + str(i) + ".ckp")

        if self.use_wandb:
            run.finish()