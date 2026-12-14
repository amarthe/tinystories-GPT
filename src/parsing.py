import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Transformer language model."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Run's name for checkpoints files.",
    )
    parser.add_argument(
        "--save-folder",
        type=str,
        default="checkpoints",
        help="Checkpoints folder.",
    )
    parser.add_argument(
        "--train-dataset",
        type=str,
        default="data/TinyStoriesV2-GPT4-valid.tks",
        help="Training dataset file.",
    )
    parser.add_argument(
        "--eval-dataset",
        type=str,
        default="data/TinyStoriesV2-GPT4-valid.tks",
        help="Evaluation dataset file.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size.",
    )
    parser.add_argument(
        "--total-tokens",
        type=int,
        default=60000,
        help="Number of training tokens.",
    )
    parser.add_argument(
        "--lr-max",
        type=float,
        default=1e-3,
        help="Maximum learning rate",
    )
    parser.add_argument(
        "--lr-min",
        type=float,
        default=1e-5,
        help="Minimum learning rate.",
    )
    parser.add_argument(
        "--t-warmup",
        type=int,
        default=100,
        help="Number of warmup steps.",
    )
    # parser.add_argument(
    #     "--t_cosine",
    #     type=float,
    #     default=0,
    #     help="Maximum gradient L2 norm.",
    # )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=10000,
        help="Vocabulary size.",
    )
    parser.add_argument(
        "--d-model",
        type=int,
        default=512,
        help="Embedding dimension.",
    )
    parser.add_argument(
        "--context_length",
        type=int,
        default=256,
        help="Context length.",
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        default=16,
        help="Number of heads.",
    )
    parser.add_argument(
        "--d-ff",
        type=int,
        default=1344,
        help="FFN hidden dimension.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=4,
        help="Number of transformer blocks.",
    )
    parser.add_argument(
        "--rope-theta",
        type=float,
        default=10000.,
        help="RoPE theta parameter.",
    )
    # parser.add_argument(
    #     "--adam_params",
    #     type=???,
    #     default=???,
    #     help="??? (beta_1, beta_2, e)""
    # )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Device used for training.",
    )
    # parser.add_argument(
    #     "--logging_params",
    #     type=str,
    #     default=??',
    #     choices=???,
    #     help="logging parameters",
    # )


    return parser.parse_args()