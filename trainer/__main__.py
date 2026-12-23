"""Train both Vivian styles from German speech and export a separate Rust voice."""

import argparse
from pathlib import Path


def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return count


def train(args):
    import torch

    from tools.export import Vivian, default_model, export

    from .alignment import align, train_aligner
    from .checkpoint import initialize, pack
    from .data import load_corpus
    from .train import train_adapter, train_voice

    torch.set_num_threads(args.threads)
    output = args.output
    if output.exists():
        raise ValueError(f"{output} already exists. Choose a new run directory.")
    base = Vivian(args.initial_model or default_model())
    voice, adapter, head = initialize(base, args.scratch, args.decoder)
    training, dev = load_corpus(args.corpus, base)

    output.mkdir(parents=True)
    aligner = train_aligner(training, dev, base.vocab, args.align_epochs, output)
    align(aligner, training + dev)
    train_adapter(
        adapter, head, training, dev, args.adapter_steps, output, scratch=args.scratch
    )
    epoch = train_voice(
        voice, training, dev, base.vocab, args.epochs, output, scratch=args.scratch
    )

    archive = output / "vivian-int8.npz"
    pack(archive, base.vocab, epoch, voice, adapter, head)
    assets = output / "assets"
    assets.mkdir()
    export(assets, archive)
    print(f"Selected voice epoch {epoch}. Wrote {archive} and {assets}.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "corpus", type=Path, help="Directory with train.jsonl, dev.jsonl and WAV files"
    )
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    init = parser.add_mutually_exclusive_group()
    init.add_argument(
        "--initial-model",
        type=Path,
        help="Continue from an INT8 NPZ instead of the bundled model",
    )
    init.add_argument(
        "--scratch",
        action="store_true",
        help="Randomly initialize the text model and adapter, keeping the frozen head",
    )
    parser.add_argument(
        "--decoder",
        type=Path,
        help="Use the original full-precision Paradee 8M v1.2 decoder.pt",
    )
    parser.add_argument(
        "--align-epochs", type=positive, default=32, help="CTC aligner epochs"
    )
    parser.add_argument(
        "--adapter-steps", type=positive, default=720, help="Adapter optimization steps"
    )
    parser.add_argument(
        "--epochs", type=positive, default=14, help="Acoustic model epochs"
    )
    parser.add_argument(
        "--threads", type=positive, default=2, help="CPU threads for PyTorch"
    )
    args = parser.parse_args()
    try:
        train(args)
    except (ValueError, OSError, KeyError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
