import argparse
from pathlib import Path

from model import ModelConfig, default_parameters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/example.csv")
    args = p.parse_args()

    cfg = ModelConfig()
    landuses, forests = default_parameters()

    # Example run
    from model import run_scenario
    df = run_scenario(cfg, landuses, forests, scenario="D", zone="Gotaland", bonitet_from=10, bonitet_to=10)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
