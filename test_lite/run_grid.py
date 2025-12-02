import os
import subprocess
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]  # pensieve/
RESULT_ROOT = BASE_DIR / "result"
TEST_DIR = Path(__file__).resolve().parent
SHORT_EVAL = TEST_DIR / "short_eval.py"
PLOT_SCRIPT = TEST_DIR / "plot_short_results.py"


CONFIGS = [
    {"quality_scale": 10.0, "rebuf": 2.5, "waste": 0.1},
    {"quality_scale": 9.0, "rebuf": 2.5, "waste": 0.15},
    {"quality_scale": 8.0, "rebuf": 2.5, "waste": 0.2},
    {"quality_scale": 10.0, "rebuf": 3.0, "waste": 0.1},
    {"quality_scale": 10.0, "rebuf": 2.0, "waste": 0.1},
    {"quality_scale": 12.0, "rebuf": 2.5, "waste": 0.05},
    {"quality_scale": 8.0, "rebuf": 3.0, "waste": 0.15},
    {"quality_scale": 9.0, "rebuf": 2.0, "waste": 0.2},
    {"quality_scale": 11.0, "rebuf": 2.5, "waste": 0.1},
    {"quality_scale": 10.0, "rebuf": 2.5, "waste": 0.05},
]

BITRATES = ["120", "220", "360", "550", "850", "1200"]
TRACE_LIMIT = 5
NUM_CLIPS = 10


def run_command(cmd, cwd=None):
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def main():
    for idx, cfg in enumerate(CONFIGS, start=1):
        out_dir = RESULT_ROOT / str(idx)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "results_short.csv"
        cmd_eval = [
            "python",
            str(SHORT_EVAL),
            "--seeds", "0",
            "--num_clips", str(NUM_CLIPS),
            "--output", str(csv_path),
            "--bitrates", *BITRATES,
            "--quality_scale", str(cfg["quality_scale"]),
            "--rebuf_penalty", str(cfg["rebuf"]),
            "--smooth_penalty", "0.8",
            "--waste_penalty", str(cfg["waste"]),
            "--trace_limit", str(TRACE_LIMIT),
        ]
        run_command(" ".join(cmd_eval), cwd=TEST_DIR)

        cmd_plot = ["python", str(PLOT_SCRIPT), "--csv", str(csv_path), "--out_dir", str(out_dir)]
        run_command(" ".join(cmd_plot), cwd=TEST_DIR)
        print(f"Completed config {idx} -> {out_dir}")


if __name__ == "__main__":
    main()
