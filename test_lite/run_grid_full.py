import os
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]  # pensieve/
SIM_DIR = BASE_DIR / "pensieve_lite" / "sim_lite"
TEST_DIR = Path(__file__).resolve().parent
RESULT_ROOT = BASE_DIR / "result"

CONFIGS = [
    {"name": "cfg1", "quality_scale": 10.0, "rebuf": 2.5, "waste": 0.1},
    {"name": "cfg2", "quality_scale": 9.0, "rebuf": 2.5, "waste": 0.15},
    {"name": "cfg3", "quality_scale": 8.0, "rebuf": 2.5, "waste": 0.2},
    {"name": "cfg4", "quality_scale": 10.0, "rebuf": 3.0, "waste": 0.1},
    {"name": "cfg5", "quality_scale": 10.0, "rebuf": 2.0, "waste": 0.1},
    {"name": "cfg6", "quality_scale": 12.0, "rebuf": 2.5, "waste": 0.05},
    {"name": "cfg7", "quality_scale": 8.0, "rebuf": 3.0, "waste": 0.15},
    {"name": "cfg8", "quality_scale": 9.0, "rebuf": 2.0, "waste": 0.2},
    {"name": "cfg9", "quality_scale": 11.0, "rebuf": 2.5, "waste": 0.1},
    {"name": "cfg10", "quality_scale": 10.0, "rebuf": 2.5, "waste": 0.05},
]

BITRATES = "120,220,360,550,850,1200"
BITRATES_LIST = BITRATES.split(',')
MAX_EPOCH = "100"
TRACE_LIMIT = 5
NUM_CLIPS = 10


def run(cmd, env=None, cwd=None):
    subprocess.run(cmd, shell=True, check=True, env=env, cwd=cwd)


def train(config, kind):
    # kind: "lite" or "base"
    script = "multi_agent_lite.py" if kind == "lite" else "multi_agent_base.py"
    summary_dir = SIM_DIR / f"results_{config['name']}_{kind}"
    summary_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PENSIEVE_BITRATES"] = BITRATES
    env["PENSIEVE_QUALITY_SCALE"] = str(config["quality_scale"])
    env["PENSIEVE_REBUF"] = str(config["rebuf"])
    env["PENSIEVE_SMOOTH"] = "0.8"
    env["PENSIEVE_WASTE"] = str(config["waste"])
    env["PENSIEVE_MAX_EPOCH"] = MAX_EPOCH
    env["PENSIEVE_SUMMARY_DIR"] = str(summary_dir)
    cmd = f"python {script}"
    run(cmd, env=env, cwd=SIM_DIR)
    # pick latest checkpoint
    ckpts = sorted(summary_dir.glob("nn_model_ep_*.ckpt.index"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {summary_dir}")
    latest = ckpts[-1].name.replace(".index", "")
    return summary_dir / latest


def eval_config(config, model_lite, model_base, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results_short.csv"
    env = os.environ.copy()
    cmd = [
        "python",
        str(TEST_DIR / "short_eval.py"),
        "--seeds", "0",
        "--num_clips", str(NUM_CLIPS),
        "--trace_limit", str(TRACE_LIMIT),
        "--output", str(csv_path),
        "--bitrates", *BITRATES_LIST,
        "--quality_scale", str(config["quality_scale"]),
        "--rebuf_penalty", str(config["rebuf"]),
        "--smooth_penalty", "0.8",
        "--waste_penalty", str(config["waste"]),
        "--nn_model_lite", str(model_lite),
        "--nn_model_base", str(model_base),
    ]
    run(" ".join(cmd), env=env, cwd=TEST_DIR)
    plot_cmd = [
        "python",
        str(TEST_DIR / "plot_short_results.py"),
        "--csv", str(csv_path),
        "--out_dir", str(out_dir),
    ]
    run(" ".join(plot_cmd), env=env, cwd=TEST_DIR)


def main():
    for cfg in CONFIGS:
        out_dir = RESULT_ROOT / cfg["name"]
        model_lite = train(cfg, "lite")
        model_base = train(cfg, "base")
        eval_config(cfg, model_lite, model_base, out_dir)
        print(f"Completed {cfg['name']} -> {out_dir}")


if __name__ == "__main__":
    main()
