import argparse
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='../../result/results_short.csv', help='Input CSV produced by short_eval.py')
    parser.add_argument('--out_dir', type=str, default='../../result', help='Directory to write figures')
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), args.out_dir))
    os.makedirs(out_dir, exist_ok=True)

    plt.figure()
    sns.barplot(data=df, x='scheme', y='qoe', errorbar='sd')
    plt.ylabel('QoE (higher is better, waste-aware)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'qoe_bar.png'))

    if 'qoe_pure' in df.columns:
        plt.figure()
        sns.barplot(data=df, x='scheme', y='qoe_pure', errorbar='sd')
        plt.ylabel('QoE_pure (original Pensieve)')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'qoe_pure_bar.png'))

    plt.figure()
    sns.boxplot(data=df, x='scheme', y='rebuf_pct')
    plt.ylabel('Rebuffer (%)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'rebuf_box.png'))

    plt.figure()
    sns.boxplot(data=df, x='scheme', y='waste_pct')
    plt.ylabel('Waste (%)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'waste_box.png'))

    print(f"Saved figures to {out_dir}")


if __name__ == '__main__':
    main()
