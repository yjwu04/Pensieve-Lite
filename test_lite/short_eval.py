import argparse
import os
import sys
import csv
import itertools
import glob
import numpy as np
import tensorflow as tf

sys.path.append('../sim_lite')
import env_lite as env
import a3c_lite as a3c
import load_trace
from dwell_gen import sample_dwell_times
import a3c_base


DEFAULT_BITRATES = [120, 220, 360, 550, 850, 1200]
VIDEO_BIT_RATE = DEFAULT_BITRATES[:]  # will be overridden per run
A_DIM = len(VIDEO_BIT_RATE)
S_INFO_LITE = 8
S_INFO_PENSIEVE = 6
S_LEN = 8
BUFFER_NORM_FACTOR = 10.0
CHUNK_TIL_VIDEO_END_CAP = 30.0
M_IN_K = 1000.0
DEFAULT_QUALITY_SCALE = 10.0
DEFAULT_REBUF_PENALTY = 2.5
DEFAULT_SMOOTH_PENALTY = 0.8
DEFAULT_WASTE_PENALTY = 0.1
DEFAULT_QUALITY = 1
RAND_RANGE = 1000000
MPC_FUTURE_CHUNK_COUNT = 5


def make_schedule(num_clips, seed):
    rng = np.random.default_rng(seed)
    clip_durations = rng.uniform(env.MIN_CLIP_DURATION, env.MAX_CLIP_DURATION, size=num_clips)
    dwell_times = sample_dwell_times(num_clips, seed=seed)
    return clip_durations, dwell_times


def build_env(all_cooked_time, all_cooked_bw, seed, clip_durations, dwell_times):
    return env.Environment(
        all_cooked_time=all_cooked_time,
        all_cooked_bw=all_cooked_bw,
        random_seed=seed,
        clip_durations=clip_durations,
        dwell_times=dwell_times,
    )


def compute_metrics(net_env, rewards, rewards_pure):
    qoe_total = float(np.sum(rewards))
    qoe_pure = float(np.sum(rewards_pure))
    rebuf_pct = 100.0 * net_env.session_rebuf_s / max(net_env.session_played_s + net_env.session_rebuf_s, 1e-6)
    waste_pct = 100.0 * net_env.session_waste_bytes / max(net_env.session_download_bytes, 1.0)
    watched_bytes = net_env.session_download_bytes - net_env.session_waste_bytes
    return {
        'qoe': qoe_total,
        'qoe_pure': qoe_pure,
        'rebuf_pct': rebuf_pct,
        'waste_pct': waste_pct,
        'download_bytes': net_env.session_download_bytes,
        'waste_bytes': net_env.session_waste_bytes,
        'watched_bytes': watched_bytes,
        'rebuffer_s': net_env.session_rebuf_s,
        'played_s': net_env.session_played_s,
    }


def run_pensieve_lite(all_cooked_time, all_cooked_bw, trace_name, seed, clip_durations, dwell_times, nn_model, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty):
    net_env = build_env(all_cooked_time, all_cooked_bw, seed, clip_durations, dwell_times)
    time_stamp = 0.0
    bit_rate = DEFAULT_QUALITY
    last_bit_rate = DEFAULT_QUALITY
    state = np.zeros((S_INFO_LITE, S_LEN))
    rewards = []
    rewards_pure = []
    clips_done = 0
    target_clips = len(clip_durations)

    tf.compat.v1.reset_default_graph()
    with tf.compat.v1.Session() as sess:
        actor = a3c.ActorNetwork(sess, state_dim=[S_INFO_LITE, S_LEN], action_dim=A_DIM, learning_rate=0.0001)
        critic = a3c.CriticNetwork(sess, state_dim=[S_INFO_LITE, S_LEN], learning_rate=0.001)
        sess.run(tf.compat.v1.global_variables_initializer())
        if nn_model:
            saver = tf.compat.v1.train.Saver()
            use_path = nn_model
            if os.path.isdir(nn_model) or not os.path.exists(nn_model + '.index'):
                latest = tf.train.latest_checkpoint(os.path.dirname(nn_model))
                if latest:
                    use_path = latest
                    print(f"[DEBUG] falling back to latest checkpoint {use_path}")
            print(f"[DEBUG] loading lite model from {use_path}")
            saver.restore(sess, use_path)

        while clips_done < target_clips:
            delay, sleep_time, buffer_size, rebuf, video_chunk_size, next_video_chunk_sizes, end_of_video, video_chunk_remain, waste_bytes = net_env.get_video_chunk(bit_rate)
            time_stamp += delay + sleep_time

            waste_mb = waste_bytes / 1e6
            reward = quality_scale * bitrate_set[bit_rate] / M_IN_K \
                - rebuf_penalty * rebuf \
                - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K \
                - waste_penalty * waste_mb
            rewards.append(reward)
            reward_pure = quality_scale * bitrate_set[bit_rate] / M_IN_K \
                - rebuf_penalty * rebuf \
                - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K
            rewards_pure.append(reward_pure)
            last_bit_rate = bit_rate

            state = np.roll(state, -1, axis=1)
            clip_duration = net_env.clip_durations[net_env.clip_idx]
            state[0, -1] = bitrate_set[bit_rate] / float(np.max(bitrate_set))
            state[1, -1] = buffer_size / BUFFER_NORM_FACTOR
            state[2, -1] = float(video_chunk_size) / max(float(delay), 1.0) / M_IN_K
            state[3, -1] = float(delay) / M_IN_K / BUFFER_NORM_FACTOR
            state[4, :A_DIM] = np.array(next_video_chunk_sizes) / M_IN_K / M_IN_K
            state[5, -1] = np.minimum(video_chunk_remain, CHUNK_TIL_VIDEO_END_CAP) / CHUNK_TIL_VIDEO_END_CAP
            state[6, -1] = net_env.clip_played_s / clip_duration
            dwell_ratio = min(net_env.dwell_pred, clip_duration) / clip_duration
            state[7, -1] = dwell_ratio

            action_prob = actor.predict(np.reshape(state, (1, S_INFO_LITE, S_LEN)))
            bit_rate = int(np.argmax(action_prob))

            if end_of_video:
                clips_done += 1

    metrics = compute_metrics(net_env, rewards, rewards_pure)
    return {'scheme': 'Pensieve-Lite', 'trace': trace_name, 'seed': seed,
            'qoe': metrics['qoe'], 'qoe_pure': metrics['qoe_pure'], 'rebuf_pct': metrics['rebuf_pct'], 'waste_pct': metrics['waste_pct'],
            'download_bytes': metrics['download_bytes'], 'waste_bytes': metrics['waste_bytes'],
            'watched_bytes': metrics['watched_bytes'], 'rebuffer_s': metrics['rebuffer_s'], 'played_s': metrics['played_s']}


def run_pensieve_base(all_cooked_time, all_cooked_bw, trace_name, seed, clip_durations, dwell_times, nn_model, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty):
    net_env = build_env(all_cooked_time, all_cooked_bw, seed, clip_durations, dwell_times)
    time_stamp = 0.0
    bit_rate = DEFAULT_QUALITY
    last_bit_rate = DEFAULT_QUALITY
    state = np.zeros((S_INFO_PENSIEVE, S_LEN))
    rewards = []
    rewards_pure = []
    clips_done = 0
    target_clips = len(clip_durations)

    tf.compat.v1.reset_default_graph()
    with tf.compat.v1.Session() as sess:
        actor = a3c_base.ActorNetwork(sess, state_dim=[S_INFO_PENSIEVE, S_LEN], action_dim=A_DIM, learning_rate=0.0001)
        critic = a3c_base.CriticNetwork(sess, state_dim=[S_INFO_PENSIEVE, S_LEN], learning_rate=0.001)
        sess.run(tf.compat.v1.global_variables_initializer())
        if nn_model:
            saver = tf.compat.v1.train.Saver()
            use_path = nn_model
            if os.path.isdir(nn_model) or not os.path.exists(nn_model + '.index'):
                latest = tf.train.latest_checkpoint(os.path.dirname(nn_model))
                if latest:
                    use_path = latest
                    print(f"[DEBUG] falling back to latest checkpoint {use_path}")
            print(f"[DEBUG] loading base model from {use_path}")
            saver.restore(sess, use_path)

        while clips_done < target_clips:
            delay, sleep_time, buffer_size, rebuf, video_chunk_size, next_video_chunk_sizes, end_of_video, video_chunk_remain, waste_bytes = net_env.get_video_chunk(bit_rate)
            time_stamp += delay + sleep_time

            waste_mb = waste_bytes / 1e6
            reward = quality_scale * bitrate_set[bit_rate] / M_IN_K \
                - rebuf_penalty * rebuf \
                - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K \
                - waste_penalty * waste_mb
            rewards.append(reward)
            reward_pure = quality_scale * bitrate_set[bit_rate] / M_IN_K \
                - rebuf_penalty * rebuf \
                - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K
            rewards_pure.append(reward_pure)
            last_bit_rate = bit_rate

            state = np.roll(state, -1, axis=1)
            state[0, -1] = bitrate_set[bit_rate] / float(np.max(bitrate_set))
            state[1, -1] = buffer_size / BUFFER_NORM_FACTOR
            state[2, -1] = float(video_chunk_size) / max(float(delay), 1.0) / M_IN_K
            state[3, -1] = float(delay) / M_IN_K / BUFFER_NORM_FACTOR
            state[4, :A_DIM] = np.array(next_video_chunk_sizes) / M_IN_K / M_IN_K
            state[5, -1] = np.minimum(video_chunk_remain, CHUNK_TIL_VIDEO_END_CAP) / CHUNK_TIL_VIDEO_END_CAP

            action_prob = actor.predict(np.reshape(state, (1, S_INFO_PENSIEVE, S_LEN)))
            bit_rate = int(np.argmax(action_prob))

            if end_of_video:
                clips_done += 1

    metrics = compute_metrics(net_env, rewards, rewards_pure)
    return {'scheme': 'Pensieve', 'trace': trace_name, 'seed': seed,
            'qoe': metrics['qoe'], 'qoe_pure': metrics['qoe_pure'], 'rebuf_pct': metrics['rebuf_pct'], 'waste_pct': metrics['waste_pct'],
            'download_bytes': metrics['download_bytes'], 'waste_bytes': metrics['waste_bytes'],
            'watched_bytes': metrics['watched_bytes'], 'rebuffer_s': metrics['rebuffer_s'], 'played_s': metrics['played_s']}


def run_bba(all_cooked_time, all_cooked_bw, trace_name, seed, clip_durations, dwell_times, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty):
    net_env = build_env(all_cooked_time, all_cooked_bw, seed, clip_durations, dwell_times)
    time_stamp = 0.0
    bit_rate = DEFAULT_QUALITY
    last_bit_rate = DEFAULT_QUALITY
    rewards = []
    rewards_pure = []
    clips_done = 0
    target_clips = len(clip_durations)
    RESEVOIR = 5
    CUSHION = 10

    while clips_done < target_clips:
        delay, sleep_time, buffer_size, rebuf, video_chunk_size, next_video_chunk_sizes, end_of_video, video_chunk_remain, waste_bytes = net_env.get_video_chunk(bit_rate)
        time_stamp += delay + sleep_time

        waste_mb = waste_bytes / 1e6
        reward = quality_scale * bitrate_set[bit_rate] / M_IN_K \
            - rebuf_penalty * rebuf \
            - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K \
            - waste_penalty * waste_mb
        rewards.append(reward)
        reward_pure = quality_scale * bitrate_set[bit_rate] / M_IN_K \
            - rebuf_penalty * rebuf \
            - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K
        rewards_pure.append(reward_pure)
        last_bit_rate = bit_rate

        if buffer_size < RESEVOIR:
            bit_rate = 0
        elif buffer_size >= RESEVOIR + CUSHION:
            bit_rate = A_DIM - 1
        else:
            bit_rate = int((A_DIM - 1) * (buffer_size - RESEVOIR) / float(CUSHION))

        if end_of_video:
            clips_done += 1

    metrics = compute_metrics(net_env, rewards, rewards_pure)
    return {'scheme': 'BBA', 'trace': trace_name, 'seed': seed,
            'qoe': metrics['qoe'], 'qoe_pure': metrics['qoe_pure'], 'rebuf_pct': metrics['rebuf_pct'], 'waste_pct': metrics['waste_pct'],
            'download_bytes': metrics['download_bytes'], 'waste_bytes': metrics['waste_bytes'],
            'watched_bytes': metrics['watched_bytes'], 'rebuffer_s': metrics['rebuffer_s'], 'played_s': metrics['played_s']}


def run_mpc(all_cooked_time, all_cooked_bw, trace_name, seed, clip_durations, dwell_times, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty):
    net_env = build_env(all_cooked_time, all_cooked_bw, seed, clip_durations, dwell_times)
    time_stamp = 0.0
    bit_rate = DEFAULT_QUALITY
    last_bit_rate = DEFAULT_QUALITY
    rewards = []
    rewards_pure = []
    clips_done = 0
    target_clips = len(clip_durations)
    CHUNK_COMBO_OPTIONS = list(itertools.product(range(len(bitrate_set)), repeat=MPC_FUTURE_CHUNK_COUNT))
    past_errors = []
    past_bandwidth_ests = []
    state = np.zeros((S_INFO_PENSIEVE, S_LEN))

    def get_chunk_size(quality, index):
        if index < len(net_env.video_size[quality]):
            return net_env.video_size[quality][index]
        return net_env.video_size[quality][-1]

    while clips_done < target_clips:
        delay, sleep_time, buffer_size, rebuf, video_chunk_size, next_video_chunk_sizes, end_of_video, video_chunk_remain, waste_bytes = net_env.get_video_chunk(bit_rate)
        time_stamp += delay + sleep_time

        waste_mb = waste_bytes / 1e6
        reward = quality_scale * bitrate_set[bit_rate] / M_IN_K \
            - rebuf_penalty * rebuf \
            - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K \
            - waste_penalty * waste_mb
        rewards.append(reward)
        reward_pure = quality_scale * bitrate_set[bit_rate] / M_IN_K \
            - rebuf_penalty * rebuf \
            - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K
        rewards_pure.append(reward_pure)
        last_bit_rate = bit_rate

        state = np.roll(state, -1, axis=1)
        state[0, -1] = bitrate_set[bit_rate] / float(np.max(bitrate_set))
        state[1, -1] = buffer_size / BUFFER_NORM_FACTOR
        state[2, -1] = rebuf
        state[3, -1] = float(video_chunk_size) / max(float(delay), 1.0) / M_IN_K
        state[4, -1] = np.minimum(video_chunk_remain, CHUNK_TIL_VIDEO_END_CAP) / CHUNK_TIL_VIDEO_END_CAP

        curr_error = 0
        if len(past_bandwidth_ests) > 0:
            curr_error = abs(past_bandwidth_ests[-1] - state[3, -1]) / float(state[3, -1])
        past_errors.append(curr_error)

        past_bandwidths = state[3, -5:]
        while len(past_bandwidths) > 0 and past_bandwidths[0] == 0.0:
            past_bandwidths = past_bandwidths[1:]
        if len(past_bandwidths) == 0:
            harmonic_bandwidth = 1
        else:
            harmonic_bandwidth = len(past_bandwidths) / np.sum(1 / past_bandwidths)

        error_window = past_errors[-5:] if len(past_errors) >= 5 else past_errors
        max_error = float(max(error_window)) if error_window else 0.0
        future_bandwidth = harmonic_bandwidth / (1 + max_error)
        past_bandwidth_ests.append(harmonic_bandwidth)

        last_index = int(CHUNK_TIL_VIDEO_END_CAP - video_chunk_remain)
        future_chunk_length = min(MPC_FUTURE_CHUNK_COUNT, env.TOTAL_VIDEO_CHUNCK - last_index)
        max_reward = -1e9
        send_data = bit_rate

        for full_combo in CHUNK_COMBO_OPTIONS:
            combo = full_combo[:future_chunk_length]
            curr_rebuffer_time = 0
            curr_buffer = buffer_size
            bitrate_sum = 0
            smoothness_diffs = 0
            last_quality = int(bit_rate)
            for position, chunk_quality in enumerate(combo):
                index = last_index + position + 1
                download_time = (get_chunk_size(chunk_quality, index) / 1000000.) / future_bandwidth
                if curr_buffer < download_time:
                    curr_rebuffer_time += download_time - curr_buffer
                    curr_buffer = 0
                else:
                    curr_buffer -= download_time
                curr_buffer += env.VIDEO_CHUNCK_LEN / 1000.0
                bitrate_sum += bitrate_set[chunk_quality]
                smoothness_diffs += abs(bitrate_set[chunk_quality] - bitrate_set[last_quality])
                last_quality = chunk_quality
            reward_combo = bitrate_sum / 1000.0 \
                - rebuf_penalty * curr_rebuffer_time \
                - smooth_penalty * smoothness_diffs / 1000.0
            if reward_combo >= max_reward:
                max_reward = reward_combo
                send_data = combo[0] if len(combo) > 0 else bit_rate

        bit_rate = send_data

        if end_of_video:
            clips_done += 1

    metrics = compute_metrics(net_env, rewards, rewards_pure)
    return {'scheme': 'MPC', 'trace': trace_name, 'seed': seed,
            'qoe': metrics['qoe'], 'qoe_pure': metrics['qoe_pure'], 'rebuf_pct': metrics['rebuf_pct'], 'waste_pct': metrics['waste_pct'],
            'download_bytes': metrics['download_bytes'], 'waste_bytes': metrics['waste_bytes'],
            'watched_bytes': metrics['watched_bytes'], 'rebuffer_s': metrics['rebuffer_s'], 'played_s': metrics['played_s']}


def run_fixed(all_cooked_time, all_cooked_bw, trace_name, seed, clip_durations, dwell_times,
              bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty,
              bitrate_idx, label):
    net_env = build_env(all_cooked_time, all_cooked_bw, seed, clip_durations, dwell_times)
    time_stamp = 0.0
    bit_rate = bitrate_idx
    last_bit_rate = bitrate_idx
    rewards = []
    rewards_pure = []
    clips_done = 0
    target_clips = len(clip_durations)

    while clips_done < target_clips:
        delay, sleep_time, buffer_size, rebuf, video_chunk_size, next_video_chunk_sizes, end_of_video, video_chunk_remain, waste_bytes = net_env.get_video_chunk(bit_rate)
        time_stamp += delay + sleep_time

        waste_mb = waste_bytes / 1e6
        reward = quality_scale * bitrate_set[bit_rate] / M_IN_K \
            - rebuf_penalty * rebuf \
            - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K \
            - waste_penalty * waste_mb
        rewards.append(reward)
        reward_pure = quality_scale * bitrate_set[bit_rate] / M_IN_K \
            - rebuf_penalty * rebuf \
            - smooth_penalty * np.abs(bitrate_set[bit_rate] - bitrate_set[last_bit_rate]) / M_IN_K
        rewards_pure.append(reward_pure)
        last_bit_rate = bit_rate

        if end_of_video:
            clips_done += 1

    metrics = compute_metrics(net_env, rewards, rewards_pure)
    return {'scheme': label, 'trace': trace_name, 'seed': seed,
            'qoe': metrics['qoe'], 'qoe_pure': metrics['qoe_pure'], 'rebuf_pct': metrics['rebuf_pct'], 'waste_pct': metrics['waste_pct'],
            'download_bytes': metrics['download_bytes'], 'waste_bytes': metrics['waste_bytes'],
            'watched_bytes': metrics['watched_bytes'], 'rebuffer_s': metrics['rebuffer_s'], 'played_s': metrics['played_s']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nn_model_lite', type=str, default='auto', help='Path to Pensieve-Lite checkpoint or \"auto\" to pick best')
    parser.add_argument('--nn_model_base', type=str, default='auto', help='Path to Pensieve (baseline) checkpoint or \"auto\" to pick best')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0], help='Seeds for evaluation')
    parser.add_argument('--num_clips', type=int, default=50, help='Number of clips to evaluate per seed')
    parser.add_argument('--output', type=str, default='../../result/results_short.csv', help='Output CSV path')
    parser.add_argument('--append', action='store_true', help='Append to output instead of overwrite')
    parser.add_argument('--debug_first', action='store_true', help='Print invariant summary for the first episode per scheme')
    parser.add_argument('--trace_limit', type=int, default=None, help='Limit number of traces (for quick runs)')
    parser.add_argument('--bitrates', type=int, nargs='+', default=None, help='Bitrate ladder (Kbps)')
    parser.add_argument('--quality_scale', type=float, default=DEFAULT_QUALITY_SCALE)
    parser.add_argument('--rebuf_penalty', type=float, default=DEFAULT_REBUF_PENALTY)
    parser.add_argument('--smooth_penalty', type=float, default=DEFAULT_SMOOTH_PENALTY)
    parser.add_argument('--waste_penalty', type=float, default=DEFAULT_WASTE_PENALTY)
    args = parser.parse_args()

    all_cooked_time, all_cooked_bw, all_file_names = load_trace.load_trace()
    if args.trace_limit is not None:
        all_cooked_time = all_cooked_time[:args.trace_limit]
        all_cooked_bw = all_cooked_bw[:args.trace_limit]
        all_file_names = all_file_names[:args.trace_limit]
    if args.nn_model_lite == "None":
        args.nn_model_lite = None
    if args.nn_model_base == "None":
        args.nn_model_base = None

    bitrate_set = args.bitrates if args.bitrates else DEFAULT_BITRATES
    global VIDEO_BIT_RATE, A_DIM
    VIDEO_BIT_RATE = bitrate_set
    A_DIM = len(bitrate_set)
    quality_scale = args.quality_scale
    rebuf_penalty = args.rebuf_penalty
    smooth_penalty = args.smooth_penalty
    waste_penalty = args.waste_penalty

    def select_best_ckpt(model_dir):
        """Pick the saved checkpoint with highest Avg_reward in log_central."""
        log_path = os.path.join(model_dir, 'log_central')
        ckpt_files = glob.glob(os.path.join(model_dir, 'nn_model_ep_*.ckpt.index'))
        epochs = []
        for fpath in ckpt_files:
            name = os.path.basename(fpath)
            try:
                ep = int(name.split('_ep_')[1].split('.ckpt')[0])
                epochs.append(ep)
            except Exception:
                continue
        if not epochs:
            return None
        rewards = {}
        if os.path.exists(log_path):
            import re
            with open(log_path) as f:
                lines = f.readlines()
            for ep in epochs:
                for line in lines:
                    if f'Epoch: {ep} ' in line:
                        m = re.search(r'Avg_reward: ([+-]?[0-9.]+)', line)
                        if m:
                            rewards[ep] = float(m.group(1))
                        break
        # pick best by reward if available else by highest epoch
        if rewards:
            best_ep = max(rewards.items(), key=lambda x: x[1])[0]
        else:
            best_ep = max(epochs)
        return os.path.join(model_dir, f'nn_model_ep_{best_ep}.ckpt')

    if args.nn_model_lite == 'auto':
        args.nn_model_lite = select_best_ckpt(os.path.join(os.path.dirname(__file__), '..', 'sim_lite', 'results'))
    if args.nn_model_base == 'auto':
        args.nn_model_base = select_best_ckpt(os.path.join(os.path.dirname(__file__), '..', 'sim_lite', 'results_base'))
    rows = []
    first_row_printed = set()
    for seed in args.seeds:
        for trace_idx, trace_name in enumerate(all_file_names):
            # vary dwell schedule per trace to avoid identical waste across traces
            clip_durations, dwell_times = make_schedule(args.num_clips, seed + trace_idx)
            trace_time = [all_cooked_time[trace_idx]]
            trace_bw = [all_cooked_bw[trace_idx]]
            runners = []
            if args.nn_model_lite:
                runners.append(('Pensieve-Lite', lambda: run_pensieve_lite(trace_time, trace_bw, trace_name, seed, clip_durations, dwell_times, args.nn_model_lite, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty)))
            if args.nn_model_base:
                runners.append(('Pensieve', lambda: run_pensieve_base(trace_time, trace_bw, trace_name, seed, clip_durations, dwell_times, args.nn_model_base, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty)))
            runners.append(('BBA', lambda: run_bba(trace_time, trace_bw, trace_name, seed, clip_durations, dwell_times, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty)))
            runners.append(('MPC', lambda: run_mpc(trace_time, trace_bw, trace_name, seed, clip_durations, dwell_times, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty)))
            runners.append(('highest', lambda: run_fixed(trace_time, trace_bw, trace_name, seed, clip_durations, dwell_times, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty, A_DIM - 1, 'highest')))
            runners.append(('lowest', lambda: run_fixed(trace_time, trace_bw, trace_name, seed, clip_durations, dwell_times, bitrate_set, quality_scale, rebuf_penalty, smooth_penalty, waste_penalty, 0, 'lowest')))

            for name, fn in runners:
                result = fn()
                rows.append(result)
                key = (result['scheme'], trace_name)
                if args.debug_first and key not in first_row_printed:
                    first_row_printed.add(key)
                    print(f"[DEBUG] {result['scheme']} trace={trace_name} seed={seed} "
                          f"download={result['download_bytes']:.2f}B waste={result['waste_bytes']:.2f}B "
                          f"watched={result['watched_bytes']:.2f}B rebuf_s={result['rebuffer_s']:.3f} "
                          f"played_s={result['played_s']:.3f} rebuf_pct={result['rebuf_pct']:.2f}% "
                          f"waste_pct={result['waste_pct']:.2f}% qoe={result['qoe']:.2f}")

    header = ['scheme', 'trace', 'seed', 'qoe', 'qoe_pure', 'rebuf_pct', 'waste_pct',
              'download_bytes', 'waste_bytes', 'watched_bytes', 'rebuffer_s', 'played_s']
    output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), args.output))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if (not args.append) and os.path.exists(output_path):
        os.remove(output_path)
    write_header = not os.path.exists(output_path)
    with open(output_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == '__main__':
    main()
