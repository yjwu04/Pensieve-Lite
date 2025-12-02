import os
import numpy as np
import sys

sys.path.append('../sim_lite')
import env_lite as env
import load_trace
from dwell_gen import sample_dwell_times


A_DIM = 6
VIDEO_BIT_RATE = [120, 220, 360, 550, 850, 1200]  # Kbps
M_IN_K = 1000.0
REBUF_PENALTY = 2.5
SMOOTH_PENALTY = 1.0
WASTE_PENALTY = 0.1
DEFAULT_QUALITY = 1  # default video quality without agent
RANDOM_SEED = 42
RAND_RANGE = 1000000
RESEVOIR = 5  # BB
CUSHION = 10  # BB
SUMMARY_DIR = './results'
LOG_FILE = './results/log_sim_bb'
EVAL_CSV = './results/summary_lite.csv'
# log in format of time_stamp bit_rate buffer_size rebuffer_time chunk_size download_time reward


def make_schedule(seed):
    rng = np.random.default_rng(seed)
    clip_durations = rng.uniform(env.MIN_CLIP_DURATION, env.MAX_CLIP_DURATION,
                                 size=env.NUM_CLIPS_PER_EP)
    dwell_times = sample_dwell_times(env.NUM_CLIPS_PER_EP, seed=seed)
    return clip_durations, dwell_times


def main():

    np.random.seed(RANDOM_SEED)

    assert len(VIDEO_BIT_RATE) == A_DIM
    if not os.path.exists(SUMMARY_DIR):
        os.makedirs(SUMMARY_DIR)
    if not os.path.exists(EVAL_CSV):
        with open(EVAL_CSV, 'w') as f:
            f.write('scheme,trace,seed,qoe,rebuf_pct,waste_pct\n')

    all_cooked_time, all_cooked_bw, all_file_names = load_trace.load_trace()

    clip_durations, dwell_times = make_schedule(RANDOM_SEED)
    net_env = env.Environment(all_cooked_time=all_cooked_time,
                              all_cooked_bw=all_cooked_bw,
                              clip_durations=clip_durations,
                              dwell_times=dwell_times)

    log_path = LOG_FILE + '_' + all_file_names[net_env.trace_idx]
    log_file = open(log_path, 'w')

    last_download = net_env.session_download_bytes
    last_waste = net_env.session_waste_bytes
    last_rebuf = net_env.session_rebuf_s
    last_played = net_env.session_played_s
    current_trace = all_file_names[net_env.trace_idx]

    epoch = 0
    time_stamp = 0

    last_bit_rate = DEFAULT_QUALITY
    bit_rate = DEFAULT_QUALITY

    r_batch = []

    video_count = 0

    while True:  # serve video forever
        # the action is from the last decision
        # this is to make the framework similar to the real
        delay, sleep_time, buffer_size, rebuf, \
        video_chunk_size, next_video_chunk_sizes, \
        end_of_video, video_chunk_remain, waste_bytes = \
            net_env.get_video_chunk(bit_rate)

        time_stamp += delay  # in ms
        time_stamp += sleep_time  # in ms

        # reward is video quality - rebuffer penalty
        waste_mb = waste_bytes / 1e6
        reward = VIDEO_BIT_RATE[bit_rate] / M_IN_K \
                 - REBUF_PENALTY * rebuf \
                 - SMOOTH_PENALTY * np.abs(VIDEO_BIT_RATE[bit_rate] -
                                           VIDEO_BIT_RATE[last_bit_rate]) / M_IN_K \
                 - WASTE_PENALTY * waste_mb
        r_batch.append(reward)

        last_bit_rate = bit_rate

        # log time_stamp, bit_rate, buffer_size, reward
        log_file.write(str(time_stamp / M_IN_K) + '\t' +
                       str(VIDEO_BIT_RATE[bit_rate]) + '\t' +
                       str(buffer_size) + '\t' +
                       str(rebuf) + '\t' +
                       str(video_chunk_size) + '\t' +
                       str(delay) + '\t' +
                       str(waste_bytes) + '\t' +
                       str(reward) + '\n')
        log_file.flush()

        if buffer_size < RESEVOIR:
            bit_rate = 0
        elif buffer_size >= RESEVOIR + CUSHION:
            bit_rate = A_DIM - 1
        else:
            bit_rate = (A_DIM - 1) * (buffer_size - RESEVOIR) / float(CUSHION)

        bit_rate = int(bit_rate)

        if end_of_video:
            log_file.write('\n')
            log_file.close()

            download = net_env.session_download_bytes - last_download
            waste = net_env.session_waste_bytes - last_waste
            rebuf_s = net_env.session_rebuf_s - last_rebuf
            played_s = net_env.session_played_s - last_played
            qoe_clip = np.sum(r_batch)
            rebuf_pct = 100.0 * rebuf_s / max(played_s + rebuf_s, 1e-6)
            waste_pct = 100.0 * waste / max(download, 1.0)

            with open(EVAL_CSV, 'a') as f:
                f.write('BBA' + ',' +
                        current_trace + ',' +
                        str(RANDOM_SEED) + ',' +
                        str(qoe_clip) + ',' +
                        str(rebuf_pct) + ',' +
                        str(waste_pct) + '\n')

            last_download = net_env.session_download_bytes
            last_waste = net_env.session_waste_bytes
            last_rebuf = net_env.session_rebuf_s
            last_played = net_env.session_played_s

            last_bit_rate = DEFAULT_QUALITY
            bit_rate = DEFAULT_QUALITY  # use the default action here
            r_batch = []

            print("video count", video_count)
            video_count += 1

            if video_count >= len(all_file_names):
                break

            current_trace = all_file_names[net_env.trace_idx]
            log_path = LOG_FILE + '_' + current_trace
            log_file = open(log_path, 'w')


if __name__ == '__main__':
    main()
