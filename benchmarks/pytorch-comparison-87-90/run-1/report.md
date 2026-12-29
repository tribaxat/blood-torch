Protocol version 2.

BloodTorch 0.5.0 at revision `a488aa8399107b341180b286a24156ea59e2c9b2` (clean checkout: True), Blood `blood 0.0.25 (#02fef4fd, store vintage #e480e909)`, PyTorch `2.16.0+cu132` with CUDA 13.2, Python 3.14.6.
AMD Ryzen 7 5700X 8-Core Processor, 8 cores and 16 logical, PyTorch default threads 8. GPU: NVIDIA GeForce RTX 3090, 621.14, 24576 MiB, 897 MiB, 8.6, 210 MHz, 2130 MHz, 23.97 W, 40.28. Rounds: 3, windows per round: 2 warmup and 5 sample.

Time per call, median of the sample windows of all rounds. Ratio is BloodTorch divided by PyTorch: below 1, BloodTorch takes less time. BloodTorch `parallel` (threads `all`) is the `_parallel` operator with one worker per physical core. BloodTorch `into` writes into a result allocated before the windows and times only the call, while PyTorch allocates inside the window, so `into` rows are not like for like (protocol version 2). Threads: `1` is one thread on both sides, `all` the default of each side (see the protocol), `device` the GPU.

| Case | Threads | BloodTorch | PyTorch | BloodTorch median | PyTorch median | Ratio | Verdict | Note |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| add_column_l | 1 | into | library | 2.34 ms | 1.97 ms | 1.189 | slower | ranges overlap; result allocated outside the window |
| add_column_l | 1 | library | library | 7.21 ms | 1.97 ms | 3.668 | slower |  |
| add_column_l | all | into | library | 2.42 ms | 1.85 ms | 1.305 | slower | ranges overlap; result allocated outside the window |
| add_column_l | all | library | library | 7.23 ms | 1.85 ms | 3.907 | slower |  |
| add_column_l | all | parallel | library | 7.05 ms | 1.85 ms | 3.808 | slower |  |
| add_column_s | 1 | into | library | 30.0 us | 21.4 us | 1.403 | slower | result allocated outside the window |
| add_column_s | 1 | library | library | 200.7 us | 21.4 us | 9.374 | slower |  |
| add_column_s | all | into | library | 30.2 us | 8.1 us | 3.722 | slower | result allocated outside the window |
| add_column_s | all | library | library | 196.0 us | 8.1 us | 24.143 | slower |  |
| add_column_s | all | parallel | library | 203.6 us | 8.1 us | 25.079 | slower |  |
| add_contiguous_l | 1 | into | library | 3.22 ms | 2.98 ms | 1.08 | slower | ranges overlap; result allocated outside the window |
| add_contiguous_l | 1 | library | library | 8.07 ms | 2.98 ms | 2.704 | slower |  |
| add_contiguous_l | all | into | library | 3.24 ms | 3.17 ms | 1.023 | equal | result allocated outside the window |
| add_contiguous_l | all | library | library | 8.02 ms | 3.17 ms | 2.529 | slower |  |
| add_contiguous_l | all | parallel | library | 8.23 ms | 3.17 ms | 2.595 | slower |  |
| add_contiguous_s | 1 | into | library | 41.4 us | 28.8 us | 1.435 | slower | result allocated outside the window |
| add_contiguous_s | 1 | library | library | 205.2 us | 28.8 us | 7.12 | slower |  |
| add_contiguous_s | all | into | library | 38.4 us | 11.7 us | 3.281 | slower | result allocated outside the window |
| add_contiguous_s | all | library | library | 205.8 us | 11.7 us | 17.59 | slower |  |
| add_contiguous_s | all | parallel | library | 207.7 us | 11.7 us | 17.756 | slower |  |
| add_row_l | 1 | into | library | 2.51 ms | 2.04 ms | 1.233 | slower | ranges overlap; result allocated outside the window |
| add_row_l | 1 | library | library | 7.35 ms | 2.04 ms | 3.606 | slower |  |
| add_row_l | all | into | library | 2.49 ms | 1.85 ms | 1.349 | slower | ranges overlap; result allocated outside the window |
| add_row_l | all | library | library | 7.28 ms | 1.85 ms | 3.939 | slower |  |
| add_row_l | all | parallel | library | 7.05 ms | 1.85 ms | 3.812 | slower |  |
| add_row_s | 1 | into | library | 35.2 us | 22.3 us | 1.579 | slower | result allocated outside the window |
| add_row_s | 1 | library | library | 200.6 us | 22.3 us | 8.994 | slower |  |
| add_row_s | all | into | library | 36.0 us | 11.2 us | 3.214 | slower | result allocated outside the window |
| add_row_s | all | library | library | 200.9 us | 11.2 us | 17.929 | slower |  |
| add_row_s | all | parallel | library | 204.0 us | 11.2 us | 18.203 | slower |  |
| matmul_nn_l | 1 | library | library | 21.44 ms | 3.86 ms | 5.554 | slower |  |
| matmul_nn_l | all | library | library | 21.76 ms | 1.22 ms | 17.819 | slower |  |
| matmul_nn_l | all | parallel | library | 5.95 ms | 1.22 ms | 4.871 | slower |  |
| matmul_nn_s | 1 | library | library | 354.5 us | 67.5 us | 5.252 | slower |  |
| matmul_nn_s | all | library | library | 351.9 us | 25.4 us | 13.864 | slower |  |
| matmul_nn_s | all | parallel | library | 86.3 us | 25.4 us | 3.4 | slower |  |
| matmul_nt_l | 1 | library | library | 29.87 ms | 3.88 ms | 7.708 | slower |  |
| matmul_nt_l | all | library | library | 30.09 ms | 1.20 ms | 25.086 | slower |  |
| matmul_nt_l | all | parallel | library | 6.38 ms | 1.20 ms | 5.32 | slower |  |
| matmul_nt_s | 1 | library | library | 476.5 us | 69.6 us | 6.85 | slower |  |
| matmul_nt_s | all | library | library | 456.0 us | 29.7 us | 15.333 | slower |  |
| matmul_nt_s | all | parallel | library | 95.4 us | 29.7 us | 3.209 | slower |  |
| matmul_tn_l | 1 | library | library | 21.64 ms | 3.99 ms | 5.429 | slower |  |
| matmul_tn_l | all | library | library | 21.99 ms | 1.18 ms | 18.713 | slower |  |
| matmul_tn_l | all | parallel | library | 6.62 ms | 1.18 ms | 5.635 | slower |  |
| matmul_tn_s | 1 | library | library | 367.5 us | 73.9 us | 4.974 | slower |  |
| matmul_tn_s | all | library | library | 362.6 us | 29.2 us | 12.412 | slower |  |
| matmul_tn_s | all | parallel | library | 91.4 us | 29.2 us | 3.129 | slower |  |
| matmul_tt_l | 1 | library | library | 23.21 ms | 4.00 ms | 5.797 | slower |  |
| matmul_tt_l | all | library | library | 23.23 ms | 1.15 ms | 20.248 | slower |  |
| matmul_tt_l | all | parallel | library | 17.74 ms | 1.15 ms | 15.464 | slower |  |
| matmul_tt_s | 1 | library | library | 426.8 us | 74.5 us | 5.731 | slower |  |
| matmul_tt_s | all | library | library | 400.4 us | 30.6 us | 13.089 | slower |  |
| matmul_tt_s | all | parallel | library | 305.2 us | 30.6 us | 9.977 | slower |  |
| mul_column_l | 1 | into | library | 2.34 ms | 1.93 ms | 1.21 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | 1 | library | library | 7.27 ms | 1.93 ms | 3.756 | slower |  |
| mul_column_l | all | into | library | 2.42 ms | 1.83 ms | 1.325 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | all | library | library | 7.26 ms | 1.83 ms | 3.978 | slower |  |
| mul_column_l | all | parallel | library | 7.09 ms | 1.83 ms | 3.886 | slower |  |
| mul_column_s | 1 | into | library | 31.4 us | 21.4 us | 1.464 | slower | result allocated outside the window |
| mul_column_s | 1 | library | library | 198.6 us | 21.4 us | 9.267 | slower |  |
| mul_column_s | all | into | library | 31.2 us | 8.8 us | 3.563 | slower | result allocated outside the window |
| mul_column_s | all | library | library | 198.7 us | 8.8 us | 22.692 | slower |  |
| mul_column_s | all | parallel | library | 204.6 us | 8.8 us | 23.374 | slower |  |
| mul_contiguous_l | 1 | into | library | 3.23 ms | 2.85 ms | 1.131 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | 1 | library | library | 8.04 ms | 2.85 ms | 2.815 | slower |  |
| mul_contiguous_l | all | into | library | 3.25 ms | 3.04 ms | 1.07 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | all | library | library | 8.04 ms | 3.04 ms | 2.644 | slower |  |
| mul_contiguous_l | all | parallel | library | 8.19 ms | 3.04 ms | 2.694 | slower |  |
| mul_contiguous_s | 1 | into | library | 40.0 us | 28.6 us | 1.4 | slower | result allocated outside the window |
| mul_contiguous_s | 1 | library | library | 213.8 us | 28.6 us | 7.481 | slower |  |
| mul_contiguous_s | all | into | library | 39.7 us | 11.8 us | 3.347 | slower | result allocated outside the window |
| mul_contiguous_s | all | library | library | 206.1 us | 11.8 us | 17.394 | slower |  |
| mul_contiguous_s | all | parallel | library | 206.8 us | 11.8 us | 17.45 | slower |  |
| mul_row_l | 1 | into | library | 2.50 ms | 1.98 ms | 1.263 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | 1 | library | library | 7.37 ms | 1.98 ms | 3.721 | slower |  |
| mul_row_l | all | into | library | 2.51 ms | 1.78 ms | 1.412 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | all | library | library | 7.30 ms | 1.78 ms | 4.104 | slower |  |
| mul_row_l | all | parallel | library | 7.05 ms | 1.78 ms | 3.966 | slower |  |
| mul_row_s | 1 | into | library | 35.7 us | 21.5 us | 1.658 | slower | result allocated outside the window |
| mul_row_s | 1 | library | library | 207.3 us | 21.5 us | 9.636 | slower |  |
| mul_row_s | all | into | library | 36.5 us | 9.3 us | 3.935 | slower | result allocated outside the window |
| mul_row_s | all | library | library | 204.5 us | 9.3 us | 22.075 | slower |  |
| mul_row_s | all | parallel | library | 206.1 us | 9.3 us | 22.24 | slower |  |
| sum_axis0_l | 1 | into | library | 2.48 ms | 3.24 ms | 0.766 | faster | result allocated outside the window |
| sum_axis0_l | 1 | library | library | 2.22 ms | 3.24 ms | 0.686 | faster |  |
| sum_axis0_l | all | into | library | 3.14 ms | 521.1 us | 6.022 | slower | result allocated outside the window |
| sum_axis0_l | all | library | library | 3.02 ms | 521.1 us | 5.791 | slower |  |
| sum_axis0_l | all | parallel | library | 691.4 us | 521.1 us | 1.327 | slower | ranges overlap |
| sum_axis0_s | 1 | into | library | 42.0 us | 33.4 us | 1.255 | slower | result allocated outside the window |
| sum_axis0_s | 1 | library | library | 37.9 us | 33.4 us | 1.133 | slower |  |
| sum_axis0_s | all | into | library | 50.4 us | 10.8 us | 4.665 | slower | result allocated outside the window |
| sum_axis0_s | all | library | library | 46.0 us | 10.8 us | 4.254 | slower |  |
| sum_axis0_s | all | parallel | library | 21.9 us | 10.8 us | 2.022 | slower |  |
| sum_axis1_l | 1 | into | library | 1.53 ms | 1.16 ms | 1.321 | slower | result allocated outside the window |
| sum_axis1_l | 1 | library | library | 1.53 ms | 1.16 ms | 1.32 | slower |  |
| sum_axis1_l | all | into | library | 2.39 ms | 199.1 us | 12.02 | slower | result allocated outside the window |
| sum_axis1_l | all | library | library | 1.84 ms | 199.1 us | 9.239 | slower |  |
| sum_axis1_l | all | parallel | library | 431.4 us | 199.1 us | 2.166 | slower |  |
| sum_axis1_s | 1 | into | library | 44.6 us | 33.8 us | 1.322 | slower | result allocated outside the window |
| sum_axis1_s | 1 | library | library | 44.9 us | 33.8 us | 1.329 | slower |  |
| sum_axis1_s | all | into | library | 44.5 us | 10.5 us | 4.246 | slower | result allocated outside the window |
| sum_axis1_s | all | library | library | 44.7 us | 10.5 us | 4.263 | slower |  |
| sum_axis1_s | all | parallel | library | 18.7 us | 10.5 us | 1.781 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | compiled | 129.37 ms | 73.78 ms | 1.753 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | eager | 129.37 ms | 35.16 ms | 3.679 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | compiled | 132.40 ms | 73.78 ms | 1.795 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | eager | 132.40 ms | 35.16 ms | 3.766 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | compiled | 129.19 ms | 29.45 ms | 4.386 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | eager | 129.19 ms | 19.01 ms | 6.794 | slower |  |
| gpt_l2w64_r16_c128 | all | specialized | compiled | 23.63 ms | 29.45 ms | 0.802 | faster | ranges overlap |
| gpt_l2w64_r16_c128 | all | specialized | eager | 23.63 ms | 19.01 ms | 1.243 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | compiled | 30.14 ms | 16.96 ms | 1.778 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | eager | 30.14 ms | 9.81 ms | 3.073 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | compiled | 30.61 ms | 16.96 ms | 1.805 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | eager | 30.61 ms | 9.81 ms | 3.121 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | compiled | 28.30 ms | 8.66 ms | 3.267 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | eager | 28.30 ms | 7.94 ms | 3.564 | slower |  |
| gpt_l2w64_r16_c32 | all | specialized | compiled | 6.21 ms | 8.66 ms | 0.717 | faster |  |
| gpt_l2w64_r16_c32 | all | specialized | eager | 6.21 ms | 7.94 ms | 0.782 | faster | ranges overlap |
| gpt_l2w64_r4_c512 | 1 | composed | compiled | 172.69 ms | 98.28 ms | 1.757 | slower |  |
| gpt_l2w64_r4_c512 | 1 | composed | eager | 172.69 ms | 57.03 ms | 3.028 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | compiled | 182.51 ms | 98.28 ms | 1.857 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | eager | 182.51 ms | 57.03 ms | 3.2 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | compiled | 172.38 ms | 40.09 ms | 4.3 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | eager | 172.38 ms | 25.05 ms | 6.882 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | compiled | 50.91 ms | 40.09 ms | 1.27 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | eager | 50.91 ms | 25.05 ms | 2.033 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | compiled | 359.31 ms | 159.94 ms | 2.247 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | eager | 359.31 ms | 82.87 ms | 4.336 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | compiled | 394.11 ms | 159.94 ms | 2.464 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | eager | 394.11 ms | 82.87 ms | 4.756 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | compiled | 358.67 ms | 59.52 ms | 6.026 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | eager | 358.67 ms | 37.79 ms | 9.491 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | compiled | 75.91 ms | 59.52 ms | 1.275 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | eager | 75.91 ms | 37.79 ms | 2.009 | slower |  |
| cuda_large_add_bcast | device | library | library | 72.4 us | 29.6 us | 2.447 | slower | ranges overlap |
| cuda_large_backward | device | library | compiled | 936.3 us | 525.1 us | 1.783 | slower |  |
| cuda_large_backward | device | library | library | 936.3 us | 554.2 us | 1.689 | slower |  |
| cuda_large_forward | device | library | compiled | 705.8 us | 610.4 us | 1.156 | slower |  |
| cuda_large_forward | device | library | library | 705.8 us | 655.9 us | 1.076 | slower |  |
| cuda_large_matmul | device | library | library | 52.7 us | 47.2 us | 1.118 | slower |  |
| cuda_large_mul | device | library | library | 24.2 us | 21.0 us | 1.154 | slower | ranges overlap |
| cuda_large_sum_axis0 | device | library | library | 30.3 us | 20.8 us | 1.456 | slower | ranges overlap |
| cuda_small_add_bcast | device | library | library | 18.0 us | 13.4 us | 1.348 | slower |  |
| cuda_small_backward | device | library | compiled | 165.4 us | 338.3 us | 0.489 | faster | ranges overlap |
| cuda_small_backward | device | library | library | 165.4 us | 434.6 us | 0.381 | faster | ranges overlap |
| cuda_small_forward | device | library | compiled | 115.6 us | 258.9 us | 0.447 | faster |  |
| cuda_small_forward | device | library | library | 115.6 us | 263.7 us | 0.438 | faster |  |
| cuda_small_matmul | device | library | library | 21.2 us | 27.6 us | 0.769 | faster | ranges overlap |
| cuda_small_mul | device | library | library | 18.2 us | 13.4 us | 1.36 | slower |  |
| cuda_small_sum_axis0 | device | library | library | 18.8 us | 14.6 us | 1.288 | slower | ranges overlap |

| Threads | Faster | Equal | Slower | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2 | 0 | 54 | 0 |
| all | 3 | 1 | 76 | 0 |
| device | 5 | 0 | 11 | 0 |
