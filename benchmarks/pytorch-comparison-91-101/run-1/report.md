Protocol version 3. Notes flag a largest-to-smallest round median ratio above 1.6 on either side. All windows remain in the record.
GPU activity during timed processes is in gpu-activity.csv (12137 samples).

BloodTorch 0.5.0 at revision `d5e579f2b4dbed140e53bdda714eeceea067b26b` (clean checkout: True), Blood `blood 0.0.25 (#02fef4fd, store vintage #e480e909)`, PyTorch `2.16.0+cu132` with CUDA 13.2, Python 3.14.6.
AMD Ryzen 7 5700X 8-Core Processor, 8 cores and 16 logical, PyTorch default threads 8. GPU: NVIDIA GeForce RTX 3090, 621.14, 24576 MiB, 948 MiB, 8.6, 210 MHz, 2130 MHz, 21.62 W, 36.34. Rounds: 3, windows per round: 2 warmup and 5 sample.

Time per call, median of the sample windows of all rounds. Ratio is BloodTorch divided by PyTorch: below 1, BloodTorch takes less time. BloodTorch `parallel` (threads `all`) is the `_parallel` operator with one worker per physical core. BloodTorch `into` writes into a result allocated before the windows and times only the call, while PyTorch allocates inside the window, so `into` rows are not like for like (protocol version 2). Threads: `1` is one thread on both sides, `all` the default of each side (see the protocol), `device` the GPU.

| Case | Threads | BloodTorch | PyTorch | BloodTorch median | PyTorch median | Ratio | Verdict | Note |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| add_column_l | 1 | into | library | 2.33 ms | 1.96 ms | 1.19 | slower | ranges overlap; result allocated outside the window |
| add_column_l | 1 | library | library | 7.18 ms | 1.96 ms | 3.666 | slower |  |
| add_column_l | all | into | library | 2.44 ms | 1.88 ms | 1.3 | slower | ranges overlap; result allocated outside the window |
| add_column_l | all | library | library | 7.23 ms | 1.88 ms | 3.851 | slower |  |
| add_column_l | all | parallel | library | 6.54 ms | 1.88 ms | 3.484 | slower |  |
| add_column_s | 1 | into | library | 30.1 us | 21.1 us | 1.428 | slower | result allocated outside the window |
| add_column_s | 1 | library | library | 201.0 us | 21.1 us | 9.55 | slower |  |
| add_column_s | all | into | library | 30.5 us | 10.7 us | 2.85 | slower | result allocated outside the window |
| add_column_s | all | library | library | 197.2 us | 10.7 us | 18.416 | slower |  |
| add_column_s | all | parallel | library | 205.6 us | 10.7 us | 19.207 | slower |  |
| add_contiguous_l | 1 | into | library | 3.21 ms | 2.90 ms | 1.107 | slower | ranges overlap; result allocated outside the window |
| add_contiguous_l | 1 | library | library | 8.00 ms | 2.90 ms | 2.759 | slower |  |
| add_contiguous_l | all | into | library | 3.26 ms | 3.16 ms | 1.031 | equal | result allocated outside the window |
| add_contiguous_l | all | library | library | 8.11 ms | 3.16 ms | 2.566 | slower |  |
| add_contiguous_l | all | parallel | library | 7.54 ms | 3.16 ms | 2.387 | slower |  |
| add_contiguous_s | 1 | into | library | 39.1 us | 28.4 us | 1.378 | slower | result allocated outside the window |
| add_contiguous_s | 1 | library | library | 209.6 us | 28.4 us | 7.383 | slower |  |
| add_contiguous_s | all | into | library | 39.0 us | 13.7 us | 2.852 | slower | result allocated outside the window |
| add_contiguous_s | all | library | library | 209.6 us | 13.7 us | 15.317 | slower |  |
| add_contiguous_s | all | parallel | library | 209.9 us | 13.7 us | 15.34 | slower |  |
| add_row_l | 1 | into | library | 2.54 ms | 1.99 ms | 1.272 | slower | ranges overlap; result allocated outside the window |
| add_row_l | 1 | library | library | 7.44 ms | 1.99 ms | 3.734 | slower |  |
| add_row_l | all | into | library | 2.54 ms | 1.84 ms | 1.386 | slower | ranges overlap; result allocated outside the window |
| add_row_l | all | library | library | 7.31 ms | 1.84 ms | 3.979 | slower |  |
| add_row_l | all | parallel | library | 6.51 ms | 1.84 ms | 3.543 | slower |  |
| add_row_s | 1 | into | library | 34.4 us | 22.9 us | 1.5 | slower | result allocated outside the window |
| add_row_s | 1 | library | library | 208.4 us | 22.9 us | 9.082 | slower |  |
| add_row_s | all | into | library | 35.6 us | 6.9 us | 5.126 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| add_row_s | all | library | library | 205.9 us | 6.9 us | 29.677 | slower | PyTorch round spread >1.6x |
| add_row_s | all | parallel | library | 209.4 us | 6.9 us | 30.19 | slower | PyTorch round spread >1.6x |
| matmul_nn_l | 1 | library | library | 11.77 ms | 3.84 ms | 3.064 | slower |  |
| matmul_nn_l | all | library | library | 11.77 ms | 1.22 ms | 9.629 | slower |  |
| matmul_nn_l | all | parallel | library | 2.66 ms | 1.22 ms | 2.175 | slower |  |
| matmul_nn_s | 1 | library | library | 186.6 us | 67.5 us | 2.764 | slower |  |
| matmul_nn_s | all | library | library | 166.0 us | 18.3 us | 9.092 | slower |  |
| matmul_nn_s | all | parallel | library | 52.2 us | 18.3 us | 2.859 | slower |  |
| matmul_nt_l | 1 | library | library | 14.30 ms | 3.88 ms | 3.689 | slower |  |
| matmul_nt_l | all | library | library | 14.69 ms | 1.24 ms | 11.875 | slower | PyTorch round spread >1.6x |
| matmul_nt_l | all | parallel | library | 3.94 ms | 1.24 ms | 3.188 | slower | PyTorch round spread >1.6x |
| matmul_nt_s | 1 | library | library | 242.0 us | 69.9 us | 3.462 | slower |  |
| matmul_nt_s | all | library | library | 224.9 us | 29.1 us | 7.718 | slower | PyTorch round spread >1.6x |
| matmul_nt_s | all | parallel | library | 60.8 us | 29.1 us | 2.086 | slower | PyTorch round spread >1.6x |
| matmul_tn_l | 1 | library | library | 11.67 ms | 3.99 ms | 2.927 | slower |  |
| matmul_tn_l | all | library | library | 11.68 ms | 1.17 ms | 9.958 | slower |  |
| matmul_tn_l | all | parallel | library | 2.83 ms | 1.17 ms | 2.414 | slower |  |
| matmul_tn_s | 1 | library | library | 185.9 us | 73.3 us | 2.537 | slower |  |
| matmul_tn_s | all | library | library | 166.7 us | 32.0 us | 5.208 | slower |  |
| matmul_tn_s | all | parallel | library | 53.7 us | 32.0 us | 1.676 | slower |  |
| matmul_tt_l | 1 | library | library | 13.07 ms | 4.02 ms | 3.25 | slower |  |
| matmul_tt_l | all | library | library | 13.01 ms | 1.20 ms | 10.844 | slower |  |
| matmul_tt_l | all | parallel | library | 3.95 ms | 1.20 ms | 3.289 | slower |  |
| matmul_tt_s | 1 | library | library | 244.7 us | 74.2 us | 3.298 | slower |  |
| matmul_tt_s | all | library | library | 241.9 us | 30.7 us | 7.882 | slower |  |
| matmul_tt_s | all | parallel | library | 130.4 us | 30.7 us | 4.248 | slower |  |
| mul_column_l | 1 | into | library | 2.35 ms | 1.91 ms | 1.229 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | 1 | library | library | 7.23 ms | 1.91 ms | 3.779 | slower |  |
| mul_column_l | all | into | library | 2.46 ms | 1.77 ms | 1.392 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | all | library | library | 7.25 ms | 1.77 ms | 4.097 | slower |  |
| mul_column_l | all | parallel | library | 6.52 ms | 1.77 ms | 3.682 | slower |  |
| mul_column_s | 1 | into | library | 30.3 us | 21.3 us | 1.422 | slower | result allocated outside the window |
| mul_column_s | 1 | library | library | 203.5 us | 21.3 us | 9.567 | slower |  |
| mul_column_s | all | into | library | 31.9 us | 6.0 us | 5.285 | slower | result allocated outside the window |
| mul_column_s | all | library | library | 198.7 us | 6.0 us | 32.951 | slower |  |
| mul_column_s | all | parallel | library | 207.0 us | 6.0 us | 34.333 | slower |  |
| mul_contiguous_l | 1 | into | library | 3.24 ms | 2.85 ms | 1.135 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | 1 | library | library | 8.04 ms | 2.85 ms | 2.818 | slower |  |
| mul_contiguous_l | all | into | library | 3.27 ms | 3.05 ms | 1.069 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | all | library | library | 8.09 ms | 3.05 ms | 2.648 | slower |  |
| mul_contiguous_l | all | parallel | library | 7.57 ms | 3.05 ms | 2.477 | slower |  |
| mul_contiguous_s | 1 | into | library | 40.6 us | 27.9 us | 1.454 | slower | result allocated outside the window |
| mul_contiguous_s | 1 | library | library | 211.5 us | 27.9 us | 7.57 | slower |  |
| mul_contiguous_s | all | into | library | 39.4 us | 12.8 us | 3.072 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| mul_contiguous_s | all | library | library | 214.5 us | 12.8 us | 16.71 | slower | PyTorch round spread >1.6x |
| mul_contiguous_s | all | parallel | library | 214.9 us | 12.8 us | 16.742 | slower | PyTorch round spread >1.6x |
| mul_row_l | 1 | into | library | 2.47 ms | 1.95 ms | 1.264 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | 1 | library | library | 7.32 ms | 1.95 ms | 3.746 | slower |  |
| mul_row_l | all | into | library | 2.54 ms | 1.75 ms | 1.448 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | all | library | library | 7.27 ms | 1.75 ms | 4.151 | slower |  |
| mul_row_l | all | parallel | library | 6.46 ms | 1.75 ms | 3.685 | slower |  |
| mul_row_s | 1 | into | library | 34.8 us | 21.4 us | 1.628 | slower | result allocated outside the window |
| mul_row_s | 1 | library | library | 201.2 us | 21.4 us | 9.413 | slower |  |
| mul_row_s | all | into | library | 35.7 us | 11.7 us | 3.051 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| mul_row_s | all | library | library | 200.4 us | 11.7 us | 17.144 | slower | PyTorch round spread >1.6x |
| mul_row_s | all | parallel | library | 205.6 us | 11.7 us | 17.594 | slower | PyTorch round spread >1.6x |
| sum_axis0_l | 1 | into | library | 2.36 ms | 3.20 ms | 0.738 | faster | result allocated outside the window |
| sum_axis0_l | 1 | library | library | 2.38 ms | 3.20 ms | 0.745 | faster |  |
| sum_axis0_l | all | into | library | 3.15 ms | 620.7 us | 5.082 | slower | result allocated outside the window |
| sum_axis0_l | all | library | library | 3.14 ms | 620.7 us | 5.054 | slower |  |
| sum_axis0_l | all | parallel | library | 655.9 us | 620.7 us | 1.057 | slower | ranges overlap |
| sum_axis0_s | 1 | into | library | 37.5 us | 33.5 us | 1.12 | slower | result allocated outside the window |
| sum_axis0_s | 1 | library | library | 48.7 us | 33.5 us | 1.455 | slower |  |
| sum_axis0_s | all | into | library | 49.7 us | 14.7 us | 3.373 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| sum_axis0_s | all | library | library | 48.2 us | 14.7 us | 3.271 | slower | PyTorch round spread >1.6x |
| sum_axis0_s | all | parallel | library | 23.1 us | 14.7 us | 1.569 | slower | PyTorch round spread >1.6x |
| sum_axis1_l | 1 | into | library | 1.52 ms | 1.15 ms | 1.325 | slower | result allocated outside the window |
| sum_axis1_l | 1 | library | library | 1.54 ms | 1.15 ms | 1.338 | slower |  |
| sum_axis1_l | all | into | library | 2.29 ms | 241.7 us | 9.489 | slower | result allocated outside the window |
| sum_axis1_l | all | library | library | 2.07 ms | 241.7 us | 8.566 | slower |  |
| sum_axis1_l | all | parallel | library | 447.2 us | 241.7 us | 1.85 | slower |  |
| sum_axis1_s | 1 | into | library | 44.6 us | 33.7 us | 1.323 | slower | result allocated outside the window |
| sum_axis1_s | 1 | library | library | 44.8 us | 33.7 us | 1.329 | slower |  |
| sum_axis1_s | all | into | library | 44.4 us | 10.1 us | 4.41 | slower | result allocated outside the window |
| sum_axis1_s | all | library | library | 44.6 us | 10.1 us | 4.424 | slower |  |
| sum_axis1_s | all | parallel | library | 19.3 us | 10.1 us | 1.913 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | compiled | 91.28 ms | 73.27 ms | 1.246 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | eager | 91.28 ms | 34.88 ms | 2.617 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | compiled | 96.77 ms | 73.27 ms | 1.321 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | eager | 96.77 ms | 34.88 ms | 2.774 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | compiled | 90.13 ms | 29.26 ms | 3.08 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | eager | 90.13 ms | 18.61 ms | 4.844 | slower |  |
| gpt_l2w64_r16_c128 | all | specialized | compiled | 19.01 ms | 29.26 ms | 0.65 | faster |  |
| gpt_l2w64_r16_c128 | all | specialized | eager | 19.01 ms | 18.61 ms | 1.022 | equal |  |
| gpt_l2w64_r16_c32 | 1 | composed | compiled | 20.74 ms | 16.92 ms | 1.225 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | eager | 20.74 ms | 9.79 ms | 2.119 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | compiled | 21.63 ms | 16.92 ms | 1.278 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | eager | 21.63 ms | 9.79 ms | 2.21 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | compiled | 18.91 ms | 8.63 ms | 2.192 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | eager | 18.91 ms | 8.09 ms | 2.338 | slower |  |
| gpt_l2w64_r16_c32 | all | specialized | compiled | 5.11 ms | 8.63 ms | 0.592 | faster |  |
| gpt_l2w64_r16_c32 | all | specialized | eager | 5.11 ms | 8.09 ms | 0.632 | faster |  |
| gpt_l2w64_r4_c512 | 1 | composed | compiled | 135.26 ms | 98.38 ms | 1.375 | slower |  |
| gpt_l2w64_r4_c512 | 1 | composed | eager | 135.26 ms | 56.95 ms | 2.375 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | compiled | 146.77 ms | 98.38 ms | 1.492 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | eager | 146.77 ms | 56.95 ms | 2.577 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | compiled | 135.81 ms | 39.90 ms | 3.403 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | eager | 135.81 ms | 24.63 ms | 5.514 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | compiled | 40.47 ms | 39.90 ms | 1.014 | equal |  |
| gpt_l2w64_r4_c512 | all | specialized | eager | 40.47 ms | 24.63 ms | 1.643 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | compiled | 237.08 ms | 158.97 ms | 1.491 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | eager | 237.08 ms | 82.53 ms | 2.873 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | compiled | 270.62 ms | 158.97 ms | 1.702 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | eager | 270.62 ms | 82.53 ms | 3.279 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | compiled | 236.66 ms | 59.90 ms | 3.951 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | eager | 236.66 ms | 38.35 ms | 6.171 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | compiled | 54.77 ms | 59.90 ms | 0.914 | faster | ranges overlap |
| gpt_l4w128_r8_c128 | all | specialized | eager | 54.77 ms | 38.35 ms | 1.428 | slower |  |
| cuda_large_add_bcast | device | library | library | 21.0 us | 19.4 us | 1.079 | slower | ranges overlap |
| cuda_large_backward | device | library | compiled | 880.4 us | 522.6 us | 1.685 | slower |  |
| cuda_large_backward | device | library | library | 880.4 us | 517.8 us | 1.7 | slower |  |
| cuda_large_forward | device | library | compiled | 587.4 us | 609.6 us | 0.964 | equal |  |
| cuda_large_forward | device | library | library | 587.4 us | 654.5 us | 0.897 | faster | ranges overlap |
| cuda_large_matmul | device | library | library | 53.3 us | 47.3 us | 1.127 | slower | BloodTorch round spread >1.6x |
| cuda_large_mul | device | library | library | 21.3 us | 19.1 us | 1.117 | slower | ranges overlap |
| cuda_large_sum_axis0 | device | library | library | 29.8 us | 19.6 us | 1.525 | slower |  |
| cuda_small_add_bcast | device | library | library | 18.0 us | 13.3 us | 1.36 | slower |  |
| cuda_small_backward | device | library | compiled | 167.3 us | 336.1 us | 0.498 | faster |  |
| cuda_small_backward | device | library | library | 167.3 us | 428.0 us | 0.391 | faster |  |
| cuda_small_forward | device | library | compiled | 115.3 us | 191.9 us | 0.601 | faster |  |
| cuda_small_forward | device | library | library | 115.3 us | 192.5 us | 0.599 | faster |  |
| cuda_small_matmul | device | library | library | 18.3 us | 26.3 us | 0.698 | faster |  |
| cuda_small_mul | device | library | library | 18.1 us | 13.4 us | 1.351 | slower | BloodTorch round spread >1.6x |
| cuda_small_sum_axis0 | device | library | library | 19.4 us | 15.6 us | 1.239 | slower | ranges overlap |

| Threads | Faster | Equal | Slower | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2 | 0 | 54 | 0 |
| all | 4 | 3 | 73 | 0 |
| device | 6 | 1 | 9 | 0 |
