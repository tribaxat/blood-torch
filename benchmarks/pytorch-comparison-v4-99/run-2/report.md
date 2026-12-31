Protocol version 4. Notes flag a largest-to-smallest round median ratio above 1.6 on either side. All windows remain in the record.
GPU activity during timed processes is in gpu-activity.csv (13507 samples).

BloodTorch 0.6.2 at revision `714ffeeeb4618a77153f64ad75a2c0bf8e043062` (clean checkout: True), Blood `blood 0.0.25 (#02fef4fd, store vintage #e480e909)`, PyTorch `2.16.0+cu132` with CUDA 13.2, Python 3.14.6.
AMD Ryzen 7 5700X 8-Core Processor, 8 cores and 16 logical, PyTorch default threads 8. GPU: NVIDIA GeForce RTX 3090, 621.14, 24576 MiB, 1171 MiB, 8.6, 210 MHz, 2130 MHz, 21.87 W, 40.34. Rounds: 3, windows per round: 2 warmup and 5 sample.

Time per call, median of the sample windows of all rounds. Ratio is BloodTorch divided by PyTorch: below 1, BloodTorch takes less time. BloodTorch `parallel` (threads `all`) is the `_parallel` operator with one worker per physical core. BloodTorch `into` writes into a result allocated before the windows and times only the call, while PyTorch allocates inside the window, so `into` rows are not like for like (protocol version 2). BloodTorch `composed_groups` (threads `all`) is the composed GPT through `GptTape.parallel_backward` over the same task groups as `specialized` (protocol version 4). Threads: `1` is one thread on both sides, `all` the default of each side (see the protocol), `device` the GPU.

| Case | Threads | BloodTorch | PyTorch | BloodTorch median | PyTorch median | Ratio | Verdict | Note |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| add_column_l | 1 | into | library | 2.37 ms | 1.93 ms | 1.226 | slower | ranges overlap; result allocated outside the window |
| add_column_l | 1 | library | library | 7.26 ms | 1.93 ms | 3.757 | slower |  |
| add_column_l | all | into | library | 2.43 ms | 1.91 ms | 1.272 | slower | ranges overlap; result allocated outside the window |
| add_column_l | all | library | library | 7.24 ms | 1.91 ms | 3.795 | slower |  |
| add_column_l | all | parallel | library | 6.49 ms | 1.91 ms | 3.406 | slower |  |
| add_column_s | 1 | into | library | 30.3 us | 21.3 us | 1.424 | slower | result allocated outside the window |
| add_column_s | 1 | library | library | 205.6 us | 21.3 us | 9.66 | slower |  |
| add_column_s | all | into | library | 30.7 us | 8.9 us | 3.444 | slower | result allocated outside the window |
| add_column_s | all | library | library | 199.4 us | 8.9 us | 22.349 | slower |  |
| add_column_s | all | parallel | library | 207.1 us | 8.9 us | 23.216 | slower |  |
| add_contiguous_l | 1 | into | library | 3.19 ms | 2.92 ms | 1.093 | slower | ranges overlap; result allocated outside the window |
| add_contiguous_l | 1 | library | library | 8.12 ms | 2.92 ms | 2.784 | slower |  |
| add_contiguous_l | all | into | library | 3.35 ms | 3.10 ms | 1.082 | slower | ranges overlap; result allocated outside the window |
| add_contiguous_l | all | library | library | 8.12 ms | 3.10 ms | 2.623 | slower |  |
| add_contiguous_l | all | parallel | library | 7.78 ms | 3.10 ms | 2.511 | slower |  |
| add_contiguous_s | 1 | into | library | 40.0 us | 28.5 us | 1.403 | slower | result allocated outside the window |
| add_contiguous_s | 1 | library | library | 213.8 us | 28.5 us | 7.499 | slower |  |
| add_contiguous_s | all | into | library | 39.0 us | 13.4 us | 2.909 | slower | result allocated outside the window |
| add_contiguous_s | all | library | library | 212.8 us | 13.4 us | 15.881 | slower |  |
| add_contiguous_s | all | parallel | library | 214.6 us | 13.4 us | 16.016 | slower |  |
| add_row_l | 1 | into | library | 2.48 ms | 2.05 ms | 1.211 | slower | ranges overlap; result allocated outside the window |
| add_row_l | 1 | library | library | 7.29 ms | 2.05 ms | 3.559 | slower |  |
| add_row_l | all | into | library | 2.54 ms | 1.85 ms | 1.37 | slower | ranges overlap; result allocated outside the window |
| add_row_l | all | library | library | 7.35 ms | 1.85 ms | 3.969 | slower |  |
| add_row_l | all | parallel | library | 6.48 ms | 1.85 ms | 3.498 | slower |  |
| add_row_s | 1 | into | library | 36.2 us | 22.0 us | 1.649 | slower | result allocated outside the window |
| add_row_s | 1 | library | library | 203.6 us | 22.0 us | 9.275 | slower |  |
| add_row_s | all | into | library | 36.0 us | 10.0 us | 3.59 | slower | result allocated outside the window |
| add_row_s | all | library | library | 202.4 us | 10.0 us | 20.17 | slower |  |
| add_row_s | all | parallel | library | 207.1 us | 10.0 us | 20.635 | slower |  |
| matmul_nn_l | 1 | library | library | 11.83 ms | 3.84 ms | 3.079 | slower |  |
| matmul_nn_l | all | library | library | 11.97 ms | 1.20 ms | 9.979 | slower |  |
| matmul_nn_l | all | parallel | library | 2.83 ms | 1.20 ms | 2.36 | slower | BloodTorch round spread >1.6x |
| matmul_nn_s | 1 | library | library | 166.3 us | 67.4 us | 2.466 | slower |  |
| matmul_nn_s | all | library | library | 184.0 us | 24.4 us | 7.54 | slower |  |
| matmul_nn_s | all | parallel | library | 69.8 us | 24.4 us | 2.862 | slower |  |
| matmul_nt_l | 1 | library | library | 14.35 ms | 3.89 ms | 3.688 | slower |  |
| matmul_nt_l | all | library | library | 14.33 ms | 1.36 ms | 10.575 | slower |  |
| matmul_nt_l | all | parallel | library | 3.98 ms | 1.36 ms | 2.933 | slower |  |
| matmul_nt_s | 1 | library | library | 227.9 us | 69.4 us | 3.285 | slower |  |
| matmul_nt_s | all | library | library | 241.2 us | 26.1 us | 9.25 | slower | PyTorch round spread >1.6x |
| matmul_nt_s | all | parallel | library | 76.5 us | 26.1 us | 2.934 | slower | PyTorch round spread >1.6x |
| matmul_tn_l | 1 | library | library | 11.62 ms | 3.97 ms | 2.925 | slower |  |
| matmul_tn_l | all | library | library | 11.63 ms | 844.0 us | 13.778 | slower |  |
| matmul_tn_l | all | parallel | library | 2.65 ms | 844.0 us | 3.135 | slower |  |
| matmul_tn_s | 1 | library | library | 169.5 us | 72.9 us | 2.325 | slower |  |
| matmul_tn_s | all | library | library | 188.0 us | 29.7 us | 6.334 | slower |  |
| matmul_tn_s | all | parallel | library | 68.9 us | 29.7 us | 2.321 | slower |  |
| matmul_tt_l | 1 | library | library | 12.92 ms | 4.02 ms | 3.216 | slower |  |
| matmul_tt_l | all | library | library | 12.96 ms | 1.18 ms | 10.948 | slower |  |
| matmul_tt_l | all | parallel | library | 3.98 ms | 1.18 ms | 3.366 | slower |  |
| matmul_tt_s | 1 | library | library | 244.6 us | 74.7 us | 3.273 | slower |  |
| matmul_tt_s | all | library | library | 245.4 us | 30.0 us | 8.191 | slower |  |
| matmul_tt_s | all | parallel | library | 134.2 us | 30.0 us | 4.478 | slower |  |
| mul_column_l | 1 | into | library | 2.38 ms | 1.94 ms | 1.225 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | 1 | library | library | 7.30 ms | 1.94 ms | 3.765 | slower |  |
| mul_column_l | all | into | library | 2.51 ms | 1.74 ms | 1.438 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | all | library | library | 7.49 ms | 1.74 ms | 4.298 | slower |  |
| mul_column_l | all | parallel | library | 6.54 ms | 1.74 ms | 3.751 | slower |  |
| mul_column_s | 1 | into | library | 30.9 us | 21.9 us | 1.412 | slower | result allocated outside the window |
| mul_column_s | 1 | library | library | 204.5 us | 21.9 us | 9.355 | slower |  |
| mul_column_s | all | into | library | 30.9 us | 10.3 us | 3.005 | slower | result allocated outside the window |
| mul_column_s | all | library | library | 201.6 us | 10.3 us | 19.606 | slower |  |
| mul_column_s | all | parallel | library | 209.7 us | 10.3 us | 20.392 | slower |  |
| mul_contiguous_l | 1 | into | library | 3.26 ms | 2.90 ms | 1.123 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | 1 | library | library | 8.09 ms | 2.90 ms | 2.788 | slower |  |
| mul_contiguous_l | all | into | library | 3.25 ms | 3.10 ms | 1.048 | equal | result allocated outside the window |
| mul_contiguous_l | all | library | library | 8.17 ms | 3.10 ms | 2.637 | slower |  |
| mul_contiguous_l | all | parallel | library | 7.68 ms | 3.10 ms | 2.479 | slower |  |
| mul_contiguous_s | 1 | into | library | 41.8 us | 30.1 us | 1.388 | slower | result allocated outside the window |
| mul_contiguous_s | 1 | library | library | 215.2 us | 30.1 us | 7.142 | slower |  |
| mul_contiguous_s | all | into | library | 40.3 us | 14.8 us | 2.72 | slower | result allocated outside the window |
| mul_contiguous_s | all | library | library | 205.9 us | 14.8 us | 13.896 | slower |  |
| mul_contiguous_s | all | parallel | library | 207.3 us | 14.8 us | 13.989 | slower |  |
| mul_row_l | 1 | into | library | 2.51 ms | 1.97 ms | 1.275 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | 1 | library | library | 7.31 ms | 1.97 ms | 3.71 | slower |  |
| mul_row_l | all | into | library | 2.61 ms | 1.95 ms | 1.343 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | all | library | library | 7.48 ms | 1.95 ms | 3.845 | slower |  |
| mul_row_l | all | parallel | library | 6.69 ms | 1.95 ms | 3.439 | slower |  |
| mul_row_s | 1 | into | library | 36.0 us | 21.7 us | 1.657 | slower | result allocated outside the window |
| mul_row_s | 1 | library | library | 203.2 us | 21.7 us | 9.348 | slower |  |
| mul_row_s | all | into | library | 37.1 us | 8.8 us | 4.224 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| mul_row_s | all | library | library | 209.0 us | 8.8 us | 23.782 | slower | PyTorch round spread >1.6x |
| mul_row_s | all | parallel | library | 213.5 us | 8.8 us | 24.3 | slower | PyTorch round spread >1.6x |
| sum_axis0_l | 1 | into | library | 2.32 ms | 3.13 ms | 0.741 | faster | result allocated outside the window |
| sum_axis0_l | 1 | library | library | 2.25 ms | 3.13 ms | 0.718 | faster |  |
| sum_axis0_l | all | into | library | 3.09 ms | 534.7 us | 5.771 | slower | result allocated outside the window |
| sum_axis0_l | all | library | library | 3.00 ms | 534.7 us | 5.612 | slower |  |
| sum_axis0_l | all | parallel | library | 643.0 us | 534.7 us | 1.203 | slower | ranges overlap |
| sum_axis0_s | 1 | into | library | 37.3 us | 32.3 us | 1.157 | slower | result allocated outside the window |
| sum_axis0_s | 1 | library | library | 41.9 us | 32.3 us | 1.3 | slower |  |
| sum_axis0_s | all | into | library | 47.6 us | 13.9 us | 3.422 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| sum_axis0_s | all | library | library | 43.8 us | 13.9 us | 3.151 | slower | PyTorch round spread >1.6x |
| sum_axis0_s | all | parallel | library | 23.5 us | 13.9 us | 1.69 | slower | PyTorch round spread >1.6x |
| sum_axis1_l | 1 | into | library | 1.54 ms | 1.16 ms | 1.327 | slower | result allocated outside the window |
| sum_axis1_l | 1 | library | library | 1.51 ms | 1.16 ms | 1.309 | slower |  |
| sum_axis1_l | all | into | library | 1.96 ms | 224.5 us | 8.742 | slower | result allocated outside the window |
| sum_axis1_l | all | library | library | 1.84 ms | 224.5 us | 8.186 | slower |  |
| sum_axis1_l | all | parallel | library | 441.1 us | 224.5 us | 1.964 | slower | ranges overlap |
| sum_axis1_s | 1 | into | library | 44.6 us | 33.8 us | 1.317 | slower | result allocated outside the window |
| sum_axis1_s | 1 | library | library | 44.7 us | 33.8 us | 1.32 | slower |  |
| sum_axis1_s | all | into | library | 44.8 us | 9.9 us | 4.51 | slower | result allocated outside the window |
| sum_axis1_s | all | library | library | 44.9 us | 9.9 us | 4.52 | slower |  |
| sum_axis1_s | all | parallel | library | 19.6 us | 9.9 us | 1.972 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | compiled | 91.05 ms | 74.42 ms | 1.224 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | eager | 91.05 ms | 35.42 ms | 2.57 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | compiled | 97.30 ms | 74.42 ms | 1.307 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | eager | 97.30 ms | 35.42 ms | 2.747 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | compiled | 88.93 ms | 29.38 ms | 3.027 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | eager | 88.93 ms | 18.73 ms | 4.748 | slower |  |
| gpt_l2w64_r16_c128 | all | composed_groups | compiled | 19.51 ms | 29.38 ms | 0.664 | faster |  |
| gpt_l2w64_r16_c128 | all | composed_groups | eager | 19.51 ms | 18.73 ms | 1.042 | equal |  |
| gpt_l2w64_r16_c128 | all | specialized | compiled | 18.23 ms | 29.38 ms | 0.621 | faster |  |
| gpt_l2w64_r16_c128 | all | specialized | eager | 18.23 ms | 18.73 ms | 0.974 | equal |  |
| gpt_l2w64_r16_c32 | 1 | composed | compiled | 21.12 ms | 17.15 ms | 1.231 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | eager | 21.12 ms | 9.89 ms | 2.136 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | compiled | 21.75 ms | 17.15 ms | 1.268 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | eager | 21.75 ms | 9.89 ms | 2.2 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | compiled | 18.28 ms | 8.66 ms | 2.112 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | eager | 18.28 ms | 8.12 ms | 2.252 | slower |  |
| gpt_l2w64_r16_c32 | all | composed_groups | compiled | 4.66 ms | 8.66 ms | 0.539 | faster |  |
| gpt_l2w64_r16_c32 | all | composed_groups | eager | 4.66 ms | 8.12 ms | 0.575 | faster |  |
| gpt_l2w64_r16_c32 | all | specialized | compiled | 4.15 ms | 8.66 ms | 0.479 | faster |  |
| gpt_l2w64_r16_c32 | all | specialized | eager | 4.15 ms | 8.12 ms | 0.511 | faster |  |
| gpt_l2w64_r4_c512 | 1 | composed | compiled | 136.13 ms | 98.42 ms | 1.383 | slower |  |
| gpt_l2w64_r4_c512 | 1 | composed | eager | 136.13 ms | 57.07 ms | 2.385 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | compiled | 146.17 ms | 98.42 ms | 1.485 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | eager | 146.17 ms | 57.07 ms | 2.561 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | compiled | 135.41 ms | 40.01 ms | 3.385 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | eager | 135.41 ms | 24.96 ms | 5.426 | slower |  |
| gpt_l2w64_r4_c512 | all | composed_groups | compiled | 40.57 ms | 40.01 ms | 1.014 | equal |  |
| gpt_l2w64_r4_c512 | all | composed_groups | eager | 40.57 ms | 24.96 ms | 1.626 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | compiled | 41.55 ms | 40.01 ms | 1.039 | equal |  |
| gpt_l2w64_r4_c512 | all | specialized | eager | 41.55 ms | 24.96 ms | 1.665 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | compiled | 238.64 ms | 160.29 ms | 1.489 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | eager | 238.64 ms | 82.82 ms | 2.881 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | compiled | 272.26 ms | 160.29 ms | 1.699 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | eager | 272.26 ms | 82.82 ms | 3.287 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | compiled | 231.20 ms | 60.92 ms | 3.795 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | eager | 231.20 ms | 40.31 ms | 5.735 | slower |  |
| gpt_l4w128_r8_c128 | all | composed_groups | compiled | 55.74 ms | 60.92 ms | 0.915 | faster | ranges overlap |
| gpt_l4w128_r8_c128 | all | composed_groups | eager | 55.74 ms | 40.31 ms | 1.383 | slower | ranges overlap |
| gpt_l4w128_r8_c128 | all | specialized | compiled | 53.95 ms | 60.92 ms | 0.886 | faster |  |
| gpt_l4w128_r8_c128 | all | specialized | eager | 53.95 ms | 40.31 ms | 1.338 | slower | ranges overlap |
| cuda_large_add_bcast | device | library | library | 21.9 us | 22.1 us | 0.989 | equal | BloodTorch round spread >1.6x |
| cuda_large_backward | device | library | compiled | 859.9 us | 549.3 us | 1.565 | slower |  |
| cuda_large_backward | device | library | library | 859.9 us | 555.3 us | 1.549 | slower |  |
| cuda_large_forward | device | library | compiled | 574.3 us | 616.8 us | 0.931 | faster | ranges overlap |
| cuda_large_forward | device | library | library | 574.3 us | 671.6 us | 0.855 | faster | ranges overlap |
| cuda_large_matmul | device | library | library | 53.6 us | 46.4 us | 1.155 | slower | BloodTorch round spread >1.6x |
| cuda_large_mul | device | library | library | 20.7 us | 21.8 us | 0.949 | faster | ranges overlap |
| cuda_large_sum_axis0 | device | library | library | 30.7 us | 32.8 us | 0.937 | faster | ranges overlap; PyTorch round spread >1.6x |
| cuda_small_add_bcast | device | library | library | 18.3 us | 13.2 us | 1.384 | slower |  |
| cuda_small_backward | device | library | compiled | 168.0 us | 395.3 us | 0.425 | faster |  |
| cuda_small_backward | device | library | library | 168.0 us | 423.5 us | 0.397 | faster |  |
| cuda_small_forward | device | library | compiled | 115.5 us | 192.6 us | 0.6 | faster |  |
| cuda_small_forward | device | library | library | 115.5 us | 179.9 us | 0.642 | faster |  |
| cuda_small_matmul | device | library | library | 20.7 us | 43.3 us | 0.478 | faster | ranges overlap; BloodTorch round spread >1.6x; PyTorch round spread >1.6x |
| cuda_small_mul | device | library | library | 17.9 us | 11.7 us | 1.527 | slower |  |
| cuda_small_sum_axis0 | device | library | library | 19.1 us | 18.1 us | 1.057 | slower | ranges overlap; PyTorch round spread >1.6x |

| Threads | Faster | Equal | Slower | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2 | 0 | 54 | 0 |
| all | 8 | 5 | 75 | 0 |
| device | 9 | 1 | 6 | 0 |
