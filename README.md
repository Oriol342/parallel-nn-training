# Parallelizing a Neural Network Trainer in C: OpenMP, MPI and OpenACC

**[Català](README-catalan.md)**

Course project for *High Performance Computing* (Computació d'Altes Prestacions), BSc in Computational Mathematics and Data Analytics, Universitat Autònoma de Barcelona (2026–2027).

We parallelized the same C program, a multilayer perceptron trained for image recognition, three times: for a multi-core CPU with **OpenMP**, for distributed memory with **MPI**, and for an NVIDIA GPU with **OpenACC**. Every run was launched on the university cluster through SLURM.

> **About the code.** The base program was provided by the course and, at the instructors' request, the source code is not published. This repository documents the approach, the decisions and the results. We are happy to walk through the implementation on request.

## Highlights

| Part | Platform | Best time | Sequential time | Speedup |
|---|---|---|---|---|
| OpenMP | 12 CPU threads | 5.72 s | 40.74 s | **7.1×** |
| MPI | 6 processes | 3.80 s | 12.10 s | **3.2×** |
| OpenACC | NVIDIA RTX 5070 | 1.06 s | 6.53 s | **6.2×** |

Each speedup is measured against the sequential time on the same hardware, so the rows are not comparable with each other. Test accuracy stays at about 98 % (≈ 929 / 946 images) in every version.

## The program

- Fully connected network with 1024 → 500 → 300 → 135 → 10 neurons: ReLU in the hidden layers, sigmoid at the output, binary cross-entropy loss.
- Mini-batch gradient descent with batches of 50 images, 10 epochs, 1,934 training images and 946 test images.
- Six training functions: `feed_input`, `init_deltas`, `forward_prop`, `compute_loss`, `back_prop` and `update_weights`.

Our work was deciding where and how to parallelize, measuring every decision, and restructuring the code where its original structure blocked parallelism.

## Methodology

- Every configuration was run several times (10 runs while tuning, 20 for the final comparisons). Tables show mean ± standard deviation.
- Speedup $S_p = T_1 / T_p$ and efficiency $E_p = S_p / p$.
- Final results are compared against reference times given by the course.
- Tools: GCC, Open MPI, NVIDIA HPC SDK (`nvc`), SLURM, Nsight Systems (`nsys`), `perf`, Git, and Python to collect and summarize the runs.


---

## Part 1: OpenMP (shared memory)

### Approach

Loop-level parallelism, one function at a time. Each function was first parallelized and timed on its own, with the rest sequential. Then the functions were added one by one on top of the two that clearly paid off.

### Key findings

- **Small loops are slower in parallel on their own.** `feed_input` copies 1,024 values per image, and `init_deltas`, `compute_loss` and `update_weights` do similarly light work. Parallelized alone, each one made the program slower or left it unchanged, because creating and synchronizing threads cost more than the work itself. Once `forward_prop` and `back_prop` were parallel, adding them still helped (see the table below).
- **A local accumulator beat parallelism.** In `forward_prop`, accumulating each neuron's weighted sum in a local variable instead of writing to a shared array on every iteration cut the *sequential* time from 40.7 s to 28.9 s, and the instruction count from about 203 G to 135 G (measured with `perf`). The inner loop was then vectorized with an `omp simd` reduction.
- **Race conditions in `back_prop`.** Our first version lost accuracy. Loops inside a parallel region with no work-sharing directive are executed by *every* thread, so gradients were accumulated several times. Running them on a single thread fixed correctness but kept that part serial. Atomic updates were too slow (133,350 atomic operations per call). The final version uses an array reduction on the propagated error, which took `back_prop` alone from 26.9 s to 10.1 s with 10 threads.
- **Static scheduling wins.** Iterations have nearly the same cost, so dynamic or guided schedules only add overhead: they were 4–11 % slower in `forward_prop` and 28–99 % slower in `back_prop`.

### Building up the final version (8 threads, 10 runs each)

| Parallelized functions | Time (s) |
|---|---|
| `forward_prop` + `back_prop` | 8.37 ± 0.09 |
| + `feed_input` | 7.19 ± 0.04 |
| + `init_deltas` | 6.97 ± 0.14 |
| + `compute_loss` | 6.91 ± 0.04 |
| + `update_weights` | 6.42 ± 0.04 |

`compute_loss` made almost no difference in mean time. We kept it because the runs had lower variance with it.

### Final results (20 runs each)

| Threads | Time (s) | Speedup | Efficiency | Course reference (s) |
|---|---|---|---|---|
| 2 | 20.41 ± 0.04 | 2.00 | 1.00 | 22.54 |
| 4 | 10.71 ± 0.04 | 3.80 | 0.95 | 11.73 |
| 6 | 7.75 ± 0.03 | 5.26 | 0.88 | 8.31 |
| 12 | 5.72 ± 0.14 | 7.12 | 0.59 | 5.26 |

Speedup is computed against the reference sequential time (40.74 s). With 2, 4 and 6 threads, all 20 runs were faster than the reference. With 12 threads we were 8.7 % slower.

![OpenMP speedup and efficiency](figures/openmp_scaling.png)

---

## Part 2: MPI (distributed memory)

### Approach

Epochs and batches cannot run in parallel: each batch starts from the weights updated by the previous one. Instead, we split the images **within each batch**.

- Process *r* handles images *r*, *r + P*, *r + 2P*, … of the batch and accumulates its own gradients.
- At the end of the batch, one in-place `MPI_Allreduce` per layer sums the weight gradients and another the bias gradients. Every process gets the global gradient and applies the same update, so all copies of the network stay identical.
- The loss is combined with `MPI_Reduce` once per epoch, only for printing.

Our first version used `MPI_Reduce` followed by `MPI_Bcast`. Merging them into `MPI_Allreduce` halved the number of collective calls per layer (from 4 to 2).

### Results (20 runs each)

| Partition | Processes | Time (s) | Speedup | Efficiency | Course reference (s) |
|---|---|---|---|---|---|
| `nodo.q` | 2 | 30.77 ± 1.22 | 1.32 | 0.66 | 29.47 |
| `nodo.q` | 4 | 18.91 ± 0.70 | 2.15 | 0.54 | 18.38 |
| `nodo.q` | 6 | 18.80 ± 0.49 | 2.17 | 0.36 | 17.82 |
| `new-nodo.q` | 2 | 6.58 ± 0.10 | 1.84 | 0.92 | 6.93 |
| `new-nodo.q` | 4 | 4.12 ± 0.09 | 2.94 | 0.73 | 3.90 |
| `new-nodo.q` | 6 | 3.80 ± 0.20 | 3.18 | 0.53 | 3.58 |

Speedups use the reference sequential time of each partition (40.74 s and 12.10 s). We were within 2.9–6.3 % of the reference times and faster than it with 2 processes on `new-nodo.q`.

### Why it scales less

Every batch of 50 images ends with an all-reduce of about 704,000 weight gradients (≈ 2.8 MB). With 6 processes, each one handles only 8–9 images per batch, so communication weighs more and more. On `nodo.q`, going from 4 to 6 processes barely changes the time (18.9 s to 18.8 s).

![MPI speedup](figures/mpi_speedup.png)

---

## Part 3: OpenACC (GPU)

### Approach

- **Data stays on the GPU.** Everything is uploaded once at the start and freed at the end. During training, only the loss (once per epoch) and the final predictions are copied back. This required converting images and targets from arrays of pointers into contiguous arrays.
- **Asynchronous queue.** Every kernel is queued asynchronously on the same queue, so dependencies are respected without blocking. The CPU waits only before reading results.
- **`back_prop` restructured** into three independent steps (error and bias gradients, weight gradients, error for the previous layer). The previous layer's error used to be accumulated from the outer loop, which causes race conditions on a GPU. We rewrote it so each thread computes one complete sum, which removes atomics entirely while keeping the same summation order.
- **Loss computed on the GPU, inside `back_prop`**, instead of `compute_loss` returning one value to the CPU per image.

### Results (10 runs each, without profiler)

| Version | Time (s) | Speedup |
|---|---|---|
| Sequential | 6.53 | 1.00 |
| First GPU version (RTX 5070) | 3.18 | 2.05 |
| Optimized (RTX 3080) | 1.34 ± 0.03 | 4.87 |
| Optimized (RTX 5070) | 1.06 ± 0.01 | **6.17** |

The sequential baseline is our own optimized sequential code, not the original program.

### What profiling revealed (Nsight Systems, RTX 5070)

The first GPU version made 19,000 GPU→CPU copies. That is 38 batches × 50 images × 10 epochs: exactly one copy per training image, caused by `compute_loss` returning its result to the CPU. Each copy also forced a synchronization, which blocked the asynchronous queue.

| Metric | First version | Optimized | Change |
|---|---|---|---|
| CPU–GPU synchronizations | 701,453 | 42 | −99.99 % |
| Kernel launches | 350,716 | 312,726 | −10.8 % |
| GPU→CPU copies | 19,001 | 11 | −99.94 % |
| GPU→CPU volume | 0.190 MB | 0.039 MB | −79 % |
| Time in CUDA API calls | 2,688 ms | 1,024 ms | −61.9 % |

Every count matches what we calculated by hand before profiling, including the 11 remaining copies (10 loss transfers and 1 for the predictions). In the optimized version, almost all the remaining API time (997 of 1,024 ms) goes to launching kernels, so the next step would be fusing small kernels.

![OpenACC profiling](figures/openacc_profiling.png)

### Two surprises

- **Low loss, bad accuracy.** In an intermediate version where only data management was moved to the GPU, the loss went down to 0.010 but test accuracy dropped to 146 / 946. Training still ran on the CPU while the GPU kept the initial weights, and copying them back at the end overwrote the trained ones.
- **The profiler changes the ranking.** Under `nsys`, the RTX 3080 looked 4 % faster than the RTX 5070. Without the profiler, the RTX 5070 is 21 % faster. Profiler overhead was different on each node, so we compare GPUs using unprofiled runs only.

---

## What we learned

- **Overhead vs work.** Parallelizing pays off only when each thread has enough work. Small loops slow the program down on their own.
- **Memory access matters as much as thread count.** Changing how one sum was accumulated sped up the sequential code more than several of our parallelizations.
- **Synchronization granularity sets the limit.** One all-reduce per batch in MPI and one CPU–GPU round trip per image in OpenACC were the main bottlenecks.
- **Profile, then check with arithmetic.** Predicting the expected number of copies and launches let us find the cause of each bottleneck exactly.
- **Correctness first.** A faster version that loses accuracy is not an improvement.

## Authors

- [Miguel Arlindo Correia Salgueiro](https://github.com/miguelcorreiasalgueiro) 
- [Oriol Figueras Ollé](https://github.com/Oriol342).
