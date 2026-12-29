# CPU instruction and page-fault probes

Linux x86-64, glibc 2.36-9+deb12u13, PyTorch 2.9.1, CPython 3.11, Intel Xeon Platinum 8582C. All trials used a single physical core (CPU 54) in NUMA 0, normal 4 KiB pages, default system configuration. Run the scripts in a working copy of this directory. Build the original [copy_probe extension](../baseline/src/lib.rs) separately.

    bash ../baseline/build.sh
    PYTHONPATH="$PWD/../baseline" CPU=54 bash run.sh

These probes require glibc, AVX2, GCC, NumPy and Torch. Running the scripts overwrites logs and CSV files. The ELF offsets in the [default](default.txt) and [high-threshold](high.txt) samples describe the specific original builds. The archive omits generated disassembly. kernel.py only reads the optional threshold and GOT values on matching library hashes. kernel.py samples its own instruction pointer via SIGPROF in a separate phase. No system settings are changed. The high test only raises the libc REP threshold for that child process.

## Replaying current Torch and Rust kernels

kernel.py copies 512 shuffled rows from contiguous memory, using the same byte buffers over multiple trials with fixed addresses. One case is 256 KiB per row. Another has randomly sized rows averaging about 256 KiB. The source and destination are separate private anonymous mappings. The target pages are either already resident or reset before timing via madvise(MADV_DONTNEED). Building the row Tensor views and Rust index vectors is excluded. The kernel call includes the runtime wrappers. No communication or TQ scheduling. Two warm-up rounds followed by nine shuffled rounds per case.

The Rust extension calls memcpy@GLIBC_2.14. For 512 x 256 KiB, the selected implementation used REP MOVSB at libc.so.6+0x16dab5 (421 of 430 samples). Torch used AVX2 vmovdqu inside direct_copy_kernel at libtorch_cpu.so+0x6c3e183 (348 of 395 samples). The destination page reset yielded 32,769 minor faults because the mmap offset was 16 bytes. The median was 59.60 ms with Rust and 49.33 ms with Torch. The resident pairs measured 11.56 / 18.75 ms, respectively. The comparison against Torch includes its operator overhead.

The high test changed only the child process libc REP start threshold from 2,112 bytes to 1 MiB. For these spans the same Rust extension used vmovdqa64 at libc.so.6+0x16d9f6 (342 of 386 samples). Its median on the same cold workload fell to 45.07 ms. Torch was at 48.31 ms. On cold ragged rows Rust went from 56.83 to 46.62 ms. Torch went from 47.06 to 48.59 ms. Counts were 32,254 in every ragged trial with target reset. This process-local diagnostic is not a deployment recommendation.

## Same-process isolation without any TQ or Torch calls

density.py uses a separate diagnostic C harness for 512 x 256 KiB shuffled ranges. All ranges are page aligned. Reset the first k pages of each target row before timing, leaving the other pages resident. Record all 7 trials per setting, shuffled across functions and k. Actual minor faults exactly matched 512 x k in every timed observation. An explicit REP MOVSB per row measured 12.35 ms for zero faults and 57.91 ms for all 32,768 faults. An AVX2 copy measured 12.49 and 45.25 ms. Keeping REP MOVSB but limiting each instruction to one target page measured 12.21 and 46.05 ms. The source stays resident throughout.

page.py compares 4 KiB slices with and without first reaching the target page boundary. The source starts 16 bytes into a page. For a destination starting 1,123 bytes into its page, whole-row REP, fixed 4 KiB REP and page-boundary-limited REP took 60.25, 61.58 and 50.48 ms. Each trial had the same 32,769 minor faults. This supports the hypothesis of extra cost when REP faults part-way through a range. Neither the signal profiler nor the user and system time fields can attribute the internal hardware, kernel fault handling and restart costs separately. The results are local to this CPU and libc build.
