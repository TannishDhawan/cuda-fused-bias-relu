ARCH ?= sm_75
NVCC = nvcc
NVCC_FLAGS = -O3 -arch=$(ARCH)
METRICS = gpu__time_duration.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum

.PHONY: all test sweep pytorch profile clean

all: bench fused profile_vec4

bench: bench.cu kernels.cuh baselines.cuh
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

fused: fused.cu baselines.cuh
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

profile_vec4: profile_vec4.cu kernels.cuh
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

test: fused
	python3 test_vs_pytorch.py
	python3 test_ext.py

sweep: bench
	mkdir -p results
	./bench > results/sweep.csv
	python3 plot_sweep.py

pytorch:
	python3 bench_pytorch.py

profile: profile_vec4
	mkdir -p results
	ncu --metrics $(METRICS) ./profile_vec4 | tee results/ncu_vec4.txt

clean:
	rm -f bench fused profile_vec4
