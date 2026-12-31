ARCH ?= sm_75
NVCC = nvcc
NVCC_FLAGS = -O3 -arch=$(ARCH)

all: bench profile_vec4

bench: bench.cu kernels.cuh
	$(NVCC) $(NVCC_FLAGS) -o bench bench.cu

profile_vec4: profile_vec4.cu kernels.cuh
	$(NVCC) $(NVCC_FLAGS) -o profile_vec4 profile_vec4.cu

profile: profile_vec4
	ncu --metrics gpu__time_duration.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum ./profile_vec4

pytorch:
	python3 bench_pytorch.py

clean:
	rm -f bench profile_vec4
