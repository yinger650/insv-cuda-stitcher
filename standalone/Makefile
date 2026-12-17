CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= native
NVCC ?= $(CUDA_HOME)/bin/nvcc
COMMON = ../reconstruction/stitch/cuda
BUILD = ../build/standalone
PROGRAM = ../build/insv-stitch
AV = libavformat libavcodec libavutil
# An NVIDIA-enabled FFmpeg in a custom prefix can coexist with distro
# development packages lacking CUDA. Respect explicit pkg-config paths.
FFMPEG_PREFIX ?= $(abspath $(dir $(realpath $(shell command -v ffmpeg)))/..)
AV_PC = $(wildcard $(FFMPEG_PREFIX)/lib/pkgconfig/libavcodec.pc)
PKG_CONFIG ?= pkg-config
AV_CONFIG = PKG_CONFIG_PATH="$(PKG_CONFIG_PATH)$(if $(AV_PC),:$(dir $(AV_PC)))" $(PKG_CONFIG)
CXXFLAGS += -O3 -std=c++17 -Wall -Wextra -Wpedantic -ffp-contract=off
CPPFLAGS += -I$(COMMON) -I$(CUDA_HOME)/include $(shell $(AV_CONFIG) --cflags $(AV))
GPUFLAGS = -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(COMMON)
LDLIBS += $(shell $(AV_CONFIG) --libs $(AV)) -L$(CUDA_HOME)/lib64 -lcudart -lpthread -ldl
SOURCES = main.cpp insv.cpp stabilize.cpp
GPU = stitch.cu seam.cu render_stitch.cu temporal_median.cu
OBJECTS = $(addprefix $(BUILD)/,$(SOURCES:.cpp=.o) $(GPU:.cu=.o))
vpath %.cu $(COMMON)
.PHONY: all clean check check-gpu
all: $(PROGRAM)
$(PROGRAM): $(OBJECTS)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@
$(BUILD):
	mkdir -p $@
$(BUILD)/%.o: %.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
$(BUILD)/stitch.o: GPUFLAGS += --fmad=false -Xcompiler=-ffp-contract=off
$(BUILD)/%.o: %.cu | $(BUILD)
	$(NVCC) $(GPUFLAGS) -MMD -MP -c $< -o $@
check: $(BUILD)/test
check-gpu: $(BUILD)/test-gpu
check check-gpu:
	@work=$$(mktemp -d) || exit 1; trap 'rm -f "$$work/input.insv"; rmdir "$$work"' EXIT; "$<" "$$work/input.insv"
$(BUILD)/test: test.cpp insv.cpp stabilize.cpp insv.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) test.cpp insv.cpp stabilize.cpp -o $@
$(BUILD)/test-gpu: test.cpp test_gpu.cpp insv.hpp stitch.hpp $(filter-out $(BUILD)/main.o,$(OBJECTS))
	$(CXX) $(CXXFLAGS) -DINSV_TEST_GPU -I$(CUDA_HOME)/include $(filter %.cpp %.o,$^) -L$(CUDA_HOME)/lib64 -lcudart -o $@
clean:
	rm -f $(PROGRAM) $(BUILD)/test $(BUILD)/test-gpu $(OBJECTS) $(OBJECTS:.o=.d)
-include $(OBJECTS:.o=.d)
