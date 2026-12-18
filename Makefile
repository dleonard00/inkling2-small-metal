CXX      = xcrun -sdk macosx clang++
OBJCXX   = xcrun -sdk macosx clang++
METAL    = xcrun -sdk macosx metal
METALLIB = xcrun -sdk macosx metallib

CXXFLAGS    = -O3 -std=c++20 -arch arm64 -DACCELERATE_NEW_LAPACK -I native -I src
OBJCXXFLAGS = -O3 -std=c++20 -fobjc-arc -arch arm64 -I native
METALFLAGS  = -std=metal4.1 -O3 -ffast-math -I metal
LDFLAGS     = -lpthread -framework Metal -framework Foundation -framework Accelerate

all: build/inkling2_small.metallib build/libinkling2_small_metal.dylib build/inkling2-small-test build/inkling2-http

build:
	mkdir -p build

build/kernels_inkling2.air: metal/kernels_inkling2.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_inkling2.metal -o $@

build/inkling2_small.metallib: build/kernels_inkling2.air
	$(METALLIB) $< -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -fPIC -c native/metal_bridge.mm -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -fPIC -c src/c_api.cpp -o $@

build/libinkling2_small_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared $^ $(LDFLAGS) -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/inkling2-small-test: build/test_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

build/http_server.o: src/http_server.cpp src/bpe_detok.hpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/http_server.cpp -o $@

build/inkling2-http: build/http_server.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build
