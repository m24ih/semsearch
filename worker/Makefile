CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
LDFLAGS ?= -lllama -lmtmd -lggml

all: semsearch-worker

semsearch-worker: semsearch_worker.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f semsearch-worker
