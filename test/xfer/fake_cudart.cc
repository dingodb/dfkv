// cudaPointerGetAttributes stand-ins with the CUDA 11/12 prefix and the
// complete 96-byte CUDA 13.5 object. Its 72-byte extension also covers the
// 64-byte reserved[8] extension used by CUDA 13.0.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef DFKV_FAKE_CUDART_ABI
#error "DFKV_FAKE_CUDART_ABI must be 11, 12 or 13"
#endif

namespace {

struct Attributes {
  int type;
  int device;
  void* device_pointer;
  void* host_pointer;
  long extended[9];
};

#if DFKV_FAKE_CUDART_ABI == 13
static_assert(sizeof(Attributes) == 96, "the CUDA 13.5 fake must write 96 bytes");
constexpr size_t kRuntimeWrites = sizeof(Attributes);
#else
// CUDA 11/12 end the meaningful prefix with int isManaged at offset 24.
constexpr size_t kRuntimeWrites = offsetof(Attributes, extended) + sizeof(int);
#endif

std::atomic<unsigned> calls{0};

}  // namespace

extern "C" {
void* fake_cudart_host_mapping = nullptr;
}

extern "C" int cudaPointerGetAttributes(void* storage, const void* ptr) {
  calls.fetch_add(1, std::memory_order_relaxed);
  std::memset(storage, 0, kRuntimeWrites);
  auto* a = static_cast<Attributes*>(storage);
  a->type = 2;  // cudaMemoryTypeDevice
  a->device = 0;
  a->device_pointer = const_cast<void*>(ptr);
  if (fake_cudart_host_mapping != nullptr) {
    a->host_pointer = fake_cudart_host_mapping;
  } else {
    a->host_pointer = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(ptr) + 0x1000);
  }
  return 0;
}

extern "C" unsigned fake_cudart_call_count() {
  return calls.load(std::memory_order_relaxed);
}
