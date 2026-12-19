#include "xfer/xfer_cuda.h"

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#ifndef DFKV_FAKE_CUDART_ROOT
#error "DFKV_FAKE_CUDART_ROOT must name the fake libcudart directory"
#endif

namespace dfkv::xfer {
namespace {

template <typename Scenario>
void RunInFreshProcess(Scenario&& scenario) {
  // RuntimeHostMapping caches a successful lookup process-wide. Fork before
  // the first call so every runtime version starts with an empty cache.
  std::fflush(nullptr);
  const pid_t child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    scenario();
    std::fflush(nullptr);
    ::_exit(::testing::Test::HasFailure() ? 1 : 0);
  }
  int status = 0;
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0)
      << "the scenario failed in its child process; see the failures above";
}

void CheckRuntimeAbi(const char* path, bool probe_before_load = true) {
  constexpr uint64_t kDevice = 0x100000000;
  constexpr uint64_t kHost = kDevice + 0x1000;

  if (probe_before_load) {
    // The initial NOLOAD miss must not become a permanent null cache entry.
    EXPECT_EQ(RuntimeHostMapping(kDevice), 0u);
  }
  void* runtime = ::dlopen(path, RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(runtime, nullptr) << ::dlerror();
  auto call_count = reinterpret_cast<unsigned (*)()>(
      ::dlsym(runtime, "fake_cudart_call_count"));
  ASSERT_NE(call_count, nullptr);

  EXPECT_EQ(RuntimeHostMapping(kDevice), kHost);
  EXPECT_EQ(call_count(), 1u);

  // Once resolved, concurrent callers reuse that symbol safely.
  std::atomic<int> failures{0};
  std::vector<std::thread> callers;
  for (int t = 0; t < 8; ++t) {
    callers.emplace_back([&] {
      for (int i = 0; i < 32; ++i) {
        if (RuntimeHostMapping(kDevice) != kHost) failures.fetch_add(1);
      }
    });
  }
  for (auto& caller : callers) caller.join();
  EXPECT_EQ(failures.load(), 0);
  EXPECT_EQ(call_count(), 1u + 8 * 32);
}

TEST(XferCudaRuntime, Cuda11PrefixAndLateLoad) {
  RunInFreshProcess([] { CheckRuntimeAbi(DFKV_FAKE_CUDART_ROOT "/11/libcudart.so.11.0"); });
}

TEST(XferCudaRuntime, Cuda12PrefixAndLateLoad) {
  RunInFreshProcess([] { CheckRuntimeAbi(DFKV_FAKE_CUDART_ROOT "/12/libcudart.so.12"); });
}

TEST(XferCudaRuntime, Cuda13CompleteAttributesAndLateLoad) {
  RunInFreshProcess([] { CheckRuntimeAbi(DFKV_FAKE_CUDART_ROOT "/13/libcudart.so.13"); });
}

TEST(XferCudaRuntime, Cuda13CompleteAttributesOnFirstCall) {
  RunInFreshProcess([] {
    CheckRuntimeAbi(DFKV_FAKE_CUDART_ROOT "/13/libcudart.so.13", false);
  });
}

}  // namespace
}  // namespace dfkv::xfer
