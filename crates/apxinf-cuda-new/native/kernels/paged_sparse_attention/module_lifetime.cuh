#pragma once
#include <cuda_runtime.h>
#include <memory>
#include <mutex>

namespace apxinf::cuda_new::sparse_aot {
// Generated loaders report errors through CUTE_DSL_CUDA_ERROR_CHECK. That
// check must throw immediately: continuing after cudaGetDeviceCount fails
// would read the generated loader's uninitialized device_count. Init may
// already have published a library, so failed construction must release it.
template<auto Load, class Module>
void load_module_checked(Module& module) {
  try {
    Load(&module);
  } catch(...) {
    if(module.module) {
      (void)cudaLibraryUnload(module.module);
      module.module=nullptr;
    }
    throw;
  }
}

template<class Module>
void unload_module_noexcept(Module& module) noexcept {
  if(module.module) {
    (void)cudaLibraryUnload(module.module);
    module.module=nullptr;
  }
}

// Generated wrappers use export-global kernel handles rather than the Module
// argument. Loading a second library overwrites those handles; unloading it
// would invalidate older live executions. Share one library per export while
// any execution (including Graph-retained executions) still owns it. Loaders
// initialize all visible devices, so this cache is process-wide per export.
// The weak cache permits unloading after the last owner and subsequent reload.
template<auto Load, class Module>
std::shared_ptr<Module> acquire_module_checked() {
  static std::mutex mutex;
  static std::weak_ptr<Module> cached;
  std::lock_guard<std::mutex> lock(mutex);
  if(auto existing=cached.lock()) return existing;
  auto owner=std::shared_ptr<Module>(new Module{},[](Module* module) noexcept {
    unload_module_noexcept(*module);
    delete module;
  });
  load_module_checked<Load>(*owner);
  cached=owner;
  return owner;
}
}  // namespace apxinf::cuda_new::sparse_aot
