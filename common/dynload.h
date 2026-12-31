#ifndef OCC_ACCEL_DYNLOAD_H
#define OCC_ACCEL_DYNLOAD_H

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  typedef HMODULE occ_ext_lib_t;

  static inline occ_ext_lib_t occ_ext_dlopen(const char* name) {
      return name ? LoadLibraryA(name) : NULL;
  }

  static inline void* occ_ext_dlsym(occ_ext_lib_t lib, const char* sym) {
      return (lib && sym) ? (void*)GetProcAddress(lib, sym) : NULL;
  }

  static inline void occ_ext_dlclose(occ_ext_lib_t lib) {
      if (lib) FreeLibrary(lib);
  }
#else
  #include <dlfcn.h>
  typedef void* occ_ext_lib_t;

  static inline occ_ext_lib_t occ_ext_dlopen(const char* name) {
      return name ? dlopen(name, RTLD_LAZY | RTLD_LOCAL) : NULL;
  }

  static inline void* occ_ext_dlsym(occ_ext_lib_t lib, const char* sym) {
      return (lib && sym) ? dlsym(lib, sym) : NULL;
  }

  static inline void occ_ext_dlclose(occ_ext_lib_t lib) {
      if (lib) dlclose(lib);
  }
#endif

#endif /* OCC_ACCEL_DYNLOAD_H */
