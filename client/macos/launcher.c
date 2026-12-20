// 在主进程内装载 Python，保留 Finder、Dock 与 WKWebView 所需的应用身份。
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    uint32_t size = PATH_MAX;
    char exe[PATH_MAX], home[PATH_MAX];
    if (_NSGetExecutablePath(exe, &size) || !realpath(exe, home)) return 1;
    char *tail = strrchr(home, '/');
    if (!tail) return 1;
    *tail = 0;
    if (chdir(home) || chdir("../Resources") || !realpath("python", home)) return 1;
    unsetenv("__PYVENV_LAUNCHER__");
    unsetenv("PYTHONPATH");
    setenv("PYTHONHOME", home, 1);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
    void *lib = dlopen("./python/lib/libpython3.11.dylib", RTLD_NOW | RTLD_GLOBAL);
    int (*python_main)(int, char **) = lib ? dlsym(lib, "Py_BytesMain") : NULL;
    if (!python_main) {
        fprintf(stderr, "Python: %s\n", dlerror());
        return 1;
    }
    char **args = calloc(argc + 2, sizeof(char *));
    if (!args) return 1;
    args[0] = "./python/bin/python3.11";
    args[1] = "client/macos/main.py";
    int count = 2;
    for (int i = 1; i < argc; i++)
        if (strncmp(argv[i], "-psn_", 5)) args[count++] = argv[i];
    return python_main(count, args);
}
