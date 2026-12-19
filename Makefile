# why the four SONAMEs: libtorch_cpu.so has DT_NEEDED entries for
# libmkl_intel_lp64.so.3, libmkl_gnu_thread.so.3 and libmkl_core.so.3.
# ldconfig indexes libraries by their SONAME, not by file name, so a
# symlink with a different SONAME would never be found at runtime.
# Four links of the same objects, one soname each.
#
# The libraries live in /usr/lib/intel-oneapi-mkl-lite/ and are exposed
# through /etc/ld.so.conf.d/intel-oneapi-mkl-lite.conf (see PKGBUILD).

CC ?= gcc
CFLAGS ?= -O2 -g
override CFLAGS += -fPIC -Wall -Wextra
LIBS = -lopenblas -lm

SRCS = mkl_blas_ext.c mkl_vml.c mkl_sparse.c mkl_dfti.c
OBJS = $(SRCS:.c=.o)
SONAMES = libmkl_intel_lp64.so.3 libmkl_gnu_thread.so.3 libmkl_core.so.3 libmkl_rt.so.3

all: $(addprefix lib/,$(SONAMES))

lib/%.o: %.c mkl_lite.h
	@mkdir -p lib
	$(CC) $(CFLAGS) -c $< -o $@

lib/%.so.3: $(addprefix lib/,$(OBJS))
	$(CC) -shared -Wl,-soname,$(notdir $@) -o $@ $(addprefix lib/,$(OBJS)) $(LIBS)

# dev-only: the C tests live in ../test relative to this directory
test: all
	$(CC) $(CFLAGS) -I. test/test_shim.c -o lib/test_shim lib/libmkl_intel_lp64.so.3 -lm
	LD_LIBRARY_PATH=lib ./lib/test_shim

clean:
	rm -f lib/*.o $(addprefix lib/,$(SONAMES)) lib/test_shim

.PHONY: all test clean
