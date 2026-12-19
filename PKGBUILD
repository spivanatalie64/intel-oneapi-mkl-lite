# Maintainer: Natalie <natalie@localhost>

# why provides/conflicts/replaces intel-oneapi-mkl: python-pytorch has a
# hard dependency on intel-oneapi-mkl. This package satisfies that
# dependency without the 1.6 GiB intel payload. The real package and this
# one cannot coexist (same sonames), hence conflicts.
pkgname=intel-oneapi-mkl-lite
pkgver=2026.2.2
pkgrel=1
pkgdesc="Tiny ABI-compatible replacement for Intel oneAPI MKL (OpenBLAS-backed): BLAS/LAPACK, DFTI, VML, SpBLAS"
arch=('x86_64')
url="https://github.com/spivanatalie64/intel-oneapi-mkl-lite"
license=('GPL-3.0-or-later')
depends=('glibc' 'openblas')
makedepends=('gcc')
# versioned provide: anything asking for intel-oneapi-mkl>=x should accept it
provides=('intel-oneapi-mkl=2026.2.2')
conflicts=('intel-oneapi-mkl')
replaces=('intel-oneapi-mkl')
source=(
  'LICENSE'
  'Makefile'
  'mkl_lite.h'
  'mkl_blas_ext.c'
  'mkl_vml.c'
  'mkl_sparse.c'
  'mkl_dfti.c'
)
sha256sums=('SKIP' 'SKIP' 'SKIP' 'SKIP' 'SKIP' 'SKIP' 'SKIP')

build() {
  cd "$srcdir"
  make CFLAGS="$CFLAGS"
}

package() {
  # The .so names have to sit in a directory ldconfig scans, and the
  # sonames are what the dynamic loader looks up (see shim/Makefile).
  install -d "$pkgdir/usr/lib/intel-oneapi-mkl-lite"
  install -m755 lib/libmkl_intel_lp64.so.3 "$pkgdir/usr/lib/intel-oneapi-mkl-lite/"
  install -m755 lib/libmkl_gnu_thread.so.3 "$pkgdir/usr/lib/intel-oneapi-mkl-lite/"
  install -m755 lib/libmkl_core.so.3 "$pkgdir/usr/lib/intel-oneapi-mkl-lite/"
  install -m755 lib/libmkl_rt.so.3 "$pkgdir/usr/lib/intel-oneapi-mkl-lite/"
  # unversioned names for anything that links against MKL at build time
  for n in intel_lp64 gnu_thread core rt; do
    ln -s "libmkl_$n.so.3" "$pkgdir/usr/lib/intel-oneapi-mkl-lite/libmkl_$n.so"
  done
  install -d "$pkgdir/etc/ld.so.conf.d"
  echo '/usr/lib/intel-oneapi-mkl-lite' > "$pkgdir/etc/ld.so.conf.d/intel-oneapi-mkl-lite.conf"
  install -Dm644 "$srcdir/LICENSE" "$pkgdir/usr/share/licenses/$pkgname/LICENSE"
}
