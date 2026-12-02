package onnx

import (
	"runtime"
	"sync"
)

// gemm adds a×b to c: a is m×k, b is k×n, c is m×n, all row-major. Rows of
// c are split across the CPUs.
func gemm(a, b, c []float32, m, k, n int) { gemmStride(a, b, c, m, k, n, n) }

// gemmStride is gemm into the first n columns of a c whose rows are ldc
// apart: a block of columns of a wider matrix.
func gemmStride(a, b, c []float32, m, k, n, ldc int) {
	workers := min(runtime.GOMAXPROCS(0), m)
	if workers <= 1 || m*k*n < 1<<16 {
		gemmRows(a, b, c, 0, m, k, n, ldc)
		return
	}
	var wg sync.WaitGroup
	chunk := (m + workers - 1) / workers
	for lo := 0; lo < m; lo += chunk {
		hi := min(lo+chunk, m)
		wg.Go(func() { gemmRows(a, b, c, lo, hi, k, n, ldc) })
	}
	wg.Wait()
}

func gemmRows(a, b, c []float32, lo, hi, k, n, ldc int) {
	// Four rows of b at a time: each pass over a row of c reads it once
	// for four multiply-adds.
	for i := lo; i < hi; i++ {
		ar := a[i*k : (i+1)*k]
		cr := c[i*ldc : i*ldc+n]
		p := 0
		for ; p+4 <= k; p += 4 {
			a0, a1, a2, a3 := ar[p], ar[p+1], ar[p+2], ar[p+3]
			b0 := b[p*n : (p+1)*n]
			b1 := b[(p+1)*n : (p+2)*n]
			b2 := b[(p+2)*n : (p+3)*n]
			b3 := b[(p+3)*n : (p+4)*n]
			b0, b1, b2, b3 = b0[:len(cr)], b1[:len(cr)], b2[:len(cr)], b3[:len(cr)]
			for j := range cr {
				cr[j] += a0*b0[j] + a1*b1[j] + a2*b2[j] + a3*b3[j]
			}
		}
		for ; p < k; p++ {
			av := ar[p]
			br := b[p*n : (p+1)*n]
			br = br[:len(cr)]
			for j := range cr {
				cr[j] += av * br[j]
			}
		}
	}
}
