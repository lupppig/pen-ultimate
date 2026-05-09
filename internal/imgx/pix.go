package imgx

import (
	"runtime"
	"sync"
)

func Get16(p []byte, i int) uint16 {
	return uint16(p[i])<<8 | uint16(p[i+1])
}

func Set16(p []byte, i int, v uint16) {
	p[i] = byte(v >> 8)
	p[i+1] = byte(v)
}

func ParallelRows(h int, fn func(y0, y1 int)) {
	n := runtime.NumCPU()
	rowsPer := (h + n - 1) / n
	var wg sync.WaitGroup
	for w := 0; w < n; w++ {
		y0 := w * rowsPer
		y1 := y0 + rowsPer
		if y1 > h {
			y1 = h
		}
		if y0 >= y1 {
			continue
		}
		wg.Add(1)
		go func(a, b int) {
			defer wg.Done()
			fn(a, b)
		}(y0, y1)
	}
	wg.Wait()
}

func Hash01(x, y int, salt uint64) float64 {
	h := uint64(int64(x))*0x9E3779B97F4A7C15 ^ uint64(int64(y))*0xBF58476D1CE4E5B9 ^ salt
	h ^= h >> 30
	h *= 0xBF58476D1CE4E5B9
	h ^= h >> 27
	h *= 0x94D049BB133111EB
	h ^= h >> 31
	return float64(h>>11) * (1.0 / 9007199254740992.0)
}

