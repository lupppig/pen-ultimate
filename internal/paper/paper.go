package paper

import (
	"image"
	"math"
	"math/rand"
	"runtime"
	"sync"

	"sketch/internal/imgx"
)

func Synthesize(tp string, w, h int) *image.Gray16 {
	img := image.NewGray16(image.Rect(0, 0, w, h))
	var baseMin, baseMax float64
	var fiberBias float64 = 1.0
	switch tp {
	case "fabriano":
		baseMin = 0.94
		baseMax = 0.995
		fiberBias = 1.6
	case "newsprint":
		baseMin = 0.88
		baseMax = 0.97
		fiberBias = 1.2
	default:
		baseMin = 0.94
		baseMax = 0.995
	}
	scale := 0.02
	seed := uint64(rand.Int63())
	numWorkers := runtime.NumCPU()
	rowsPer := (h + numWorkers - 1) / numWorkers
	var wg sync.WaitGroup
	for wid := 0; wid < numWorkers; wid++ {
		startY := wid * rowsPer
		endY := startY + rowsPer
		if endY > h {
			endY = h
		}
		if startY >= endY {
			continue
		}
		wg.Add(1)
		go func(y0, y1 int) {
			defer wg.Done()
			for y := y0; y < y1; y++ {
				rowBase := y * img.Stride
				for x := 0; x < w; x++ {
					fx := float64(x) * scale
					fy := float64(y) * scale * fiberBias
					v := noise2D(fx, fy, seed)
					v = v*(baseMax-baseMin) + baseMin
					if v > baseMax {
						v = baseMax
					}
					if v < baseMin {
						v = baseMin
					}
					q := uint16(v*65535.0 + 0.5)
					img.Pix[rowBase+x*2] = byte(q >> 8)
					img.Pix[rowBase+x*2+1] = byte(q)
				}
			}
		}(startY, endY)
	}
	wg.Wait()
	return img
}

func noise2D(x, y float64, seed uint64) float64 {
	ix := int(math.Floor(x))
	iy := int(math.Floor(y))
	fx := x - float64(ix)
	fy := y - float64(iy)
	u := fade(fx)
	v := fade(fy)
	n00 := randDot(ix, iy, seed)
	n10 := randDot(ix+1, iy, seed)
	n01 := randDot(ix, iy+1, seed)
	n11 := randDot(ix+1, iy+1, seed)
	x1 := n00 + u*(n10-n00)
	x2 := n01 + u*(n11-n01)
	return x1 + v*(x2-x1)
}

func fade(t float64) float64 {
	return t * t * t * (t*(t*6-15) + 10)
}

func randDot(ix, iy int, seed uint64) float64 {
	h := uint64(int64(ix))*0x9E3779B97F4A7C15 ^ uint64(int64(iy))*0xBF58476D1CE4E5B9 ^ seed
	h ^= h >> 30
	h *= 0xBF58476D1CE4E5B9
	h ^= h >> 27
	h *= 0x94D049BB133111EB
	h ^= h >> 31
	return float64(h>>11)*(1.0/9007199254740992.0)*2.0 - 1.0
}


func Invert(img *image.Gray16) *image.Gray16 {
	bounds := img.Bounds()
	dst := image.NewGray16(bounds)
	w := bounds.Dx()
	h := bounds.Dy()
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowSrc := y * img.Stride
			rowDst := y * dst.Stride
			for x := 0; x < w; x++ {
				v := 0xFFFF - imgx.Get16(img.Pix, rowSrc+x*2)
				imgx.Set16(dst.Pix, rowDst+x*2, v)
			}
		}
	})
	return dst
}

func smoothstep(a, b, x float64) float64 {
	if b == a {
		if x >= a {
			return 1
		}
		return 0
	}
	t := (x - a) / (b - a)
	if t < 0 {
		t = 0
	} else if t > 1 {
		t = 1
	}
	return t * t * (3 - 2*t)
}

func Composite(strokes, paper *image.Gray16) *image.Gray16 {
	bounds := strokes.Bounds()
	dst := image.NewGray16(bounds)
	w := bounds.Dx()
	h := bounds.Dy()
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowS := y * strokes.Stride
			rowP := y * paper.Stride
			rowD := y * dst.Stride
			for x := 0; x < w; x++ {
				strokeVal := float64(imgx.Get16(strokes.Pix, rowS+x*2)) / 65535.0
				paperVal := float64(imgx.Get16(paper.Pix, rowP+x*2)) / 65535.0
				tooth := smoothstep(0.90, 0.99, paperVal)
				effInk := strokeVal * (0.82 + 0.18*tooth)
				if effInk > 1 {
					effInk = 1
				}
				result := paperVal * (1.0 - effInk)
				imgx.Set16(dst.Pix, rowD+x*2, uint16(result*65535.0+0.5))
			}
		}
	})
	return dst
}

func ApplyGrain(img *image.Gray16, sigma float64) *image.Gray16 {
	bounds := img.Bounds()
	dst := image.NewGray16(bounds)
	w := bounds.Dx()
	h := bounds.Dy()
	rootSeed := rand.Int63()
	imgx.ParallelRows(h, func(y0, y1 int) {
		r := rand.New(rand.NewSource(rootSeed ^ int64(uint64(y0)*0x9E3779B97F4A7C15)))
		for y := y0; y < y1; y++ {
			rowSrc := y * img.Stride
			rowDst := y * dst.Stride
			for x := 0; x < w; x++ {
				noise := (r.Float64()*2 - 1) * sigma * 65535.0
				val := float64(imgx.Get16(img.Pix, rowSrc+x*2)) + noise
				if val < 0 {
					val = 0
				}
				if val > 0xFFFF {
					val = 0xFFFF
				}
				imgx.Set16(dst.Pix, rowDst+x*2, uint16(val+0.5))
			}
		}
	})
	return dst
}

func ApplyVignette(img *image.Gray16, strength float64) *image.Gray16 {
	bounds := img.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	cx := float64(w) / 2
	cy := float64(h) / 2
	maxDist := math.Sqrt(cx*cx + cy*cy)
	dst := image.NewGray16(bounds)
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowSrc := y * img.Stride
			rowDst := y * dst.Stride
			dy := float64(y) - cy
			for x := 0; x < w; x++ {
				dx := float64(x) - cx
				dist := math.Sqrt(dx*dx+dy*dy) / maxDist
				vignette := 1.0 - dist*dist*strength
				if vignette < 0 {
					vignette = 0
				}
				val := float64(imgx.Get16(img.Pix, rowSrc+x*2)) * vignette
				imgx.Set16(dst.Pix, rowDst+x*2, uint16(val+0.5))
			}
		}
	})
	return dst
}
