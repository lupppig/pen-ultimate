package saliency

import (
	"image"
	"math"
	"sort"

	"sketch/internal/imgx"
)

type Config struct {
	EdgeWeight       float64
	CenterWeight     float64
	UniformityWeight float64
	CenterSigmaFrac  float64
	SmoothSigma      float64
	UniformityRadius int
	Floor            float64
}

func DefaultConfig() Config {
	return Config{
		EdgeWeight:       0.65,
		CenterWeight:     0.30,
		UniformityWeight: 0.05,
		CenterSigmaFrac:  0.40,
		SmoothSigma:      36,
		UniformityRadius: 12,
		Floor:            0.0,
	}
}

func Compute(edgeMap, workingGray *image.Gray16, cfg Config) *image.Gray16 {
	bounds := edgeMap.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	n := w * h

	edge := make([]float32, n)
	{
		buf := make([]float32, n)
		for y := 0; y < h; y++ {
			rowSrc := y * edgeMap.Stride
			rowOut := y * w
			for x := 0; x < w; x++ {
				buf[rowOut+x] = float32(imgx.Get16(edgeMap.Pix, rowSrc+x*2))
			}
		}
		minSide := w
		if h < minSide {
			minSide = h
		}
		boxR := minSide / 40
		if boxR < 1 {
			boxR = 1
		}
		blurred := boxBlur2D(buf, w, h, boxR)
		p99 := percentile(blurred, 0.99)
		if p99 < 1 {
			p99 = 1
		}
		for i, v := range blurred {
			t := float64(v) / p99
			if t > 1 {
				t = 1
			}
			edge[i] = float32(t)
		}
	}

	center := make([]float32, n)
	{
		cx := float64(w) / 2
		cy := float64(h) / 2
		minSide := w
		if h < minSide {
			minSide = h
		}
		sigma := cfg.CenterSigmaFrac * float64(minSide)
		if sigma < 1 {
			sigma = 1
		}
		twoSigSq := 2 * sigma * sigma
		for y := 0; y < h; y++ {
			dy := float64(y) - cy
			rowOut := y * w
			for x := 0; x < w; x++ {
				dx := float64(x) - cx
				center[rowOut+x] = float32(math.Exp(-(dx*dx + dy*dy) / twoSigSq))
			}
		}
	}

	var uniformity []float32
	if cfg.UniformityWeight > 0 {
		uniformity = make([]float32, n)
		grayBuf := make([]float64, n)
		for y := 0; y < h; y++ {
			rowSrc := y * workingGray.Stride
			rowOut := y * w
			for x := 0; x < w; x++ {
				grayBuf[rowOut+x] = float64(imgx.Get16(workingGray.Pix, rowSrc+x*2)) / 65535.0
			}
		}
		variance := localVariance(grayBuf, w, h, cfg.UniformityRadius)
		p90 := percentile64(variance, 0.90)
		if p90 < 1e-6 {
			p90 = 1e-6
		}
		for i, v := range variance {
			t := v / p90
			if t > 1 {
				t = 1
			}
			uniformity[i] = float32(t)
		}
	}

	combined := make([]float32, n)
	wE := float32(cfg.EdgeWeight)
	wC := float32(cfg.CenterWeight)
	wU := float32(cfg.UniformityWeight)
	for i := 0; i < n; i++ {
		v := edge[i]*wE + center[i]*wC
		if uniformity != nil {
			v += uniformity[i] * wU
		}
		combined[i] = v
	}

	var minVal, maxVal float32 = combined[0], combined[0]
	for _, v := range combined {
		if v < minVal {
			minVal = v
		}
		if v > maxVal {
			maxVal = v
		}
	}
	if maxVal-minVal < 1e-6 {
		maxVal = minVal + 1
	}
	for i, v := range combined {
		combined[i] = (v - minVal) / (maxVal - minVal)
	}

	smoothed := boxBlur2D(combined, w, h, sigmaToBoxRadius(cfg.SmoothSigma))
	smoothed = boxBlur2D(smoothed, w, h, sigmaToBoxRadius(cfg.SmoothSigma))
	smoothed = boxBlur2D(smoothed, w, h, sigmaToBoxRadius(cfg.SmoothSigma))

	floor := float32(cfg.Floor)
	dst := image.NewGray16(bounds)
	for y := 0; y < h; y++ {
		rowDst := y * dst.Stride
		rowIn := y * w
		for x := 0; x < w; x++ {
			s := smoothed[rowIn+x]
			if s < floor {
				s = floor
			}
			if s > 1 {
				s = 1
			}
			imgx.Set16(dst.Pix, rowDst+x*2, uint16(float64(s)*65535.0+0.5))
		}
	}
	return dst
}

func ApplyMask(hatch, mask *image.Gray16) *image.Gray16 {
	bounds := hatch.Bounds()
	dst := image.NewGray16(bounds)
	w := bounds.Dx()
	h := bounds.Dy()
	const lo, hi = 0.22, 0.45
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowH := y * hatch.Stride
			rowM := y * mask.Stride
			rowD := y * dst.Stride
			for x := 0; x < w; x++ {
				v := float64(imgx.Get16(hatch.Pix, rowH+x*2))
				m := float64(imgx.Get16(mask.Pix, rowM+x*2)) / 65535.0
				gate := smoothstep(lo, hi, m)
				out := v * gate
				if out < 0 {
					out = 0
				}
				if out > 65535 {
					out = 65535
				}
				imgx.Set16(dst.Pix, rowD+x*2, uint16(out+0.5))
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

func boxBlur2D(src []float32, w, h, r int) []float32 {
	if r < 1 {
		out := make([]float32, len(src))
		copy(out, src)
		return out
	}
	tmp := make([]float32, len(src))
	scaleX := 1.0 / float32(2*r+1)
	for y := 0; y < h; y++ {
		rowBase := y * w
		var sum float32
		for k := -r; k <= r; k++ {
			xx := k
			if xx < 0 {
				xx = 0
			}
			if xx >= w {
				xx = w - 1
			}
			sum += src[rowBase+xx]
		}
		for x := 0; x < w; x++ {
			tmp[rowBase+x] = sum * scaleX
			xAdd := x + r + 1
			xRem := x - r
			if xAdd >= w {
				xAdd = w - 1
			}
			if xRem < 0 {
				xRem = 0
			}
			sum += src[rowBase+xAdd] - src[rowBase+xRem]
		}
	}

	dst := make([]float32, len(src))
	scaleY := 1.0 / float32(2*r+1)
	for x := 0; x < w; x++ {
		var sum float32
		for k := -r; k <= r; k++ {
			yy := k
			if yy < 0 {
				yy = 0
			}
			if yy >= h {
				yy = h - 1
			}
			sum += tmp[yy*w+x]
		}
		for y := 0; y < h; y++ {
			dst[y*w+x] = sum * scaleY
			yAdd := y + r + 1
			yRem := y - r
			if yAdd >= h {
				yAdd = h - 1
			}
			if yRem < 0 {
				yRem = 0
			}
			sum += tmp[yAdd*w+x] - tmp[yRem*w+x]
		}
	}
	return dst
}

func sigmaToBoxRadius(sigma float64) int {
	r := int(math.Round(math.Sqrt(sigma * sigma / 3)))
	if r < 1 {
		r = 1
	}
	return r
}

func localVariance(src []float64, w, h, r int) []float64 {
	n := w * h
	sum := make([]float64, (w+1)*(h+1))
	sumSq := make([]float64, (w+1)*(h+1))
	for y := 0; y < h; y++ {
		var rowSum, rowSumSq float64
		for x := 0; x < w; x++ {
			v := src[y*w+x]
			rowSum += v
			rowSumSq += v * v
			i := (y+1)*(w+1) + (x + 1)
			sum[i] = sum[i-(w+1)] + rowSum
			sumSq[i] = sumSq[i-(w+1)] + rowSumSq
		}
	}
	out := make([]float64, n)
	for y := 0; y < h; y++ {
		y0 := y - r
		y1 := y + r + 1
		if y0 < 0 {
			y0 = 0
		}
		if y1 > h {
			y1 = h
		}
		for x := 0; x < w; x++ {
			x0 := x - r
			x1 := x + r + 1
			if x0 < 0 {
				x0 = 0
			}
			if x1 > w {
				x1 = w
			}
			area := float64((x1 - x0) * (y1 - y0))
			s := sum[y1*(w+1)+x1] - sum[y0*(w+1)+x1] - sum[y1*(w+1)+x0] + sum[y0*(w+1)+x0]
			s2 := sumSq[y1*(w+1)+x1] - sumSq[y0*(w+1)+x1] - sumSq[y1*(w+1)+x0] + sumSq[y0*(w+1)+x0]
			mean := s / area
			out[y*w+x] = s2/area - mean*mean
		}
	}
	return out
}

func percentile(src []float32, p float64) float64 {
	const samples = 4096
	step := len(src) / samples
	if step < 1 {
		step = 1
	}
	subset := make([]float32, 0, samples)
	for i := 0; i < len(src); i += step {
		subset = append(subset, src[i])
	}
	sort.Slice(subset, func(i, j int) bool { return subset[i] < subset[j] })
	idx := int(float64(len(subset))*p + 0.5)
	if idx >= len(subset) {
		idx = len(subset) - 1
	}
	return float64(subset[idx])
}

func percentile64(src []float64, p float64) float64 {
	const samples = 4096
	step := len(src) / samples
	if step < 1 {
		step = 1
	}
	subset := make([]float64, 0, samples)
	for i := 0; i < len(src); i += step {
		subset = append(subset, src[i])
	}
	sort.Slice(subset, func(i, j int) bool { return subset[i] < subset[j] })
	idx := int(float64(len(subset))*p + 0.5)
	if idx >= len(subset) {
		idx = len(subset) - 1
	}
	return subset[idx]
}
