package shade

import (
	"image"
	"math"

	"sketch/internal/filter"
	"sketch/internal/imgx"
)

type Config struct {
	Gamma     float64
	Ceiling   float64
	NoiseAmp  float64
	ToothLo   float64
	ToothHi   float64
	ToothMin  float64
	ToothGain float64
	BlurSigma float64
	Seed      uint64
}

func DefaultConfig() Config {
	return Config{
		Gamma:     1.35,
		Ceiling:   0.78,
		NoiseAmp:  0.18,
		ToothLo:   0.90,
		ToothHi:   0.99,
		ToothMin:  0.65,
		ToothGain: 0.35,
		BlurSigma: 1.0,
		Seed:      0xC0FFEE,
	}
}

func Generate(toneMap, paperTex *image.Gray16, cfg Config) *image.Gray16 {
	bounds := toneMap.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()

	raw := image.NewGray16(bounds)

	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowT := y * toneMap.Stride
			rowP := y * paperTex.Stride
			rowD := y * raw.Stride
			for x := 0; x < w; x++ {
				t := float64(imgx.Get16(toneMap.Pix, rowT+x*2)) / 65535.0
				if t <= 0 {
					continue
				}
				level := math.Pow(t, cfg.Gamma)
				paperVal := float64(imgx.Get16(paperTex.Pix, rowP+x*2)) / 65535.0
				tooth := smoothstep(cfg.ToothLo, cfg.ToothHi, paperVal)
				noise := imgx.Hash01(x, y, cfg.Seed)*2 - 1
				deposit := level * (cfg.ToothMin + cfg.ToothGain*tooth) * (1 + cfg.NoiseAmp*noise)
				ink := deposit * cfg.Ceiling
				if ink < 0 {
					ink = 0
				}
				if ink > 1 {
					ink = 1
				}
				imgx.Set16(raw.Pix, rowD+x*2, uint16(ink*65535.0+0.5))
			}
		}
	})

	if cfg.BlurSigma > 0.3 {
		return filter.GaussianBlur(raw, cfg.BlurSigma)
	}
	return raw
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
