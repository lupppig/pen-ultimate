package filter

import (
	"image"
	"image/color"
	"math"
	"runtime"
	"sync"

	"sketch/internal/imgx"
)

func Grayscale16(img image.Image) *image.Gray16 {
	bounds := img.Bounds()
	dst := image.NewGray16(bounds)
	minX := bounds.Min.X
	maxX := bounds.Max.X
	minY := bounds.Min.Y
	maxY := bounds.Max.Y
	h := maxY - minY
	imgx.ParallelRows(h, func(y0, y1 int) {
		for yy := y0; yy < y1; yy++ {
			y := minY + yy
			rowBase := (y - bounds.Min.Y) * dst.Stride
			for x := minX; x < maxX; x++ {
				r, g, b, _ := img.At(x, y).RGBA()
				y16 := uint16((19595*uint32(r) + 38470*uint32(g) + 7472*uint32(b)) >> 16)
				imgx.Set16(dst.Pix, rowBase+(x-minX)*2, y16)
			}
		}
	})
	return dst
}

func ResizeLanczos(src *image.Gray16, maxDim int) *image.Gray16 {
	bounds := src.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	longest := w
	if h > w {
		longest = h
	}
	if longest <= maxDim {
		return src
	}
	scale := float64(maxDim) / float64(longest)
	newW := int(float64(w)*scale + 0.5)
	newH := int(float64(h)*scale + 0.5)
	dst := image.NewGray16(image.Rect(0, 0, newW, newH))
	scaleX := float64(w) / float64(newW)
	scaleY := float64(h) / float64(newH)

	xWeights, xIndices := buildLanczosTable(newW, scaleX, w)
	yWeights, yIndices := buildLanczosTable(newH, scaleY, h)

	imgx.ParallelRows(newH, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			yw := yWeights[y]
			yi := yIndices[y]
			rowDst := y * dst.Stride
			for x := 0; x < newW; x++ {
				xw := xWeights[x]
				xi := xIndices[x]
				var total float64
				var weightSum float64
				for dy := 0; dy < 7; dy++ {
					wy := yw[dy]
					if wy == 0 {
						continue
					}
					srcRow := yi[dy] * src.Stride
					for dx := 0; dx < 7; dx++ {
						wx := xw[dx]
						if wx == 0 {
							continue
						}
						weight := wx * wy
						v := imgx.Get16(src.Pix, srcRow+xi[dx]*2)
						total += float64(v) * weight
						weightSum += weight
					}
				}
				var out uint16
				if weightSum != 0 {
					out = uint16(total/weightSum + 0.5)
				}
				imgx.Set16(dst.Pix, rowDst+x*2, out)
			}
		}
	})
	return dst
}

func buildLanczosTable(newSize int, srcScale float64, srcLen int) ([][7]float64, [][7]int) {
	const a = 3.0
	weights := make([][7]float64, newSize)
	indices := make([][7]int, newSize)
	for i := 0; i < newSize; i++ {
		f := float64(i) * srcScale
		base := int(f)
		var wRow [7]float64
		var iRow [7]int
		for k := 0; k < 7; k++ {
			p := base + k - 3
			if p < 0 {
				p = 0
			}
			if p >= srcLen {
				p = srcLen - 1
			}
			iRow[k] = p
			d := math.Abs(float64(p)-f) + 0.5
			if d >= a {
				wRow[k] = 0
			} else {
				wRow[k] = lanczosKernel(d, a)
			}
		}
		weights[i] = wRow
		indices[i] = iRow
	}
	return weights, indices
}

func sampleGray16(src *image.Gray16, fx, fy float64) color.Gray16 {
	bounds := src.Bounds()
	x0 := int(fx)
	y0 := int(fy)
	var total float64
	var weightSum float64
	a := 3.0
	for dy := -3; dy <= 3; dy++ {
		for dx := -3; dx <= 3; dx++ {
			px := x0 + dx
			py := y0 + dy
			if px < bounds.Min.X {
				px = bounds.Min.X
			}
			if px >= bounds.Max.X {
				px = bounds.Max.X - 1
			}
			if py < bounds.Min.Y {
				py = bounds.Min.Y
			}
			if py >= bounds.Max.Y {
				py = bounds.Max.Y - 1
			}
			distX := math.Abs(float64(px)-fx) + 0.5
			distY := math.Abs(float64(py)-fy) + 0.5
			if distX >= a || distY >= a {
				continue
			}
			wx := lanczosKernel(distX, a)
			wy := lanczosKernel(distY, a)
			w := wx * wy
			total += float64(src.Gray16At(px, py).Y) * w
			weightSum += w
		}
	}
	if weightSum == 0 {
		return color.Gray16{}
	}
	return color.Gray16{Y: uint16(total/weightSum + 0.5)}
}

func lanczosKernel(x, a float64) float64 {
	if x == 0 {
		return 1.0
	}
	if x >= a {
		return 0.0
	}
	return a * math.Sin(math.Pi*x) * math.Sin(math.Pi*x/a) / (math.Pi * math.Pi * x * x)
}

func GammaCorrect16(img *image.Gray16, gamma float64) *image.Gray16 {
	bounds := img.Bounds()
	dst := image.NewGray16(bounds)
	w := bounds.Dx()
	h := bounds.Dy()
	g := 1.0 / gamma
	var lut [65536]uint16
	for i := 0; i < 65536; i++ {
		v := math.Pow(float64(i)/65535.0, g)
		lut[i] = uint16(v*65535.0 + 0.5)
	}
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowSrc := y * img.Stride
			rowDst := y * dst.Stride
			for x := 0; x < w; x++ {
				v := imgx.Get16(img.Pix, rowSrc+x*2)
				imgx.Set16(dst.Pix, rowDst+x*2, lut[v])
			}
		}
	})
	return dst
}

func GaussianBlur(img *image.Gray16, sigma float64) *image.Gray16 {
	if sigma < 0.3 {
		return img
	}
	bounds := img.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	r := int(math.Ceil(sigma * 3))
	if r < 1 {
		r = 1
	}
	kernel := buildGaussianKernel(sigma, r)
	kLen := len(kernel)

	tmp := image.NewGray16(bounds)
	numWorkers := runtime.NumCPU()
	var wg sync.WaitGroup

	rowPerWorker := (h + numWorkers - 1) / numWorkers
	for wid := 0; wid < numWorkers; wid++ {
		wg.Add(1)
		go func(startY, endY int) {
			defer wg.Done()
			for y := startY; y < endY; y++ {
				rowSrc := y * img.Stride
				rowDst := y * tmp.Stride
				for x := 0; x < w; x++ {
					var total float64
					for k := 0; k < kLen; k++ {
						px := x + k - r
						if px < 0 {
							px = 0
						}
						if px >= w {
							px = w - 1
						}
						total += float64(imgx.Get16(img.Pix, rowSrc+px*2)) * kernel[k]
					}
					imgx.Set16(tmp.Pix, rowDst+x*2, uint16(total+0.5))
				}
			}
		}(wid*rowPerWorker, min((wid+1)*rowPerWorker, h))
	}
	wg.Wait()

	dst := image.NewGray16(bounds)
	colPerWorker := (w + numWorkers - 1) / numWorkers
	for wid := 0; wid < numWorkers; wid++ {
		wg.Add(1)
		go func(startX, endX int) {
			defer wg.Done()
			for y := 0; y < h; y++ {
				rowDst := y * dst.Stride
				for x := startX; x < endX; x++ {
					var total float64
					for k := 0; k < kLen; k++ {
						py := y + k - r
						if py < 0 {
							py = 0
						}
						if py >= h {
							py = h - 1
						}
						total += float64(imgx.Get16(tmp.Pix, py*tmp.Stride+x*2)) * kernel[k]
					}
					imgx.Set16(dst.Pix, rowDst+x*2, uint16(total+0.5))
				}
			}
		}(wid*colPerWorker, min((wid+1)*colPerWorker, w))
	}
	wg.Wait()
	return dst
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func BlurBroad(img *image.Gray16, sigma float64, downscale int) *image.Gray16 {
	if downscale < 2 {
		return GaussianBlur(img, sigma)
	}
	bounds := img.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	dw := (w + downscale - 1) / downscale
	dh := (h + downscale - 1) / downscale
	small := image.NewGray16(image.Rect(0, 0, dw, dh))

	stride := img.Stride
	for sy := 0; sy < dh; sy++ {
		y0 := sy * downscale
		y1 := y0 + downscale
		if y1 > h {
			y1 = h
		}
		for sx := 0; sx < dw; sx++ {
			x0 := sx * downscale
			x1 := x0 + downscale
			if x1 > w {
				x1 = w
			}
			var sum uint64
			var count uint64
			for yy := y0; yy < y1; yy++ {
				rowBase := yy * stride
				for xx := x0; xx < x1; xx++ {
					i := rowBase + xx*2
					sum += uint64(img.Pix[i])<<8 | uint64(img.Pix[i+1])
					count++
				}
			}
			avg := uint16(sum / count)
			j := sy*small.Stride + sx*2
			small.Pix[j] = byte(avg >> 8)
			small.Pix[j+1] = byte(avg)
		}
	}

	smallBlurred := GaussianBlur(small, sigma/float64(downscale))

	dst := image.NewGray16(bounds)
	scaleX := float64(dw-1) / float64(w-1)
	scaleY := float64(dh-1) / float64(h-1)
	if w == 1 {
		scaleX = 0
	}
	if h == 1 {
		scaleY = 0
	}
	for y := 0; y < h; y++ {
		fy := float64(y) * scaleY
		y0 := int(fy)
		y1 := y0 + 1
		if y1 >= dh {
			y1 = dh - 1
		}
		ty := fy - float64(y0)
		dstRow := y * dst.Stride
		for x := 0; x < w; x++ {
			fx := float64(x) * scaleX
			x0 := int(fx)
			x1 := x0 + 1
			if x1 >= dw {
				x1 = dw - 1
			}
			tx := fx - float64(x0)
			i00 := y0*smallBlurred.Stride + x0*2
			i10 := y0*smallBlurred.Stride + x1*2
			i01 := y1*smallBlurred.Stride + x0*2
			i11 := y1*smallBlurred.Stride + x1*2
			v00 := float64(uint16(smallBlurred.Pix[i00])<<8 | uint16(smallBlurred.Pix[i00+1]))
			v10 := float64(uint16(smallBlurred.Pix[i10])<<8 | uint16(smallBlurred.Pix[i10+1]))
			v01 := float64(uint16(smallBlurred.Pix[i01])<<8 | uint16(smallBlurred.Pix[i01+1]))
			v11 := float64(uint16(smallBlurred.Pix[i11])<<8 | uint16(smallBlurred.Pix[i11+1]))
			a := v00 + (v10-v00)*tx
			b := v01 + (v11-v01)*tx
			v := a + (b-a)*ty
			q := uint16(v + 0.5)
			j := dstRow + x*2
			dst.Pix[j] = byte(q >> 8)
			dst.Pix[j+1] = byte(q)
		}
	}
	return dst
}

func buildGaussianKernel(sigma float64, r int) []float64 {
	size := 2*r + 1
	kernel := make([]float64, size)
	sigmaSq := sigma * sigma
	var sum float64
	for i := 0; i < size; i++ {
		x := float64(i - r)
		kernel[i] = math.Exp(-(x * x) / (2 * sigmaSq))
		sum += kernel[i]
	}
	for i := range kernel {
		kernel[i] /= sum
	}
	return kernel
}

func SubtractEdge(a, b *image.Gray16) *image.Gray16 {
	bounds := a.Bounds()
	dst := image.NewGray16(bounds)
	w := bounds.Dx()
	h := bounds.Dy()
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowA := y * a.Stride
			rowB := y * b.Stride
			rowD := y * dst.Stride
			for x := 0; x < w; x++ {
				va := int(imgx.Get16(a.Pix, rowA+x*2))
				vb := int(imgx.Get16(b.Pix, rowB+x*2))
				diff := va - vb
				if diff < 0 {
					diff = 0
				}
				imgx.Set16(dst.Pix, rowD+x*2, uint16(diff))
			}
		}
	})
	return dst
}

type EdgeResult struct {
	Blended   *image.Gray16
	AngleData [][]float64
}

func MultiScaleEdgeDetect(img *image.Gray16) *EdgeResult {
	bounds := img.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()

	blurLo5 := GaussianBlur(img, 0.5)
	blurHi15 := GaussianBlur(img, 1.5)
	blurMid4 := GaussianBlur(img, 4.0)
	blurBroad12 := BlurBroad(img, 12.0, 4)

	fineEdge := SubtractEdge(blurHi15, blurLo5)
	midEdge := SubtractEdge(blurMid4, blurHi15)
	broadEdge := SubtractEdge(blurBroad12, blurMid4)

	blended := image.NewGray16(bounds)
	angleData := make([][]float64, h)
	for y := 0; y < h; y++ {
		angleData[y] = make([]float64, w)
	}
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowFine := y * fineEdge.Stride
			rowMid := y * midEdge.Stride
			rowBroad := y * broadEdge.Stride
			rowOut := y * blended.Stride
			row := angleData[y]
			for x := 0; x < w; x++ {
				vFine := float64(imgx.Get16(fineEdge.Pix, rowFine+x*2)) * 0.5
				vMid := float64(imgx.Get16(midEdge.Pix, rowMid+x*2)) * 0.35
				vBroad := float64(imgx.Get16(broadEdge.Pix, rowBroad+x*2)) * 0.15
				v := vFine + vMid + vBroad
				if v > 0xFFFF {
					v = 0xFFFF
				}
				imgx.Set16(blended.Pix, rowOut+x*2, uint16(v+0.5))

				gx := sobelX(fineEdge, x, y, w, h)
				gy := sobelY(fineEdge, x, y, w, h)
				row[x] = math.Atan2(gy, gx)
			}
		}
	})
	return &EdgeResult{
		Blended:   blended,
		AngleData: angleData,
	}
}

func sobelX(img *image.Gray16, x, y, w, h int) float64 {
	clamp := func(v, m int) int {
		if v < 0 {
			return 0
		}
		if v >= m {
			return m - 1
		}
		return v
	}
	x00 := float64(img.Gray16At(clamp(x-1, w), clamp(y-1, h)).Y)
	x20 := float64(img.Gray16At(clamp(x+1, w), clamp(y-1, h)).Y)
	x01 := float64(img.Gray16At(clamp(x-1, w), y).Y)
	x21 := float64(img.Gray16At(clamp(x+1, w), y).Y)
	x02 := float64(img.Gray16At(clamp(x-1, w), clamp(y+1, h)).Y)
	x22 := float64(img.Gray16At(clamp(x+1, w), clamp(y+1, h)).Y)
	return (x20 + 2*x21 + x22 - (x00 + 2*x01 + x02)) / 8.0
}

func sobelY(img *image.Gray16, x, y, w, h int) float64 {
	clamp := func(v, m int) int {
		if v < 0 {
			return 0
		}
		if v >= m {
			return m - 1
		}
		return v
	}
	x00 := float64(img.Gray16At(clamp(x-1, w), clamp(y-1, h)).Y)
	x02 := float64(img.Gray16At(clamp(x-1, w), clamp(y+1, h)).Y)
	x10 := float64(img.Gray16At(clamp(x, w), clamp(y-1, h)).Y)
	x12 := float64(img.Gray16At(clamp(x, w), clamp(y+1, h)).Y)
	x20 := float64(img.Gray16At(clamp(x+1, w), clamp(y-1, h)).Y)
	x22 := float64(img.Gray16At(clamp(x+1, w), clamp(y+1, h)).Y)
	return (x02 + 2*x12 + x22 - (x00 + 2*x10 + x20)) / 8.0
}

func UnsharpMask(img *image.Gray16, radius int, amount float64) *image.Gray16 {
	bounds := img.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	blurred := GaussianBlur(img, float64(radius)*2.0)
	dst := image.NewGray16(bounds)
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowSrc := y * img.Stride
			rowBlur := y * blurred.Stride
			rowDst := y * dst.Stride
			for x := 0; x < w; x++ {
				orig := float64(imgx.Get16(img.Pix, rowSrc+x*2))
				blur := float64(imgx.Get16(blurred.Pix, rowBlur+x*2))
				val := orig + (orig-blur)*amount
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

type ToneCurve struct {
	Points [5]struct{ X, Y float64 }
}

func NewToneCurve() ToneCurve {
	return ToneCurve{
		Points: [5]struct{ X, Y float64 }{
			{0.0, 0.0},
			{0.2, 0.08},
			{0.5, 0.38},
			{0.8, 0.82},
			{1.0, 1.0},
		},
	}
}

func (tc ToneCurve) Apply(img *image.Gray16) *image.Gray16 {
	bounds := img.Bounds()
	dst := image.NewGray16(bounds)
	w := bounds.Dx()
	h := bounds.Dy()
	pts := tc.Points[:]
	var lut [65536]uint16
	for i := 0; i < 65536; i++ {
		t := float64(i) / 65535.0
		var v float64
		if t <= pts[0].X {
			v = pts[0].Y
		} else if t >= pts[len(pts)-1].X {
			v = pts[len(pts)-1].Y
		} else {
			for k := 0; k < len(pts)-1; k++ {
				if t >= pts[k].X && t <= pts[k+1].X {
					dx := pts[k+1].X - pts[k].X
					alpha := (t - pts[k].X) / dx
					v = pts[k].Y + (pts[k+1].Y-pts[k].Y)*alpha
					break
				}
			}
		}
		lut[i] = uint16(v*65535.0 + 0.5)
	}
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowSrc := y * img.Stride
			rowDst := y * dst.Stride
			for x := 0; x < w; x++ {
				v := imgx.Get16(img.Pix, rowSrc+x*2)
				imgx.Set16(dst.Pix, rowDst+x*2, lut[v])
			}
		}
	})
	return dst
}

func HorizontalBlurMasked(hatchLayer, toneMap *image.Gray16, sigma, lo, hi float64) *image.Gray16 {
	bounds := hatchLayer.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	if sigma < 0.3 {
		out := image.NewGray16(bounds)
		copy(out.Pix, hatchLayer.Pix)
		return out
	}
	r := int(math.Ceil(sigma * 3))
	if r < 1 {
		r = 1
	}
	kernel := buildGaussianKernel(sigma, r)
	kLen := len(kernel)
	mid := (lo + hi) * 0.5

	dst := image.NewGray16(bounds)
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowH := y * hatchLayer.Stride
			rowT := y * toneMap.Stride
			rowD := y * dst.Stride
			for x := 0; x < w; x++ {
				orig := imgx.Get16(hatchLayer.Pix, rowH+x*2)
				t := float64(imgx.Get16(toneMap.Pix, rowT+x*2)) / 65535.0
				m := smoothstepLocal(lo, mid, t) * smoothstepLocal(hi, mid, t)
				if m < 0.01 {
					imgx.Set16(dst.Pix, rowD+x*2, orig)
					continue
				}
				var total float64
				for k := 0; k < kLen; k++ {
					px := x + k - r
					if px < 0 {
						px = 0
					}
					if px >= w {
						px = w - 1
					}
					total += float64(imgx.Get16(hatchLayer.Pix, rowH+px*2)) * kernel[k]
				}
				blended := float64(orig)*(1-m) + total*m
				imgx.Set16(dst.Pix, rowD+x*2, uint16(blended+0.5))
			}
		}
	})
	return dst
}

func smoothstepLocal(a, b, x float64) float64 {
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

type Orientation struct {
	Angle     [][]float64
	Magnitude [][]float64
}

func StructureTensorOrientation(img *image.Gray16, sigma float64) *Orientation {
	bounds := img.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()

	j11 := image.NewGray16(bounds)
	j22 := image.NewGray16(bounds)
	j12 := image.NewGray16(bounds)
	j12Sign := make([]int8, w*h)

	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			row11 := y * j11.Stride
			row22 := y * j22.Stride
			row12 := y * j12.Stride
			rowSign := y * w
			for x := 0; x < w; x++ {
				gx := sobelXFast(img, x, y, w, h)
				gy := sobelYFast(img, x, y, w, h)
				v11 := gx * gx
				v22 := gy * gy
				v12 := gx * gy
				if v11 > 65535 {
					v11 = 65535
				}
				if v22 > 65535 {
					v22 = 65535
				}
				abs12 := v12
				if abs12 < 0 {
					abs12 = -abs12
					j12Sign[rowSign+x] = -1
				} else {
					j12Sign[rowSign+x] = 1
				}
				if abs12 > 65535 {
					abs12 = 65535
				}
				imgx.Set16(j11.Pix, row11+x*2, uint16(v11))
				imgx.Set16(j22.Pix, row22+x*2, uint16(v22))
				imgx.Set16(j12.Pix, row12+x*2, uint16(abs12))
			}
		}
	})

	j11b := GaussianBlur(j11, sigma)
	j22b := GaussianBlur(j22, sigma)
	j12b := GaussianBlur(j12, sigma)

	angle := make([][]float64, h)
	mag := make([][]float64, h)
	for y := 0; y < h; y++ {
		angle[y] = make([]float64, w)
		mag[y] = make([]float64, w)
	}

	driftAngle := math.Pi / 4

	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			row11 := y * j11b.Stride
			row22 := y * j22b.Stride
			row12 := y * j12b.Stride
			rowSign := y * w
			ar := angle[y]
			mr := mag[y]
			for x := 0; x < w; x++ {
				v11 := float64(imgx.Get16(j11b.Pix, row11+x*2))
				v22 := float64(imgx.Get16(j22b.Pix, row22+x*2))
				v12 := float64(imgx.Get16(j12b.Pix, row12+x*2))
				if j12Sign[rowSign+x] < 0 {
					v12 = -v12
				}
				principal := 0.5 * math.Atan2(2*v12, v11-v22)
				isophote := principal + math.Pi/2
				trace := v11 + v22
				disc := math.Sqrt((v11-v22)*(v11-v22) + 4*v12*v12)
				lambdaMax := (trace + disc) * 0.5
				lambdaMin := (trace - disc) * 0.5
				var coh float64
				if lambdaMax > 1e-3 {
					coh = (lambdaMax - lambdaMin) / (lambdaMax + lambdaMin)
				}
				blend := coh
				if blend > 1 {
					blend = 1
				}
				ar[x] = blendAngle(driftAngle, isophote, blend)
				mr[x] = lambdaMax
			}
		}
	})

	var maxMag float64
	for y := 0; y < h; y++ {
		for _, v := range mag[y] {
			if v > maxMag {
				maxMag = v
			}
		}
	}
	if maxMag > 0 {
		for y := 0; y < h; y++ {
			row := mag[y]
			for x := 0; x < w; x++ {
				row[x] /= maxMag
			}
		}
	}

	return &Orientation{Angle: angle, Magnitude: mag}
}

func blendAngle(a, b, t float64) float64 {
	cs := math.Cos(a)*(1-t) + math.Cos(b)*t
	sn := math.Sin(a)*(1-t) + math.Sin(b)*t
	return math.Atan2(sn, cs)
}

func sobelXFast(img *image.Gray16, x, y, w, h int) float64 {
	xm := x - 1
	if xm < 0 {
		xm = 0
	}
	xp := x + 1
	if xp >= w {
		xp = w - 1
	}
	ym := y - 1
	if ym < 0 {
		ym = 0
	}
	yp := y + 1
	if yp >= h {
		yp = h - 1
	}
	stride := img.Stride
	g00 := float64(imgx.Get16(img.Pix, ym*stride+xm*2))
	g20 := float64(imgx.Get16(img.Pix, ym*stride+xp*2))
	g01 := float64(imgx.Get16(img.Pix, y*stride+xm*2))
	g21 := float64(imgx.Get16(img.Pix, y*stride+xp*2))
	g02 := float64(imgx.Get16(img.Pix, yp*stride+xm*2))
	g22 := float64(imgx.Get16(img.Pix, yp*stride+xp*2))
	return (g20 + 2*g21 + g22 - (g00 + 2*g01 + g02)) / 8.0
}

func sobelYFast(img *image.Gray16, x, y, w, h int) float64 {
	xm := x - 1
	if xm < 0 {
		xm = 0
	}
	xp := x + 1
	if xp >= w {
		xp = w - 1
	}
	ym := y - 1
	if ym < 0 {
		ym = 0
	}
	yp := y + 1
	if yp >= h {
		yp = h - 1
	}
	stride := img.Stride
	g00 := float64(imgx.Get16(img.Pix, ym*stride+xm*2))
	g10 := float64(imgx.Get16(img.Pix, ym*stride+x*2))
	g20 := float64(imgx.Get16(img.Pix, ym*stride+xp*2))
	g02 := float64(imgx.Get16(img.Pix, yp*stride+xm*2))
	g12 := float64(imgx.Get16(img.Pix, yp*stride+x*2))
	g22 := float64(imgx.Get16(img.Pix, yp*stride+xp*2))
	return (g02 + 2*g12 + g22 - (g00 + 2*g10 + g20)) / 8.0
}

func GenerateToneMap(img *image.Gray16) *image.Gray16 {
	inverted := Invert(img)
	sharpened := UnsharpMask(inverted, 2, 1.4)
	curve := NewToneCurve()
	return curve.Apply(sharpened)
}
