package hatch

import (
	"image"
	"math"
	"math/rand"
	"runtime"
	"sync"

	"sketch/internal/filter"
	"sketch/internal/imgx"
)

type Config struct {
	TileSize       int
	OccupancyR     int
	StrokeStepPx   float64
	BaseStrokeLen  float64
	LenPerTone     float64
	DensityFloor   float64
	DensityScale   float64
	MaxStrokesTile int
	CrossThreshold float64
	CrossAngleJit  float64
	OpacityBase    float64
	OpacityRange   float64
	Seed           uint64
}

func DefaultConfig() Config {
	return Config{
		TileSize:       7,
		OccupancyR:     3,
		StrokeStepPx:   1.5,
		BaseStrokeLen:  12.0,
		LenPerTone:     12.0,
		DensityFloor:   0.40,
		DensityScale:   2.0,
		MaxStrokesTile: 2,
		CrossThreshold: 0.65,
		CrossAngleJit:  math.Pi / 24,
		OpacityBase:    0.72,
		OpacityRange:   0.28,
		Seed:           0xBADBEEF,
	}
}

type Stroke struct {
	X0, Y0, X1, Y1 float64
	Cp0X, Cp0Y     float64
	Cp1X, Cp1Y     float64
	Opacity        float64
	HasTaper       bool
	PressStart     float64
	PressEnd       float64
	FrayStart      float64
	FrayEnd        float64
	StrokeID       uint64
}

type EdgeStroke struct {
	X0, Y0, X1, Y1 float64
	Angle          float64
	Opacity        float64
	HasTaper       bool
	PressStart     float64
	PressEnd       float64
	FrayStart      float64
	FrayEnd        float64
	StrokeID       uint64
}

func GenerateHatching(toneMap *image.Gray16, orientation *filter.Orientation) *image.Gray16 {
	dst := image.NewGray16(toneMap.Bounds())
	RenderHatches(dst, toneMap, orientation, DefaultConfig())
	return dst
}

func RenderHatches(dst *image.Gray16, toneMap *image.Gray16, orientation *filter.Orientation, cfg Config) {
	bounds := toneMap.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()

	tile := cfg.TileSize
	if tile < 2 {
		tile = 2
	}
	tilesX := (w + tile - 1) / tile
	tilesY := (h + tile - 1) / tile

	occW := (w + cfg.OccupancyR - 1) / max(cfg.OccupancyR, 1)
	occH := (h + cfg.OccupancyR - 1) / max(cfg.OccupancyR, 1)
	if occW < 1 {
		occW = 1
	}
	if occH < 1 {
		occH = 1
	}

	numWorkers := runtime.NumCPU()
	bandHeightTiles := (tilesY + numWorkers - 1) / numWorkers

	type bandStrokes struct {
		strokes []Stroke
	}
	bands := make([]bandStrokes, numWorkers)
	occBands := make([][]uint8, numWorkers)

	var wg sync.WaitGroup
	for wid := 0; wid < numWorkers; wid++ {
		ty0 := wid * bandHeightTiles
		ty1 := ty0 + bandHeightTiles
		if ty1 > tilesY {
			ty1 = tilesY
		}
		if ty0 >= ty1 {
			continue
		}

		yPxStart := ty0 * tile
		yPxEnd := ty1 * tile
		if yPxEnd > h {
			yPxEnd = h
		}
		bandPxH := yPxEnd - yPxStart
		bandOccH := (bandPxH + cfg.OccupancyR - 1) / max(cfg.OccupancyR, 1)
		if bandOccH < 1 {
			bandOccH = 1
		}
		occBands[wid] = make([]uint8, occW*bandOccH)

		wg.Add(1)
		go func(workerID, ty0, ty1, yPxStart int, occ []uint8, occH int) {
			defer wg.Done()
			seed := cfg.Seed ^ (uint64(workerID) * 0x9E3779B97F4A7C15)
			r := rand.New(rand.NewSource(int64(seed)))
			out := make([]Stroke, 0, 256)

			for ty := ty0; ty < ty1; ty++ {
				for tx := 0; tx < tilesX; tx++ {
					tileX := tx * tile
					tileY := ty * tile
					endX := tileX + tile
					endY := tileY + tile
					if endX > w {
						endX = w
					}
					if endY > h {
						endY = h
					}

					var sumTone float64
					var count float64
					for py := tileY; py < endY; py++ {
						rowBase := py * toneMap.Stride
						for px := tileX; px < endX; px++ {
							sumTone += float64(imgx.Get16(toneMap.Pix, rowBase+px*2))
							count++
						}
					}
					if count == 0 {
						continue
					}
					tone := (sumTone / count) / 65535.0

					densityF := (tone - cfg.DensityFloor) * cfg.DensityScale
					if densityF <= 0 {
						continue
					}
					if densityF > float64(cfg.MaxStrokesTile) {
						densityF = float64(cfg.MaxStrokesTile)
					}
					seeds := int(densityF)
					if r.Float64() < (densityF - float64(seeds)) {
						seeds++
					}
					if seeds == 0 {
						continue
					}

					crosshatch := tone > cfg.CrossThreshold

					for s := 0; s < seeds; s++ {
						sx := float64(tileX) + r.Float64()*float64(endX-tileX)
						sy := float64(tileY) + r.Float64()*float64(endY-tileY)
						if !claimOccupancy(occ, occW, occH, yPxStart, sx, sy, cfg.OccupancyR) {
							continue
						}

						strokeLen := cfg.BaseStrokeLen + tone*cfg.LenPerTone
						stroke := buildFlowStroke(sx, sy, strokeLen, cfg.StrokeStepPx, orientation, w, h, r, false, tone, cfg)
						out = append(out, stroke)

						if crosshatch && r.Float64() < 0.85 {
							crossLen := strokeLen * 0.85
							sx2 := sx + (r.Float64()*2-1)*0.5
							sy2 := sy + (r.Float64()*2-1)*0.5
							stroke2 := buildFlowStroke(sx2, sy2, crossLen, cfg.StrokeStepPx, orientation, w, h, r, true, tone, cfg)
							out = append(out, stroke2)
						}
					}
				}
			}
			bands[workerID] = bandStrokes{strokes: out}
		}(wid, ty0, ty1, yPxStart, occBands[wid], bandOccH)
	}
	wg.Wait()

	var allStrokes []Stroke
	for _, b := range bands {
		allStrokes = append(allStrokes, b.strokes...)
	}

	renderStrokesParallel(dst, allStrokes, w, h)
}

func renderStrokesParallel(dst *image.Gray16, strokes []Stroke, w, h int) {
	if len(strokes) == 0 {
		return
	}
	numWorkers := runtime.NumCPU()
	bounds := dst.Bounds()
	layers := make([]*image.Gray16, numWorkers)
	for i := range layers {
		layers[i] = image.NewGray16(bounds)
	}
	chunk := (len(strokes) + numWorkers - 1) / numWorkers
	var wg sync.WaitGroup
	for wid := 0; wid < numWorkers; wid++ {
		s0 := wid * chunk
		s1 := s0 + chunk
		if s1 > len(strokes) {
			s1 = len(strokes)
		}
		if s0 >= s1 {
			continue
		}
		wg.Add(1)
		go func(workerID, s0, s1 int) {
			defer wg.Done()
			layer := layers[workerID]
			for i := s0; i < s1; i++ {
				renderStrokeAbsolute(layer, strokes[i], w, h)
			}
		}(wid, s0, s1)
	}
	wg.Wait()

	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowDst := y * dst.Stride
			for x := 0; x < w; x++ {
				idx := rowDst + x*2
				total := uint32(imgx.Get16(dst.Pix, idx))
				for _, layer := range layers {
					total += uint32(imgx.Get16(layer.Pix, y*layer.Stride+x*2))
				}
				if total > 0xFFFF {
					total = 0xFFFF
				}
				imgx.Set16(dst.Pix, idx, uint16(total))
			}
		}
	})
}

func claimOccupancy(occ []uint8, occW, occH, yPxStart int, fx, fy float64, r int) bool {
	if r < 1 {
		r = 1
	}
	cx := int(fx) / r
	cy := (int(fy) - yPxStart) / r
	if cy < 0 || cy >= occH || cx < 0 || cx >= occW {
		return false
	}
	if occ[cy*occW+cx] != 0 {
		return false
	}
	occ[cy*occW+cx] = 1
	return true
}

func buildFlowStroke(sx, sy, length, step float64, orient *filter.Orientation, w, h int, r *rand.Rand, cross bool, tone float64, cfg Config) Stroke {
	half := length * 0.5
	steps := int(math.Ceil(half / step))
	if steps < 2 {
		steps = 2
	}

	angleAt := func(x, y float64) float64 {
		ix := int(x)
		iy := int(y)
		if ix < 0 {
			ix = 0
		}
		if ix >= w {
			ix = w - 1
		}
		if iy < 0 {
			iy = 0
		}
		if iy >= h {
			iy = h - 1
		}
		a := orient.Angle[iy][ix]
		if cross {
			a += math.Pi/4 + (r.Float64()*2-1)*cfg.CrossAngleJit
		}
		return a
	}

	stepAlong := func(x, y, dirSign float64) (float64, float64) {
		px, py := x, y
		var prevDx, prevDy float64
		hasPrev := false
		for i := 0; i < steps; i++ {
			a := angleAt(px, py)
			dx := math.Cos(a)
			dy := math.Sin(a)
			if hasPrev && (dx*prevDx+dy*prevDy) < 0 {
				dx = -dx
				dy = -dy
			}
			prevDx, prevDy = dx, dy
			hasPrev = true
			px += dx * step * dirSign
			py += dy * step * dirSign
		}
		return px, py
	}

	x0, y0 := stepAlong(sx, sy, -1)
	x1, y1 := stepAlong(sx, sy, +1)

	mx := (x0 + x1) * 0.5
	my := (y0 + y1) * 0.5
	bx := sx - mx + (r.Float64()*2-1)*0.6
	by := sy - my + (r.Float64()*2-1)*0.6

	cp0X := x0 + (sx-x0)*0.66 + bx*0.5
	cp0Y := y0 + (sy-y0)*0.66 + by*0.5
	cp1X := x1 + (sx-x1)*0.66 + bx*0.5
	cp1Y := y1 + (sy-y1)*0.66 + by*0.5

	op := cfg.OpacityBase + (tone-cfg.DensityFloor)*cfg.OpacityRange
	if op < 0.15 {
		op = 0.15
	}
	if op > 0.95 {
		op = 0.95
	}
	if cross {
		op *= 0.75
	}

	pStart := 0.65 + r.Float64()*0.3
	pEnd := 0.55 + r.Float64()*0.35
	frayS := r.Float64() * 2.0
	frayE := r.Float64() * 2.5

	return Stroke{
		X0: x0, Y0: y0,
		X1: x1, Y1: y1,
		Cp0X: cp0X, Cp0Y: cp0Y,
		Cp1X: cp1X, Cp1Y: cp1Y,
		Opacity:    op,
		HasTaper:   true,
		PressStart: pStart,
		PressEnd:   pEnd,
		FrayStart:  frayS,
		FrayEnd:    frayE,
		StrokeID:   r.Uint64(),
	}
}

func renderStrokeAbsolute(dst *image.Gray16, s Stroke, w, h int) {
	numSteps := 24
	approxLen := math.Hypot(s.X1-s.X0, s.Y1-s.Y0)
	if approxLen < 1 {
		approxLen = 1
	}
	tStart := -s.FrayStart / approxLen
	tEnd := 1.0 + s.FrayEnd/approxLen
	for i := 0; i < numSteps; i++ {
		u := float64(i) / float64(numSteps-1)
		t := tStart + u*(tEnd-tStart)
		tc := t
		if tc < 0 {
			tc = 0
		} else if tc > 1 {
			tc = 1
		}
		x := bezierPoint(s.X0, s.Cp0X, s.Cp1X, s.X1, tc)
		y := bezierPoint(s.Y0, s.Cp0Y, s.Cp1Y, s.Y1, tc)
		if t < 0 {
			x += (t * approxLen) * (s.X1 - s.X0) / approxLen
			y += (t * approxLen) * (s.Y1 - s.Y0) / approxLen
		} else if t > 1 {
			x += ((t - 1) * approxLen) * (s.X1 - s.X0) / approxLen
			y += ((t - 1) * approxLen) * (s.Y1 - s.Y0) / approxLen
		}

		opacity := s.Opacity
		if s.HasTaper {
			d := 2*tc - 1
			bell := 1 - d*d*d*d
			if bell < 0 {
				bell = 0
			}
			pressure := s.PressStart + (s.PressEnd-s.PressStart)*tc
			opacity *= bell * pressure
		} else {
			pressure := s.PressStart + (s.PressEnd-s.PressStart)*tc
			opacity *= pressure
		}
		if t < 0 {
			d := -t * approxLen
			opacity *= math.Exp(-0.6 * d * d)
		} else if t > 1 {
			d := (t - 1) * approxLen
			opacity *= math.Exp(-0.6 * d * d)
		}

		splat(dst, x, y, opacity*65535.0*0.18, s.StrokeID, w, h)
	}
}

func splat(dst *image.Gray16, fx, fy, baseAdded float64, strokeID uint64, w, h int) {
	x0 := int(math.Floor(fx))
	y0 := int(math.Floor(fy))
	tx := fx - float64(x0)
	ty := fy - float64(y0)
	weights := [4]float64{
		(1 - tx) * (1 - ty),
		tx * (1 - ty),
		(1 - tx) * ty,
		tx * ty,
	}
	offsets := [4][2]int{{0, 0}, {1, 0}, {0, 1}, {1, 1}}
	for i := 0; i < 4; i++ {
		px := x0 + offsets[i][0]
		py := y0 + offsets[i][1]
		if px < 0 || px >= w || py < 0 || py >= h {
			continue
		}
		grain := 0.7 + 0.3*imgx.Hash01(px, py, strokeID)
		added := baseAdded * weights[i] * grain
		if added <= 0 {
			continue
		}
		idx := py*dst.Stride + px*2
		current := float64(imgx.Get16(dst.Pix, idx))
		newVal := current + added
		if newVal > 0xFFFF {
			newVal = 0xFFFF
		}
		imgx.Set16(dst.Pix, idx, uint16(newVal))
	}
}

func bezierPoint(p0, p1, p2, p3, t float64) float64 {
	u := 1 - t
	return u*u*u*p0 + 3*u*u*t*p1 + 3*u*t*t*p2 + t*t*t*p3
}

func GenerateEdgeStrokes(edgeMap *image.Gray16, edgeAngles [][]float64, threshold float64) []EdgeStroke {
	bounds := edgeMap.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	r := rand.New(rand.NewSource(randInt63()))

	mag := make([]float64, w*h)
	for y := 0; y < h; y++ {
		rowBase := y * edgeMap.Stride
		for x := 0; x < w; x++ {
			mag[y*w+x] = float64(imgx.Get16(edgeMap.Pix, rowBase+x*2)) / 65535.0
		}
	}

	thresh := threshold
	var strokes []EdgeStroke
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			edgeVal := mag[y*w+x]
			if edgeVal < thresh {
				continue
			}
			angle := edgeAngles[y][x]
			gx := math.Cos(angle)
			gy := math.Sin(angle)
			if !isLocalMaxAlongGradient(mag, w, h, x, y, gx, gy) {
				continue
			}
			length := 10.0 + edgeVal*14.0
			tangent := angle + math.Pi/2
			opacity := 0.88 + edgeVal*0.12
			strokes = append(strokes, EdgeStroke{
				X0: float64(x) - math.Cos(tangent)*length*0.5,
				Y0: float64(y) - math.Sin(tangent)*length*0.5,
				X1: float64(x) + math.Cos(tangent)*length*0.5,
				Y1: float64(y) + math.Sin(tangent)*length*0.5,
				Angle:      tangent,
				Opacity:    opacity,
				HasTaper:   true,
				PressStart: 0.7 + r.Float64()*0.3,
				PressEnd:   0.4 + r.Float64()*0.4,
				FrayStart:  r.Float64() * 1.5,
				FrayEnd:    r.Float64() * 3.0,
				StrokeID:   r.Uint64(),
			})
		}
	}
	return strokes
}

func isLocalMaxAlongGradient(mag []float64, w, h, x, y int, gx, gy float64) bool {
	v := mag[y*w+x]
	for _, s := range [2]float64{-1, 1} {
		px := float64(x) + gx*s
		py := float64(y) + gy*s
		ix := int(math.Round(px))
		iy := int(math.Round(py))
		if ix < 0 || ix >= w || iy < 0 || iy >= h {
			continue
		}
		if mag[iy*w+ix] > v {
			return false
		}
	}
	return true
}

func randInt63() int64 {
	return int64(rand.Uint64())
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func RenderEdgeStrokes(strokes []EdgeStroke, dst *image.Gray16) {
	bounds := dst.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	for _, s := range strokes {
		renderEdgeStroke(dst, s, w, h)
	}
}

func renderEdgeStroke(dst *image.Gray16, s EdgeStroke, w, h int) {
	jitter := func(seed uint64) float64 {
		return (imgx.Hash01(0, 0, seed)*2 - 1) * 0.8
	}
	cx0 := s.X0 + jitter(s.StrokeID^0xa1)
	cy0 := s.Y0 + jitter(s.StrokeID^0xa2)
	cx1 := s.X1 + jitter(s.StrokeID^0xb1)
	cy1 := s.Y1 + jitter(s.StrokeID^0xb2)

	approxLen := math.Hypot(s.X1-s.X0, s.Y1-s.Y0)
	if approxLen < 1 {
		approxLen = 1
	}
	tStart := -s.FrayStart / approxLen
	tEnd := 1.0 + s.FrayEnd/approxLen

	numSteps := 20
	for i := 0; i < numSteps; i++ {
		u := float64(i) / float64(numSteps-1)
		t := tStart + u*(tEnd-tStart)
		tc := t
		if tc < 0 {
			tc = 0
		} else if tc > 1 {
			tc = 1
		}
		x := bezierPoint(s.X0, cx0, cx1, s.X1, tc)
		y := bezierPoint(s.Y0, cy0, cy1, s.Y1, tc)
		if t < 0 {
			x += (t * approxLen) * (s.X1 - s.X0) / approxLen
			y += (t * approxLen) * (s.Y1 - s.Y0) / approxLen
		} else if t > 1 {
			x += ((t - 1) * approxLen) * (s.X1 - s.X0) / approxLen
			y += ((t - 1) * approxLen) * (s.Y1 - s.Y0) / approxLen
		}

		opacity := s.Opacity
		if s.HasTaper {
			d := 2*tc - 1
			bell := 1 - d*d*d*d
			if bell < 0 {
				bell = 0
			}
			pressure := s.PressStart + (s.PressEnd-s.PressStart)*tc
			opacity *= bell * pressure
		} else {
			pressure := s.PressStart + (s.PressEnd-s.PressStart)*tc
			opacity *= pressure
		}
		if t < 0 {
			d := -t * approxLen
			opacity *= math.Exp(-0.6 * d * d)
		} else if t > 1 {
			d := (t - 1) * approxLen
			opacity *= math.Exp(-0.6 * d * d)
		}

		splat(dst, x, y, opacity*65535.0*0.16, s.StrokeID, w, h)
	}
}
