package main

import (
	"flag"
	"fmt"
	"image"
	"os"
	"time"

	"sketch/internal/filter"
	"sketch/internal/hatch"
	"sketch/internal/imgx"
	"sketch/internal/io"
	"sketch/internal/paper"
	"sketch/internal/saliency"
	"sketch/internal/shade"
)

func main() {
	start := time.Now()

	iPath := flag.String("i", "", "Input image path (required)")
	oPath := flag.String("o", "", "Output image path (required, PNG)")
	paperTexture := flag.String("p", "fabriano", "Paper texture: plain|fabriano|newsprint")
	addNoise := flag.Bool("n", true, "Add noise/grain for aged paper feel")
	smudge := flag.Bool("smudge", true, "Apply horizontal mid-tone smudging")
	useSaliency := flag.Bool("saliency", true, "Limit strokes to salient regions; background renders as paper")
	maskPath := flag.String("mask", "", "Optional external mask PNG (TODO: not implemented)")
	keepBg := flag.Bool("bg", false, "Sketch transparent/background regions too (default: render them as paper)")
	flag.Parse()

	if *maskPath != "" {
		fmt.Fprintln(os.Stderr, "mask flag is not yet implemented; using saliency heuristic")
	}

	if *iPath == "" || *oPath == "" {
		fmt.Fprintf(os.Stderr, "Error: -i and -o flags are required\n")
		flag.Usage()
		os.Exit(1)
	}

	img, err := io.LoadImage(*iPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	var alphaMask *image.Gray16
	if !*keepBg {
		alphaMask = io.AlphaMask16(img)
	}

	grayscale := filter.Grayscale16(img)
	if alphaMask != nil {
		grayscale = whiteOutTransparent(grayscale, alphaMask)
	}
	corrected := filter.GammaCorrect16(grayscale, 1.15)
	workingImg := filter.ResizeLanczos(corrected, 2400)
	var workingAlpha *image.Gray16
	if alphaMask != nil {
		workingAlpha = filter.ResizeLanczos(alphaMask, 2400)
	}

	edgeResult := filter.MultiScaleEdgeDetect(workingImg)

	toneMap := filter.GenerateToneMap(workingImg)

	orientation := filter.StructureTensorOrientation(workingImg, 4.0)

	paperTex := paper.Synthesize(*paperTexture, workingImg.Bounds().Dx(), workingImg.Bounds().Dy())

	var saliencyMask *image.Gray16
	if *useSaliency {
		saliencyMask = saliency.Compute(edgeResult.Blended, workingImg, saliency.DefaultConfig())
	}

	inkLayer := shade.Generate(toneMap, paperTex, shade.DefaultConfig())

	hatch.RenderHatches(inkLayer, toneMap, orientation, hatch.DefaultConfig())

	edgeStrokes := hatch.GenerateEdgeStrokes(edgeResult.Blended, edgeResult.AngleData, 0.55)
	hatch.RenderEdgeStrokes(edgeStrokes, inkLayer)

	if *smudge {
		inkLayer = filter.HorizontalBlurMasked(inkLayer, toneMap, 2.0, 0.30, 0.65)
	}

	if saliencyMask != nil {
		inkLayer = saliency.ApplyMask(inkLayer, saliencyMask)
	}

	if workingAlpha != nil {
		inkLayer = applyAlphaGate(inkLayer, workingAlpha)
	}

	composite := paper.Composite(inkLayer, paperTex)

	if *addNoise {
		composite = paper.ApplyGrain(composite, 0.008)
	}

	composite = paper.ApplyVignette(composite, 0.03)

	final := convertToRGBA(composite)

	err = io.SaveImage(*oPath, final)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	fmt.Printf("Processed in %v\n", time.Since(start))
	fmt.Printf("Output saved to: %s\n", *oPath)
}

func whiteOutTransparent(gray, alpha *image.Gray16) *image.Gray16 {
	bounds := gray.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	dst := image.NewGray16(bounds)
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowG := y * gray.Stride
			rowA := y * alpha.Stride
			rowD := y * dst.Stride
			for x := 0; x < w; x++ {
				a := imgx.Get16(alpha.Pix, rowA+x*2)
				if a == 0 {
					imgx.Set16(dst.Pix, rowD+x*2, 0xFFFF)
					continue
				}
				v := imgx.Get16(gray.Pix, rowG+x*2)
				if a < 0xFFFF {
					af := float64(a) / 65535.0
					blended := float64(v)*af + 65535.0*(1-af)
					v = uint16(blended + 0.5)
				}
				imgx.Set16(dst.Pix, rowD+x*2, v)
			}
		}
	})
	return dst
}

func applyAlphaGate(ink, alpha *image.Gray16) *image.Gray16 {
	bounds := ink.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()
	dst := image.NewGray16(bounds)
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowI := y * ink.Stride
			rowA := y * alpha.Stride
			rowD := y * dst.Stride
			for x := 0; x < w; x++ {
				a := uint32(imgx.Get16(alpha.Pix, rowA+x*2))
				v := uint32(imgx.Get16(ink.Pix, rowI+x*2))
				gate := uint32(0)
				if a >= 0xC000 {
					gate = 65535
				} else if a >= 0x4000 {
					gate = (a - 0x4000) * 65535 / 0x8000
				}
				out := uint16(v * gate / 65535)
				imgx.Set16(dst.Pix, rowD+x*2, out)
			}
		}
	})
	return dst
}

func convertToRGBA(src *image.Gray16) image.Image {
	bounds := src.Bounds()
	dst := image.NewRGBA(bounds)
	w := bounds.Dx()
	h := bounds.Dy()
	imgx.ParallelRows(h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			rowSrc := y * src.Stride
			rowDst := y * dst.Stride
			for x := 0; x < w; x++ {
				v := src.Pix[rowSrc+x*2]
				j := rowDst + x*4
				dst.Pix[j] = v
				dst.Pix[j+1] = v
				dst.Pix[j+2] = v
				dst.Pix[j+3] = 255
			}
		}
	})
	return dst
}
